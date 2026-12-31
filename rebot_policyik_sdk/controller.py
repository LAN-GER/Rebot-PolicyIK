"""Blocking position and pose control for the B601 family."""

import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import sys
from threading import Condition, Event, Lock, Thread
from time import monotonic

import numpy as np

from .hardware_config import DEFAULT_CONFIG, load_config
from .policy import JOINTS, JointPolicy, six
import pinocchio as pin
from .motion import (ContinuousTrajectoryMotion, HardwareGeometry, HOME_REST_SPEED, HOME_SETTLE_TIMEOUT,
                     JointTrajectorySegment, MotionRejected, PlannedMotion, RefinementStalled,
                     WAYPOINT_TOLERANCE, make_ei_shaper, make_zvd_shaper)
from .motion_planner import rotation_error
from .rs_bus import DMBus, DriveFeedbackFault, RSBus
from .rs_tracking import RippleTrace
from .servo_io import CONTROL_DT, FIRST_TRIAL_SPEED, DEFAULT_J2_ZERO_DEG, DEFAULT_J3_ZERO_DEG


PATH_FEEDBACK_DT = .01  # 100 Hz feedback during paths, refinement and homing
GUIDE_DT = .01  # 100 Hz feedback and gravity update during hand guiding
GUIDE_HOME_SETTLE = .5  # seconds to hold home after guided minimum-jerk return
RS_HOME_SPEED = np.deg2rad(45.)
RS_HOME_TOLERANCE = np.deg2rad(1.)
RS_ZERO_WAIT = .5  # seconds after the first complete six-axis zero write
DM_KI = np.array([25., 25., 25., 12., 8., 6.])  # cruise-speed integral for DM MIT
DM_KI_STATIC = np.array([140., 190., 175., 55., 38., 32.])  # low-speed/arrival integral (~1.4 s tau) to clear 40:1 stiction
DM_I_LIMIT = np.array([2.0, 1.5, 1.8, .50, .30, .25])
DM_I_DEADBAND = .00175  # ~0.10 deg deadband while cruising
DM_I_STATIC_DEADBAND = .00035  # ~0.02 deg deadband near rest (sub-0.3 mm TCP)
DM_I_LOW_SPEED = .25  # rad/s (~14 deg/s); Gaussian blend from cruise to static integral
DM_FEEDBACK_DELAY = .007  # s; prevents DM integral from winding up on 7 ms serial transport lag
DM_STRIBECK_BOOST = np.array([.25, .20, .28, 0., 0., 0.])  # cancels 40:1 DM-4340P low-speed Stribeck hump
RS_STRIBECK_BOOST = np.array([0., 0., .15, .35, 0., 0.])  # cancels loaded far-reach low-speed stiction on RS J3/J4
DM_STICTION_ERR_GAIN = 6.0  # 1/s; passive error-direction Coulomb pre-load as v_ref -> 0 on PlannedMotion
DM_STICTION_ERR_LPF_TAU = .03  # s (~5.3 Hz LPF); smooths low-speed stiction assist without buzz
DM_STICTION_ERR_DEADBAND = .0004  # ~0.023 deg; zero extra stiffness inside target deadband
DM_DAMPING_VEL_LPF_TAU = .018  # s (~8.8 Hz LPF); cuts 21-25 Hz DM vel quantization chatter >65% while keeping 95% 3 Hz damping
SEND_SPIN_WINDOW = .00025  # s; hybrid sleep + short spin cuts Linux futex send-period jitter < 20 us
DM_FOLDED_J3_LIMIT = np.deg2rad(3.)
DM_FOLD_CLEAR_J3 = np.deg2rad(-.5)
DM_FOLDED_J3_HOLD = np.deg2rad(-1.)
DM_FOLD_MAX_LIFT = DM_FOLDED_J3_LIMIT - DM_FOLDED_J3_HOLD
DM_FOLD_EXTRA_LIFTS = np.deg2rad([.5, 1., 1.5, 2.])
DM_FOLD_CLEAR_DWELL = .1  # Let the lift settle before sampling the first planning origin.
DM_FOLD_CLEAR_TIMEOUT = 2.
DM_FOLDED_CONTACT_PAIRS = (("link2", "link4"), ("link2", "link5"))
MAX_REFINEMENT_REAPPROACHES = 1
DEFAULT_LINEAR_SHAPER = "auto"  # "auto" (modal EI table when calibrated, else ZVD 6.0/6.8 Hz), custom (amps, delays), or None
DEFAULT_LINEAR_PARAM = "chord"  # "chord" (smooth joint-rate pacing through base throat) or "uniform"
DEFAULT_TRAJ_SHAPER = "auto"  # "auto" (modal EI table when calibrated, else None), custom (amps, delays), or None

_GC_FREEZE_LOCK = Lock()
_GC_FREEZE_DEPTH = 0


def _unfreeze_gc_on_exit():
    global _GC_FREEZE_DEPTH
    with _GC_FREEZE_LOCK:
        if _GC_FREEZE_DEPTH > 0:
            _GC_FREEZE_DEPTH = 0
            gc.unfreeze()


atexit.register(_unfreeze_gc_on_exit)


def _enter_servo_gc_guard():
    """Collect and freeze startup objects so Gen-2 GC cannot stall the 200–250 Hz servo thread."""
    global _GC_FREEZE_DEPTH
    with _GC_FREEZE_LOCK:
        if _GC_FREEZE_DEPTH == 0:
            gc.collect()
            gc.freeze()
        _GC_FREEZE_DEPTH += 1


def _exit_servo_gc_guard():
    global _GC_FREEZE_DEPTH
    with _GC_FREEZE_LOCK:
        if _GC_FREEZE_DEPTH > 0:
            _GC_FREEZE_DEPTH -= 1
            if _GC_FREEZE_DEPTH == 0:
                gc.unfreeze()


def _midpath_friction_accel(motion, acceleration):
    """Enable reversal friction lead on cyclic splines and interior cruise of PlannedMotion C2 splines,
    while keeping terminal deceleration into a stop free of premature negative acceleration lead."""
    if isinstance(motion, ContinuousTrajectoryMotion):
        return acceleration
    if isinstance(motion, PlannedMotion) and motion.traversing:
        seg = motion.segment
        if isinstance(seg, JointTrajectorySegment) and seg.duration > 0.:
            if seg.elapsed < seg.duration * (1. - seg.ramp):
                return acceleration
    return None


class ControlFault(RuntimeError):
    """Feedback, drive or transport failure that prevents continued servo control."""


class PositionHoldingError(RuntimeError):
    """The application stopped while the servo continues holding for the operator."""


class HomeHoldingError(PositionHoldingError):
    """Homing was not confirmed. The controller is still actively holding."""


class _MoveTrace:
    """Observe completed six-axis sends and encoder samples at the feedback rate."""

    def __init__(self, q, ref, xyz, rotation, velocity, motor_velocity):
        self.start_q, self.start_ref, self.start_xyz = q.copy(), ref.copy(), xyz.copy()
        self.peak_q, self.peak_ref = np.zeros(6), np.zeros(6)
        self.peak_tcp = 0.
        self.motion = None
        self.path_samples = self.paced_samples = 0
        self.paced_by_axis = [0] * 6
        self.handoff_time = None
        self.handoff_samples = deque()
        self.last_path_send = None
        self.max_path_send_gap = 0.
        self.max_send_pose_age = 0.
        self.reapproaches = 0
        self.started = monotonic()
        self.observe(q, ref, xyz, rotation, velocity, motor_velocity)

    def observe(self, q, ref, xyz, rotation, velocity, motor_velocity):
        self.q, self.ref, self.xyz, self.rotation = q, ref, xyz, rotation
        self.velocity, self.motor_velocity = velocity, motor_velocity
        self.peak_q = np.maximum(self.peak_q, np.abs(q - self.start_q))
        self.peak_ref = np.maximum(self.peak_ref, np.abs(ref - self.start_ref))
        self.peak_tcp = max(self.peak_tcp, np.linalg.norm(xyz - self.start_xyz))

    def path_send(self, stamp, motion, fresh_feedback):
        if motion is None or not motion.traversing:
            self.last_path_send = None
            return
        if self.last_path_send is not None:
            self.max_path_send_gap = max(self.max_path_send_gap, stamp - self.last_path_send)
        self.last_path_send = stamp
        if fresh_feedback:
            self.path_samples += 1
            axis = motion.segment.limiting_axis
            if axis is not None:
                self.paced_samples += 1
                self.paced_by_axis[axis] += 1

    def record_send(self, stamp, reference, measured, velocity, torque, friction, damping=None):
        """Keep only the half second on either side of the first fine send."""
        if self.handoff_time is None:
            while self.handoff_samples and stamp - self.handoff_samples[0][0] > .5:
                self.handoff_samples.popleft()
            if self.motion.fine or getattr(self.motion, "blend_updates", 0):
                self.handoff_time = stamp
        elif stamp - self.handoff_time > .5:
            return
        phase = "fine" if self.motion.fine else ("path" if self.motion.traversing else "settling")
        if self.motion.traversing and getattr(self.motion, "blend_updates", 0):
            phase = "blend"
        self.handoff_samples.append((stamp, reference.copy(), measured.copy(), velocity.copy(), self.velocity.copy(),
                                     torque.copy(), None if friction is None else friction.copy(),
                                     None if damping is None else damping.copy(), phase))

    def report(self, goal, target_rotation):
        result = dict(stage="planning", reference_peak_deg=np.rad2deg(self.peak_ref).tolist(),
                      encoder_peak_deg=np.rad2deg(self.peak_q).tolist(), tcp_peak_mm=self.peak_tcp * 1000,
                      elapsed_s=monotonic() - self.started, measured_xyz_m=self.xyz.tolist(),
                      position_error_mm=float(np.linalg.norm(goal - self.xyz) * 1000),
                      tracking_error_deg=np.rad2deg(self.ref - self.q).tolist(),
                      encoder_speed_deg_s=np.rad2deg(self.velocity).tolist(),
                      motor_speed_deg_s=None if self.motor_velocity is None else np.rad2deg(self.motor_velocity).tolist())
        result.update(path_feedback_frames=self.path_samples, tracking_limited_frames=self.paced_samples,
                      tracking_limited_frames_by_joint=self.paced_by_axis.copy(),
                      max_path_send_gap_ms=1000 * self.max_path_send_gap,
                      max_send_pose_age_ms=1000 * self.max_send_pose_age,
                      reapproaches=self.reapproaches)
        if target_rotation is not None:
            result["rotation_error_deg"] = float(np.rad2deg(np.linalg.norm(rotation_error(target_rotation, self.rotation))))
        if self.handoff_samples:
            # Direct arrivals also need a trace of the last deceleration.
            fine = self.handoff_time is not None
            origin = self.handoff_time if fine else self.handoff_samples[-1][0]
            result["fine_handoff" if fine else "path_tail"] = [
                dict(t_s=t - origin, phase=phase, reference_rad=ref.tolist(), measured_rad=q.tolist(),
                     velocity_rad_s=v.tolist(), encoder_velocity_rad_s=dq.tolist(), torque_nm=tau.tolist(),
                     extra_damping_nm=None if damping is None else damping.tolist(),
                     friction_nm=None if friction is None else friction.tolist())
                for t, ref, q, v, dq, tau, friction, damping, phase in self.handoff_samples]
        motion = self.motion
        result["policy_evaluations"] = motion.policy_evaluations if motion else 0
        if result["policy_evaluations"]:
            result["refinement_policy"] = "pose_ppo" if target_rotation is not None else "xyz_ppo"
        if motion is not None:
            if isinstance(motion, PlannedMotion) and motion.rotation is not None:
                result["blend_updates"] = motion.blend_updates
                if motion.blend_updates:
                    result["blend_lead_ms"] = 1000 * motion.blend_lead
            result["goal_hold_interruptions"] = dict(motion.goal_hold_interruptions)
            if motion.fine:
                result["stage"] = "refinement"
            else:
                segment = motion.segment
                result.update(stage="start_bridge" if motion.has_start_bridge and motion.index == 0 else "path",
                              waypoint=motion.index + 1, waypoints=len(motion.waypoints),
                              waiting_for_settle=segment.elapsed >= segment.duration,
                              max_axis_speed_deg_s=float(np.rad2deg(np.max(np.abs(self.velocity)))),
                              segment_fraction=segment.elapsed / segment.duration,
                              waypoint_error_deg=np.rad2deg(segment.target - self.q).tolist())
        return result


class PolicyIK:
    """One controller owns the six arm motors from start() through end().

    XYZ and tolerance are in base-frame metres. Normal exit homes the six joints
    to their configured parking reference before disabling the drives.
    With hand_guiding=True, take over at the measured angles for manual guiding.
    Supply a supported arm at startup/shutdown and exclusive access to its CAN bus.
    """

    controller_name = "RRT-Connect + PolicyIK"

    def __init__(self, *, actor_path=None, pose_actor_path=None, config_path=DEFAULT_CONFIG, max_joint_speed=FIRST_TRIAL_SPEED,
                 max_fine_speed=FIRST_TRIAL_SPEED, max_home_speed=FIRST_TRIAL_SPEED,
                 j2_zero_tolerance_deg=DEFAULT_J2_ZERO_DEG,
                 j3_zero_tolerance_deg=DEFAULT_J3_ZERO_DEG, hand_guiding=False, pose_blend=True):
        for name, value in (("max_joint_speed", max_joint_speed), ("max_fine_speed", max_fine_speed),
                            ("max_home_speed", max_home_speed)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive (rad/s)")
        if not isinstance(hand_guiding, (bool, np.bool_)):
            raise TypeError("hand_guiding must be a boolean")
        if not isinstance(pose_blend, (bool, np.bool_)):
            raise TypeError("pose_blend must be a boolean")
        self._pose_blend = pose_blend
        self._start_for_guiding = hand_guiding
        self._speed = max_joint_speed
        self._fine_speed = min(max_joint_speed, max_fine_speed)
        self._home_speed = max_home_speed
        config = load_config(config_path)
        self.hardware_config = config
        self.arm_control_mode = config.arm_control_mode
        self.frame = config.frame
        weights = config.actor if actor_path is None else actor_path
        self._policy = JointPolicy(weights, config=config, pose_actor_path=pose_actor_path,
                                   j2_zero_tolerance_deg=j2_zero_tolerance_deg,
                                   j3_zero_tolerance_deg=j3_zero_tolerance_deg,
                                   use_gravity_feedforward=True)
        self._geometry = HardwareGeometry(self._policy)
        self._bus = DMBus(config) if config.arm == "dm" else RSBus(config)
        self._changed = Condition()
        self._lifecycle = Lock()
        self._stop = Event()
        self._thread = None
        self._running = False
        self._ready = False
        self._fault = None
        self._goal = self._home = self._motion = None
        self._closing = False
        self._motion_error = self._home_error = None
        self._request = Lock()
        self._xyz = None
        self._motor_velocity = None
        self._dm_vel_lpf = None
        self._rs_vel_lpf = None
        self._dm_err_lpf = np.zeros(6)
        self._dm_fric_hold = np.zeros(6)
        self._dm_integral = np.zeros(6)
        self._send_debt = 0.
        self._move_trace = None
        self._guide_origin = None
        self._guide_blend = 0.
        self._hold_epoch = 0
        self._hold_reason = self._hold_notice = None
        self._session = 0
        self._homed_and_disabled = False
        self._gc_guarded = False

    @property
    def homed_and_disabled(self):
        """True only after measured home and successful drive shutdown in this session."""
        with self._changed:
            return self._homed_and_disabled

    def start(self):
        """Read the actual pose, enable MIT hold there, then start the feedback loop."""
        with self._lifecycle:
            if self._thread is not None:
                self._check_can_move()
                return self
            self._stop.clear()
            with self._changed:
                if self._policy.tracking is not None:
                    self._policy.tracking.integral.fill(0.)
                    self._policy.tracking.ripple_guard.reset()
                if self._policy.urdf_ripple is not None:
                    self._policy.urdf_ripple.ripple_guard.reset()
                self._dm_integral.fill(0.)
                self._dm_err_lpf.fill(0.)
                self._dm_fric_hold.fill(0.)
                self._dm_vel_lpf = None
                self._rs_vel_lpf = None
                self._send_debt = 0.
                self._session += 1
                self._geometry.set_hand_guiding(self._start_for_guiding)
                self._guide_origin = None
                self._hold_reason = self._hold_notice = None
                self._homed_and_disabled = False
                self._fault = self._goal = self._xyz = self._home = None
                self._ready = self._closing = False
                self._motion = self._motion_error = self._home_error = None
            try:
                if not self._gc_guarded:
                    _enter_servo_gc_guard()
                    self._gc_guarded = True
                self._bus.connect()
                self._take_over()
                self._running = True
                self._thread = Thread(target=self._loop, name="PolicyIK-servo", daemon=False)
                self._thread.start()
                with self._changed:
                    if not self._changed.wait_for(lambda: self._ready or self._fault, timeout=2):
                        raise RuntimeError("Arm control loop did not acquire feedback")
                    self._check_running()
            except BaseException:
                self._finish()
                raise
        return self

    def _take_over(self):
        with ThreadPoolExecutor(max_workers=len(JOINTS)) as readers:
            _, q = self._bus.measured_start(readers, "Before switching drive mode")
            self._reset_at_measurement(q)  # Validate and seed a reference before any mode or enable write.
            folded_start = (not self._geometry.hand_guiding and self.hardware_config.arm == "dm"
                            and self.hardware_config.j3_positive_zero_tolerance_deg > 0
                            and self._policy.high[2] == 0
                            and abs(q[2]) <= DM_FOLDED_J3_LIMIT)
            folded_contacts = frozenset()
            j3_lead = 0.
            if folded_start:
                self._select_folded_hold(q)
                j3_lead = q[2] - self._policy.reference[2]
                model = self._geometry.model
                folded_contacts = frozenset(frozenset(model.body(name).id for name in pair)
                                            for pair in DM_FOLDED_CONTACT_PAIRS)
            folded_contacts = self._geometry.check_hold(q, self._policy.reference, initial_contact_pairs=folded_contacts)
            self._bus.configure_mode()
            stamp, q = self._bus.measured_start(readers, "After switching drive mode")
            self._check_takeover_pose(q, j3_lead=j3_lead)
            if not folded_start:
                self._reset_at_measurement(q)
            folded_contacts = self._geometry.check_hold(q, self._policy.reference, initial_contact_pairs=folded_contacts)
            # Keep the same hold targets throughout activation. After each blocking
            # acknowledgement, check the actual arm before sending to the enabled prefix.
            for index, name in enumerate(JOINTS):
                self._bus.enable_joint(index, stamp)
                stamp, q = self._bus.measured_start(readers, f"After enabling {name}")
                self._check_takeover_pose(q, j3_lead=j3_lead)
                folded_contacts = self._geometry.check_hold(q, self._policy.reference,
                                                            initial_contact_pairs=folded_contacts)
                self._gravity = self._compute_gravity(q)
                torque = self._gravity
                trace = RippleTrace() if self._bus.recording_torque else None
                if self._policy.tracking is not None and not self._geometry.hand_guiding:
                    torque = self._policy.tracking_torque(q, self._policy.reference, np.zeros(6), np.zeros(6),
                                                          ripple_trace=trace)
                self._bus.send(self._policy.reference, torque, stamp, ripple_trace=trace)
            if folded_start:
                stamp, q = self._finish_folded_start(readers, stamp, q, folded_contacts, j3_lead)
        self._previous_q, self._stamp = q, stamp
        self._axis_stamps = np.full(6, stamp)
        self._velocity = np.zeros(6)
        self._motor_velocity = None
        self._dm_vel_lpf = None
        self._rs_vel_lpf = None
        self._dm_err_lpf.fill(0.)
        self._dm_fric_hold.fill(0.)
        self._dm_integral.fill(0.)

    def _select_folded_hold(self, q):
        """Choose the nearest clear J3 target without folding back toward zero."""
        reference = self._policy.reference
        preferred = min(q[2], DM_FOLDED_J3_HOLD)
        reference[2] = preferred
        if self._geometry.guard.valid(reference):
            return
        # A wrist offset can leave link5 inside the margin at the nominal hold.
        # Only probe endpoints here. check_hold validates the entire sweep before enabling.
        for extra in DM_FOLD_EXTRA_LIFTS:
            candidate = preferred - extra
            if q[2] - candidate > DM_FOLD_MAX_LIFT:
                break
            reference[2] = candidate
            if self._geometry.guard.valid(reference):
                return
        # Report the original blocked hold through the normal collision check.
        reference[2] = preferred

    def _finish_folded_start(self, readers, stamp, q, folded_contacts, j3_lead):
        """Wait for actual clearance before starting the regular servo loop."""
        deadline = monotonic() + DM_FOLD_CLEAR_TIMEOUT
        clear_since = None
        while True:
            if q[2] <= DM_FOLD_CLEAR_J3 and not folded_contacts:
                if clear_since is None:
                    clear_since = stamp
                elif stamp - clear_since >= DM_FOLD_CLEAR_DWELL:
                    return stamp, q
            else:
                clear_since = None
            if self._stop.wait(1 / self._bus.rate):
                raise RuntimeError("DM folded startup interrupted")
            stamp, q = self._bus.measured_start(readers, "During DM folded startup")
            self._check_takeover_pose(q, j3_lead=j3_lead)
            folded_contacts = self._geometry.check_hold(q, self._policy.reference, initial_contact_pairs=folded_contacts)
            if monotonic() >= deadline:
                raise RuntimeError("DM folded startup timed out before J3 cleared the folded position")
            self._gravity = self._compute_gravity(q)
            self._bus.send(self._policy.reference, self._gravity, stamp)

    def _reset_at_measurement(self, q):
        if self._geometry.hand_guiding:
            self._policy.reference = six(q)
            self._policy.reset_history()
        else:
            self._policy.reset(q)

    def _check_takeover_pose(self, q, *, j3_lead=0.):
        if not self._geometry.hand_guiding:
            self._policy.check_feedback_limits(q)
        error = np.abs(self._policy.reference - q)
        limit = np.full(6, .04)
        if q[2] > self._policy.reference[2]:
            limit[2] = max(limit[2], j3_lead)
        axis = int(np.argmax(error - limit))
        if error[axis] > limit[axis]:
            raise RuntimeError(f"{JOINTS[axis]} tracking error {error[axis]:.4f} rad exceeds {limit[axis]:.2f} rad")

    def _check_running(self):
        if self._fault:
            raise ControlFault(f"PolicyIK control fault: {self._fault}")
        if not self._running:
            raise RuntimeError("PolicyIK is stopped")

    def _check_can_move(self):
        self._check_running()
        if self._closing or self._stop.is_set():
            raise RuntimeError("PolicyIK is shutting down")

    def pop_hold_notice(self):
        """Return the latest software-hold notice once, including faults while idle."""
        with self._changed:
            self._check_running()
            notice, self._hold_notice = self._hold_notice, None
            return notice

    def _require_feedback(self):
        self._check_running()
        self._bus.require_fresh(self._stamp, "Joint feedback")

    def _require_pose(self):
        self._require_feedback()
        if self._xyz is None:
            raise MotionRejected(self._hold_reason or "末端位姿不可用")

    def set_hand_guiding(self, enabled: bool):
        """Follow measured joints with compliant gains, or hold the measured pose."""
        if not isinstance(enabled, (bool, np.bool_)):
            raise TypeError("enabled must be a boolean")
        with self._changed:
            self._check_can_move()
            if self._request.locked():
                raise MotionRejected("运动进行中 / Motion is active")
            self._require_pose()
            if enabled and self.hardware_config.gravity_compensation is None:
                raise MotionRejected("配置缺少 gravity_compensation / Missing hand-guiding profile")
            if enabled == (self._guide_origin is not None):
                return
            previous_mode = self._geometry.hand_guiding
            if enabled:
                self._geometry.set_hand_guiding(True)
            try:
                self._hold_measured()
            except Exception:
                self._geometry.set_hand_guiding(previous_mode)
                raise
            self._guide_origin = self._policy.reference.copy() if enabled else None
            self._guide_started = monotonic()
            self._guide_blend = 0.
            self._hold_reason = self._hold_notice = None

    def _compute_gravity(self, q):
        tau = self._policy.gravity(q)
        if self._geometry.hand_guiding and self.hardware_config.gravity_compensation is not None:
            scale = np.asarray(self.hardware_config.gravity_compensation.tau_scale, dtype=float)
            limits = self._policy.model.effortLimit[:6]
            tau = np.clip(tau * scale, -limits, limits)
        return tau

    def get_gravity_torques(self):
        """Six host gravity feedforward torques (N·m)."""
        with self._changed:
            self._require_feedback()
            return self._gravity.copy()

    def set_mit_gains(self, kp, kd):
        """Safely update J1–J6 MIT kp/kd while holding stationary (for online auto-tuning)."""
        kp_arr = six(kp)
        kd_arr = six(kd)
        if np.any(kp_arr < 0.) or np.any(kd_arr < 0.):
            raise ValueError("MIT kp and kd must be finite and nonnegative")
        with self._changed:
            self._check_can_move()
            if self._goal is not None or self._home is not None:
                raise MotionRejected("Cannot update MIT gains while a motion is active")
            new_joints = tuple(
                replace(j, kp=float(p), kd=float(d))
                for j, p, d in zip(self.hardware_config.joints, kp_arr, kd_arr)
            )
            self.hardware_config = replace(self.hardware_config, joints=new_joints)
            self._bus.joints = new_joints
            self._bus.config = self.hardware_config
            self._policy.config = self.hardware_config
            if self._policy.tracking is not None:
                self._policy.tracking.integral.fill(0.)
            self._dm_integral.fill(0.)

    def set_friction_scale(self, friction_scale):
        """Safely update feedforward friction_scale while holding stationary."""
        if isinstance(friction_scale, (int, float)):
            val = float(friction_scale)
            if not np.isfinite(val) or not 0. <= val <= 1.:
                raise ValueError("friction_scale must lie in [0, 1]")
            parsed = val
        else:
            arr = six(friction_scale)
            if np.any(arr < 0.) or np.any(arr > 1.):
                raise ValueError("Per-axis friction_scale entries must lie in [0, 1]")
            parsed = tuple(float(v) for v in arr)
        with self._changed:
            self._check_can_move()
            if self._goal is not None or self._home is not None:
                raise MotionRejected("Cannot update friction_scale while a motion is active")
            self.hardware_config = replace(self.hardware_config, friction_scale=parsed)
            self._bus.config = self.hardware_config
            self._policy.config = self.hardware_config
            if self._policy.tracking is not None:
                self._policy.tracking.friction_scale = parsed

    def set_ripple_scale(self, ripple_scale):
        """Safely update feedforward ripple_scale (scalar, 6-axis, or per-harmonic) while stationary."""
        from .hardware_config import parse_ripple_scale
        parsed = parse_ripple_scale(ripple_scale)
        with self._changed:
            self._check_can_move()
            if self._goal is not None or self._home is not None:
                raise MotionRejected("Cannot update ripple_scale while a motion is active")
            self.hardware_config = replace(self.hardware_config, ripple_scale=parsed)
            self._bus.config = self.hardware_config
            self._policy.config = self.hardware_config
            if self._policy.tracking is not None:
                self._policy.tracking.ripple_scale = parsed
                self._policy.tracking.ripple_guard.reset()
            if self._policy.urdf_ripple is not None:
                self._policy.urdf_ripple.ripple_scale = parsed
                self._policy.urdf_ripple.ripple_guard.reset()

    def set_ripple_lead_s(self, ripple_lead_s):
        """Safely update per-axis cogging phase lead time (0–0.025 s) while stationary."""
        from .hardware_config import parse_ripple_lead_s
        parsed = parse_ripple_lead_s(ripple_lead_s)
        with self._changed:
            self._check_can_move()
            if self._goal is not None or self._home is not None:
                raise MotionRejected("Cannot update ripple_lead_s while a motion is active")
            self.hardware_config = replace(self.hardware_config, ripple_lead_s=parsed)
            self._bus.config = self.hardware_config
            self._policy.config = self.hardware_config

    def _follow_measured(self, stamp, q):
        duration = self.hardware_config.gravity_compensation.transition_s
        t = np.clip((stamp - self._guide_started) / duration, 0., 1.)
        blend = t * t * (3. - 2. * t)
        reference = (1. - blend) * self._guide_origin + blend * q
        self._policy.reference = reference
        self._guide_blend = blend

    def get_joint_positions(self):
        """Measured J1–J6 in radians."""
        with self._changed:
            self._require_feedback()
            return tuple(self._previous_q.tolist())

    def get_joint_state(self):
        """Latest angles, velocities and measured torques in radians, rad/s and Nm."""
        with self._changed:
            self._require_feedback()
            velocity = self._velocity if self._motor_velocity is None else self._motor_velocity
            return self._previous_q.copy(), velocity.copy(), self._bus.torques.copy()

    def get_pose(self):
        """Measured end-effector (x, y, z, roll, pitch, yaw), in metres/radians."""
        with self._changed:
            self._require_pose()
            return (*self._xyz.tolist(), *pin.rpy.matrixToRpy(self._rotation).tolist())

    def get_position(self):
        """Return the measured gripper centre (x, y, z) in base-frame metres."""
        with self._changed:
            self._require_pose()
            return tuple(self._xyz.tolist())

    def move_to_ik(self, x, y, z, *, tolerance=0.001, timeout=15.0, diagnostics=None):
        """Move to XYZ with free orientation."""
        return self._move(x, y, z, None, tolerance, timeout, diagnostics)

    def move_to_pose(self, x, y, z, roll=0., pitch=0., yaw=0., *, tolerance=.001,
                     timeout=15., diagnostics=None):
        """Reach end-effector XYZ and base-frame RPY. Angular tolerance is one degree."""
        return self._move(x, y, z, (roll, pitch, yaw), tolerance, timeout, diagnostics)

    def move_linear_pose(self, x, y, z, roll=None, pitch=None, yaw=None, *,
                         speed=None, step_m=.005, step_rad=np.deg2rad(2.),
                         tolerance=.001, timeout=15., refine=True, diagnostics=None):
        """Move TCP along a collision-verified straight Cartesian path (SE(3) geodesic).

        Leave roll/pitch/yaw as None to keep the current measured orientation.
        """
        if not self._request.acquire(blocking=False):
            raise RuntimeError("A move is already active")
        try:
            with self._changed:
                self._check_can_move()
                if self._guide_origin is not None:
                    raise MotionRejected("请先停止拖动 / End hand guiding before moving")
                session = self._session
            try:
                rpy = (roll, pitch, yaw)
                if all(v is None for v in rpy):
                    rotation = None
                elif any(v is None for v in rpy):
                    raise ValueError("Provide all three roll, pitch, yaw or leave all three None")
                else:
                    if not np.isfinite(rpy).all():
                        raise ValueError("roll, pitch and yaw must be finite radians")
                    rotation = pin.rpy.rpyToMatrix(*rpy)
                return self._execute_linear_move(
                    x, y, z, rotation, speed, step_m, step_rad, tolerance, timeout,
                    bool(refine), diagnostics, session)
            except ControlFault:
                raise
            except Exception as exc:
                with self._changed:
                    self._check_can_move()
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended") from exc
                if isinstance(exc, MotionRejected):
                    raise
                raise MotionRejected(str(exc)) from exc
        finally:
            self._request.release()

    def _execute_linear_move(self, x, y, z, rotation, speed, step_m, step_rad,
                             tolerance, timeout, refine, diagnostics, session):
        if diagnostics is not None:
            if not isinstance(diagnostics, dict):
                raise TypeError("diagnostics must be a dict")
            diagnostics.clear()
        goal = np.asarray([x, y, z], dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError("x, y and z must be finite base-frame coordinates in metres")
        if np.linalg.norm(goal) > self._policy.reach_radius:
            raise ValueError("Target is outside the arm's maximum geometric reach")
        use_speed = self._speed if speed is None else float(speed)
        if not all(np.isfinite(v) and v > 0 for v in (use_speed, step_m, step_rad, tolerance, timeout)):
            raise ValueError("speed, step_m, step_rad, tolerance and timeout must be finite and positive")
        trace = None
        resolved_rotation = rotation
        try:
            with self._changed:
                self._check_can_move()
                if not self._ready:
                    raise RuntimeError("PolicyIK has not acquired feedback")
                if session != self._session:
                    raise RuntimeError("PolicyIK session ended")
                if self._xyz is None:
                    raise MotionRejected(self._hold_reason or "末端位姿不可用")
                if self._geometry.hand_guiding:
                    self._policy.check_feedback_limits(self._previous_q)
                    ref = self._policy.reference
                    if np.any(ref < self._geometry.ik_low) or np.any(ref > self._geometry.ik_high):
                        raise MotionRejected("拖动到 IK 范围内再运动 / Guide inside IK limits before moving")
                    self._geometry.set_hand_guiding(False)
                if diagnostics is not None:
                    trace = self._move_trace = _MoveTrace(self._previous_q.copy(), self._policy.reference.copy(),
                                                          self._xyz, self._rotation, self._velocity,
                                                          self._motor_velocity)
                deadline = monotonic() + timeout
                epoch = self._hold_epoch
                measured = self._previous_q.copy()
                reference = self._policy.reference.copy()
            lin_param = DEFAULT_LINEAR_PARAM
            knots, endpoint, resolved_rotation = self._geometry.plan_linear(
                measured, goal, tolerance, rotation, reference=reference,
                step_m=step_m, step_rad=step_rad, parameterization=lin_param)
            join_reference = None
            spline_knots = knots
            if not np.array_equal(reference, knots[0]) and len(knots) >= 2:
                # Smoothly taper any residual static sag over the leading knots instead of
                # slamming a single-step discontinuity into knot 0 (which rings C2 splines).
                joined = knots.copy()
                n_blend = min(len(knots), max(6, len(knots) // 4))
                fade = (1. - np.linspace(0., 1., n_blend)) ** 3
                joined[:n_blend] = joined[:n_blend] + fade[:, None] * (reference - knots[0])
                if self._geometry.verify_spline(joined, parameterization=lin_param):
                    join_reference = reference
                    spline_knots = joined
            lin_shaper, lin_min_ramp = self._resolve_trajectory_shaper(
                spline_knots, override=DEFAULT_LINEAR_SHAPER, linear=True)
            if not refine:
                exec_knots = (spline_knots if join_reference is not None
                              else (knots if np.max(np.abs(knots[0] - reference)) <= 1e-6
                                    else np.vstack([reference, knots])))
                if (exec_knots is not spline_knots
                        and not self._geometry.verify_spline(exec_knots, parameterization=lin_param)):
                    raise MotionRejected("Linear spline start bridge violates joint limits or collision model")
                lin_shaper = self._verify_or_drop_shaper(exec_knots, use_speed, lin_param, lin_shaper, lin_min_ramp)
                motion = ContinuousTrajectoryMotion(
                    self._geometry, self._policy, exec_knots, use_speed, goal, resolved_rotation,
                    parameterization=lin_param, input_shaper=lin_shaper, min_ramp_s=lin_min_ramp)
                with self._changed:
                    self._check_can_move()
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended during planning")
                    if self._hold_epoch != epoch:
                        raise MotionRejected(self._hold_reason or "规划期间进入保持")
                    self._bus.require_fresh(self._stamp, "After linear trajectory verification")
                    if np.max(np.abs(self._previous_q - measured)) > .04:
                        raise MotionRejected("Measured pose changed during planning")
                    if monotonic() >= deadline:
                        return False
                    self._hold_reason = self._hold_notice = None
                    self._motion = motion
                    if trace is not None:
                        trace.motion = motion
                    self._goal, self._tolerance = goal, tolerance
                    self._deadline, self._motion_error, self._reached = deadline, None, False
                    try:
                        self._changed.wait_for(lambda: self._goal is None or not self._running
                                               or self._session != session, max(0., deadline - monotonic()))
                        if self._session != session:
                            raise RuntimeError("PolicyIK session ended")
                        self._check_can_move()
                        if self._motion_error is not None:
                            raise self._motion_error
                        return self._reached
                    finally:
                        if self._session == session:
                            self._goal = self._motion = None
                            if (not self._reached and self._motion_error is None and self._running
                                    and not self._closing and not self._stop.is_set()):
                                try:
                                    self._hold_measured()
                                except Exception as exc:
                                    self._fault = f"Cannot verify hold after interrupted linear move: {exc}"
                                    self._running = False
                                    self._stop.set()
                                    self._changed.notify_all()
                                    raise ControlFault(self._fault) from exc
            # refine=True: stream the C2 Cartesian straight-line spline via PlannedMotion so
            # early tail blending + 6D PolicyIK PPO refinement confirm < 1 mm / 1 deg.
            for attempt in range(MAX_REFINEMENT_REAPPROACHES + 1):
                if attempt > 0:
                    with self._changed:
                        self._check_can_move()
                        if session != self._session:
                            raise RuntimeError("PolicyIK session ended")
                        if self._xyz is None:
                            raise MotionRejected(self._hold_reason or "末端位姿不可用")
                        if monotonic() >= deadline:
                            return False
                        epoch = self._hold_epoch
                        measured = self._previous_q.copy()
                        reference = self._policy.reference.copy()
                    path, endpoint = self._geometry.plan(measured, goal, tolerance, endpoint, resolved_rotation)
                    join_reference = None
                    if (not np.array_equal(reference, path[0])
                            and self._geometry.can_join_first_edge(reference, path)):
                        join_reference = reference
                    effective_route = [join_reference, *path[1:]] if join_reference is not None else path
                    spline_knots = self._geometry.smooth_path(effective_route)
                else:
                    path = list(knots)
                    lin_shaper = self._verify_or_drop_shaper(
                        spline_knots, use_speed, lin_param, lin_shaper, lin_min_ramp)
                retry = False
                with self._changed:
                    self._check_can_move()
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended during planning")
                    if self._hold_epoch != epoch:
                        raise MotionRejected(self._hold_reason or "规划期间进入保持")
                    if monotonic() >= deadline:
                        return False
                    if attempt == 0 and np.max(np.abs(self._previous_q - measured)) > .04:
                        raise MotionRejected("Measured pose changed during planning")
                    self._hold_reason = self._hold_notice = None
                    self._motion = self._install_path(
                        path, use_speed, goal, join_reference=join_reference,
                        rotation=resolved_rotation, spline_knots=spline_knots,
                        fallback_spline_knots=knots if attempt == 0 else None,
                        spline_parameterization=lin_param if attempt == 0 else "chord",
                        input_shaper=lin_shaper if attempt == 0 else None,
                        min_ramp_s=lin_min_ramp if attempt == 0 else 0.)
                    if trace is not None:
                        trace.motion = self._motion
                    self._goal, self._tolerance = goal, tolerance
                    self._deadline, self._motion_error, self._reached = deadline, None, False
                    try:
                        self._changed.wait_for(lambda: self._goal is None or not self._running
                                               or self._session != session, max(0., deadline - monotonic()))
                        if self._session != session:
                            raise RuntimeError("PolicyIK session ended")
                        self._check_can_move()
                        if self._motion_error is not None:
                            if (isinstance(self._motion_error, RefinementStalled)
                                    and self._motion_error.recoverable
                                    and attempt < MAX_REFINEMENT_REAPPROACHES
                                    and monotonic() < deadline):
                                retry = True
                                if trace is not None:
                                    trace.reapproaches += 1
                            else:
                                raise self._motion_error
                        else:
                            return self._reached
                    finally:
                        if self._session == session:
                            self._goal = self._motion = None
                            if (not self._reached and self._motion_error is None and self._running
                                    and not self._closing and not self._stop.is_set()):
                                try:
                                    self._hold_measured()
                                except Exception as exc:
                                    self._fault = f"Cannot verify hold after interrupted linear move: {exc}"
                                    self._running = False
                                    self._stop.set()
                                    self._changed.notify_all()
                                    raise ControlFault(self._fault) from exc
                if not retry:
                    return False
        finally:
            if trace is not None:
                with self._changed:
                    if self._move_trace is trace:
                        self._move_trace = None
                diagnostics.update(trace.report(goal, resolved_rotation))

    def follow_joint_trajectory(self, waypoints, *, speed=None, timeout=None, diagnostics=None, _on_feedback=None):
        """Stream a continuous, collision-verified 6-joint spline without stopping at interior knots."""
        if not self._request.acquire(blocking=False):
            raise RuntimeError("A move is already active")
        try:
            with self._changed:
                self._check_can_move()
                if self._guide_origin is not None:
                    raise MotionRejected("请先停止拖动 / End hand guiding before moving")
                session = self._session
            try:
                return self._execute_trajectory(waypoints, speed, timeout, diagnostics, session, _on_feedback)
            except ControlFault:
                raise
            except Exception as exc:
                with self._changed:
                    self._check_can_move()
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended") from exc
                if isinstance(exc, MotionRejected):
                    raise
                raise MotionRejected(str(exc)) from exc
        finally:
            self._request.release()

    def _execute_trajectory(self, waypoints, speed, timeout, diagnostics, session, on_feedback):
        if diagnostics is not None:
            if not isinstance(diagnostics, dict):
                raise TypeError("diagnostics must be a dict")
            diagnostics.clear()
        pts = np.asarray(waypoints, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 6 or len(pts) < 2 or not np.isfinite(pts).all():
            raise ValueError("waypoints must be an (N, 6) array of finite joint angles in radians (N >= 2)")
        use_speed = self._speed if speed is None else float(speed)
        if not np.isfinite(use_speed) or use_speed <= 0:
            raise ValueError("speed must be finite and positive (rad/s)")
        trace = None
        goal = rotation = None
        try:
            with self._changed:
                self._check_can_move()
                if not self._ready:
                    raise RuntimeError("PolicyIK has not acquired feedback")
                if session != self._session:
                    raise RuntimeError("PolicyIK session ended")
                if self._xyz is None:
                    raise MotionRejected(self._hold_reason or "末端位姿不可用")
                if self._geometry.hand_guiding:
                    self._policy.check_feedback_limits(self._previous_q)
                    ref = self._policy.reference
                    if np.any(ref < self._geometry.ik_low) or np.any(ref > self._geometry.ik_high):
                        raise MotionRejected("拖动到 IK 范围内再运动 / Guide inside IK limits before moving")
                    self._geometry.set_hand_guiding(False)
                epoch = self._hold_epoch
                measured = self._previous_q.copy()
                reference = self._policy.reference.copy()
                if diagnostics is not None:
                    trace = self._move_trace = _MoveTrace(measured, reference, self._xyz, self._rotation,
                                                          self._velocity, self._motor_velocity)
            knots = pts if np.max(np.abs(pts[0] - reference)) <= 1e-6 else np.vstack([reference, pts])
            with self._geometry.plan_lock:
                planner = self._geometry.planner
                planner.sync()
                if not planner.valid(knots[0]):
                    raise MotionRejected("Starting pose violates the collision model")
                for a, b in zip(knots, knots[1:]):
                    if not planner.edge_valid(a, b):
                        raise MotionRejected("Trajectory violates joint limits or collision model")
            goal, rotation, _ = self._policy.fk(knots[-1])
            if not self._geometry.verify_spline(knots):
                raise MotionRejected("Spline interior violates joint limits or collision model")
            traj_shaper, traj_min_ramp = self._resolve_trajectory_shaper(
                knots, override=DEFAULT_TRAJ_SHAPER, linear=False)
            traj_shaper = self._verify_or_drop_shaper(knots, use_speed, "uniform", traj_shaper, traj_min_ramp)
            motion = ContinuousTrajectoryMotion(
                self._geometry, self._policy, knots, use_speed, goal, rotation,
                input_shaper=traj_shaper, min_ramp_s=traj_min_ramp)
            motion.on_feedback = on_feedback
            use_timeout = motion.timeout if timeout is None else float(timeout)
            if not np.isfinite(use_timeout) or use_timeout <= 0:
                raise ValueError("timeout must be positive")
            with self._changed:
                self._check_can_move()
                if self._session != session:
                    raise RuntimeError("PolicyIK session ended during planning")
                if self._hold_epoch != epoch:
                    raise MotionRejected(self._hold_reason or "规划期间进入保持")
                self._bus.require_fresh(self._stamp, "After trajectory verification")
                if np.max(np.abs(self._previous_q - measured)) > .04:
                    raise MotionRejected("Measured pose changed during planning")
                self._hold_reason = self._hold_notice = None
                self._motion = motion
                if trace is not None:
                    trace.motion = motion
                self._goal, self._tolerance = goal, .002
                self._deadline = monotonic() + use_timeout
                self._motion_error, self._reached = None, False
                try:
                    self._changed.wait_for(lambda: self._goal is None or not self._running
                                           or self._session != session, max(0., self._deadline - monotonic()))
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended")
                    self._check_can_move()
                    if self._motion_error is not None:
                        raise self._motion_error
                    return self._reached
                finally:
                    if self._session == session:
                        self._goal = self._motion = None
                        if (not self._reached and self._motion_error is None and self._running
                                and not self._closing and not self._stop.is_set()):
                            try:
                                self._hold_measured()
                            except Exception as exc:
                                self._fault = f"Cannot verify hold after interrupted trajectory: {exc}"
                                self._running = False
                                self._stop.set()
                                self._changed.notify_all()
                                raise ControlFault(self._fault) from exc
        finally:
            if trace is not None:
                with self._changed:
                    if self._move_trace is trace:
                        self._move_trace = None
                    if goal is not None:
                        diagnostics.update(trace.report(goal, rotation))

    def _move(self, x, y, z, rpy, tolerance, timeout, diagnostics):
        if not self._request.acquire(blocking=False):
            raise RuntimeError("A move is already active")
        try:
            with self._changed:
                self._check_can_move()
                if self._guide_origin is not None:
                    raise MotionRejected("请先停止拖动 / End hand guiding before moving")
                session = self._session
            try:
                rotation = None
                if rpy is not None:
                    if not np.isfinite(rpy).all():
                        raise ValueError("roll, pitch and yaw must be finite radians")
                    rotation = pin.rpy.rpyToMatrix(*rpy)
                return self._execute_move(x, y, z, rotation, tolerance, timeout, diagnostics, session)
            except ControlFault:
                raise
            except Exception as exc:
                with self._changed:
                    self._check_can_move()
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended") from exc
                if isinstance(exc, MotionRejected):
                    raise
                raise MotionRejected(str(exc)) from exc
        finally:
            self._request.release()

    def _execute_move(self, x, y, z, rotation, tolerance, timeout, diagnostics, session):
        if diagnostics is not None:
            if not isinstance(diagnostics, dict):
                raise TypeError("diagnostics must be a dict")
            diagnostics.clear()
        goal = np.asarray([x, y, z], dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError("x, y and z must be finite base-frame coordinates in metres")
        if np.linalg.norm(goal) > self._policy.reach_radius:
            raise ValueError("Target is outside the arm's maximum geometric reach")
        if not all(np.isfinite(v) and v > 0 for v in (tolerance, timeout)):
            raise ValueError("tolerance (m) and timeout (s) must be positive")
        trace = None
        try:
            with self._changed:
                self._check_can_move()
                if not self._ready:
                    raise RuntimeError("PolicyIK has not acquired feedback")
                if session != self._session:
                    raise RuntimeError("PolicyIK session ended")
                if self._xyz is None:
                    raise MotionRejected(self._hold_reason or "末端位姿不可用")
                if self._geometry.hand_guiding:
                    self._policy.check_feedback_limits(self._previous_q)
                    ref = self._policy.reference
                    if np.any(ref < self._geometry.ik_low) or np.any(ref > self._geometry.ik_high):
                        raise MotionRejected("拖动到 IK 范围内再运动 / Guide inside IK limits before moving")
                    self._geometry.set_hand_guiding(False)
                if diagnostics is not None:
                    trace = self._move_trace = _MoveTrace(self._previous_q.copy(), self._policy.reference.copy(),
                                                          self._xyz, self._rotation, self._velocity,
                                                          self._motor_velocity)
                deadline = monotonic() + timeout

            endpoint = None
            for attempt in range(MAX_REFINEMENT_REAPPROACHES + 1):
                with self._changed:
                    self._check_can_move()
                    if session != self._session:
                        raise RuntimeError("PolicyIK session ended")
                    if self._xyz is None:
                        raise MotionRejected(self._hold_reason or "末端位姿不可用")
                    if monotonic() >= deadline:
                        return False
                    epoch = self._hold_epoch
                    measured = self._previous_q.copy()
                    reference = self._policy.reference.copy()
                # Numerical IK and OMPL run on this thread, outside the bus lock.
                path, endpoint = self._geometry.plan(measured, goal, tolerance, endpoint, rotation)
                join_reference = None
                if (not np.array_equal(reference, path[0])
                        and self._geometry.can_join_first_edge(reference, path)):
                    join_reference = reference
                effective_route = [join_reference, *path[1:]] if join_reference is not None else path
                spline_knots = self._geometry.smooth_path(effective_route)
                pose_shaper = None
                pose_min_ramp = 0.
                if spline_knots is not None and attempt == 0:
                    pose_shaper, pose_min_ramp = self._resolve_trajectory_shaper(
                        spline_knots, override=DEFAULT_TRAJ_SHAPER, linear=False)
                    pose_shaper = self._verify_or_drop_shaper(
                        spline_knots, self._speed, "chord", pose_shaper, pose_min_ramp)
                retry = False
                with self._changed:
                    self._check_can_move()
                    if self._session != session:
                        raise RuntimeError("PolicyIK session ended during planning")
                    if self._hold_epoch != epoch:
                        raise MotionRejected(self._hold_reason or "规划期间进入保持")
                    if monotonic() >= deadline:
                        return False
                    self._hold_reason = self._hold_notice = None
                    self._motion = self._install_path(path, self._speed, goal, join_reference=join_reference,
                                                      rotation=rotation, spline_knots=spline_knots,
                                                      input_shaper=pose_shaper, min_ramp_s=pose_min_ramp)
                    if trace is not None:
                        trace.motion = self._motion
                    self._goal, self._tolerance = goal, tolerance
                    self._deadline, self._motion_error, self._reached = deadline, None, False
                    try:
                        self._changed.wait_for(lambda: self._goal is None or not self._running
                                               or self._session != session, max(0., deadline - monotonic()))
                        if self._session != session:
                            raise RuntimeError("PolicyIK session ended")
                        self._check_can_move()
                        if self._motion_error is not None:
                            if (isinstance(self._motion_error, RefinementStalled)
                                    and self._motion_error.recoverable
                                    and attempt < MAX_REFINEMENT_REAPPROACHES
                                    and monotonic() < deadline):
                                retry = True
                                if trace is not None:
                                    trace.reapproaches += 1
                            else:
                                raise self._motion_error
                        else:
                            return self._reached
                    finally:
                        if self._session == session:
                            self._goal = self._motion = None
                            if (not self._reached and self._motion_error is None and self._running
                                    and not self._closing and not self._stop.is_set()):
                                # Stop pursuing the last moving reference under the same lock as servo output.
                                try:
                                    self._hold_measured()
                                except Exception as exc:
                                    self._fault = f"Cannot verify hold after interrupted move: {exc}"
                                    self._running = False
                                    self._stop.set()
                                    self._changed.notify_all()
                                    raise ControlFault(self._fault) from exc
                if not retry:
                    return False
        finally:
            if trace is not None:
                with self._changed:
                    if self._move_trace is trace:
                        self._move_trace = None
                # The detached trace can be formatted without holding the servo lock.
                diagnostics.update(trace.report(goal, rotation))

    def _resolve_trajectory_shaper(self, knots, *, override="auto", linear=False):
        """Resolve pose-scheduled EI/ZVD input shaper and minimum ramp duration for a spline."""
        if override is None:
            return None, 0.
        if override != "auto":
            return override, 0.
        ms = self.hardware_config.modal_shaper
        if ms is not None:
            pts = np.asarray(knots, dtype=float)
            idx = np.unique(np.linspace(0, len(pts) - 1, min(24, len(pts)), dtype=int))
            freqs = []
            zetas = []
            for k in idx:
                xyz, _, _ = self._policy.fk(pts[k])
                fn_k, zt_k = ms.query(float(np.hypot(xyz[0], xyz[1])))
                freqs.append(fn_k)
                zetas.append(zt_k)
            # Bias slightly toward the lowest-frequency (farther reach) end; EI's notch naturally
            # extends higher so one shaper suppresses the full reach span of the segment.
            fn_eff = 0.65 * float(np.min(freqs)) + 0.35 * float(np.median(freqs))
            zt_eff = float(np.median(zetas))
            shaper = (make_ei_shaper(fn_eff, zt_eff, ms.v_tol) if ms.shaper_type == "ei"
                      else make_zvd_shaper(fn_eff, zt_eff))
            return shaper, ms.min_ramp_s
        if linear:
            return make_zvd_shaper(6.0 if self.hardware_config.arm == "dm" else 6.8, zeta=0.15), 0.
        return None, 0.

    def _verify_or_drop_shaper(self, knots, speed, parameterization, shaper, min_ramp_s):
        """Verify collision/limit clearance of a shaped spline, falling back to unshaped if tight."""
        if shaper is None or knots is None or len(knots) < 2:
            return None
        from .motion import JointTrajectorySegment
        seg = JointTrajectorySegment(
            knots, speed, parameterization=parameterization,
            input_shaper=shaper, min_ramp_s=min_ramp_s)
        return shaper if self._geometry.verify_shaped_segment(seg) else None

    def _install_path(self, path, speed, goal, *, join_reference=None, rotation=None,
                      spline_knots=None, fallback_spline_knots=None, spline_parameterization="chord",
                      input_shaper=None, min_ramp_s=0.):
        # Called under _changed with the newest encoder frame. Bridge the small
        # drift during planning explicitly, before accepting the planned route.
        self._bus.require_fresh(self._stamp, "After motion planning")
        q = self._previous_q
        if np.max(np.abs(q - path[0])) > .04:
            raise MotionRejected("Measured pose changed during planning")
        self._geometry.check_step(q, self._policy.reference, path[0], np.zeros(6))
        if (join_reference is not None and np.array_equal(join_reference, self._policy.reference)
                and np.max(np.abs(q - path[0])) <= WAYPOINT_TOLERANCE):
            # The arm already occupies the planning origin. Interpolate from the
            # last sent reference along the independently verified first edge.
            path = [join_reference, *path[1:]]
        if spline_knots is not None and not np.allclose(spline_knots[0], path[0], atol=1e-9):
            if (fallback_spline_knots is not None
                    and np.allclose(fallback_spline_knots[0], path[0], atol=1e-9)):
                spline_knots = fallback_spline_knots
            else:
                spline_knots = None
        return PlannedMotion(self._geometry, self._policy, path, speed, goal, rotation,
                             fine_speed=self._fine_speed, pose_blend=self._pose_blend,
                             spline_knots=spline_knots,
                             spline_parameterization=spline_parameterization,
                             input_shaper=input_shaper,
                             min_ramp_s=min_ramp_s)

    def _read_joints(self, after=None):
        sample = self._bus.feedback(after=after)
        if sample is None:
            return
        stamp, q, self._motor_velocity = sample
        elapsed = stamp - self._stamp
        self._bus.require_fresh(stamp, "Encoder feedback")
        if elapsed < 0:
            raise RuntimeError("Invalid arm feedback timestamp")
        if not self._geometry.hand_guiding:
            self._policy.check_feedback_limits(q)
        # Each encoder has its own acquisition time. A cached axis contributes no
        # new difference, while the other five can still update the coast check.
        axis_stamps = np.asarray(self._bus.sample_times)
        intervals = axis_stamps - self._axis_stamps
        updated = intervals > 0
        velocity = self._velocity.copy() if self._motor_velocity is None else self._motor_velocity.copy()
        np.divide(q - self._previous_q, intervals, out=velocity, where=updated)
        self._axis_stamps = axis_stamps
        self._velocity = velocity
        self._previous_q, self._stamp = q, stamp
        return elapsed

    def _feedback_tick(self, after):
        elapsed = self._read_joints(after)
        if elapsed is None:
            return
        q, stamp = self._previous_q, self._stamp
        try:
            self._gravity = self._compute_gravity(q)
            if self._geometry.hand_guiding or self._hold_reason is not None:
                self._rs_vel_lpf = None
            if self._policy.tracking is not None and self._ready and not self._geometry.hand_guiding and elapsed > 0:
                velocity, _ = self._tracking_derivatives()
                self._policy.tracking.update_integral(q, self._policy.reference, velocity, elapsed)
            elif self.hardware_config.arm == "dm" and self._ready and elapsed > 0:
                if self._geometry.hand_guiding or self._hold_reason is not None:
                    self._dm_integral.fill(0.)
                    self._dm_err_lpf.fill(0.)
                    self._dm_fric_hold.fill(0.)
                    self._dm_vel_lpf = None
                else:
                    dt_i = min(elapsed, .05)
                    active = self._goal is not None or self._home is not None
                    if active:
                        velocity, _ = self._tracking_derivatives()
                        # Smoothly tighten deadband & integral near rest (where friction FF fades to 0
                        # and serial lag v*7ms vanishes) while keeping cruise sweeps gentle and smooth.
                        slow = np.exp(-(velocity / DM_I_LOW_SPEED) ** 2)
                        ki_eff = DM_KI + slow * (DM_KI_STATIC - DM_KI)
                        deadband = DM_I_DEADBAND + slow * (DM_I_STATIC_DEADBAND - DM_I_DEADBAND)
                        error = (self._policy.reference - velocity * DM_FEEDBACK_DELAY) - q
                        residual = np.sign(error) * np.maximum(np.abs(error) - deadband, 0.)
                        reversing = (velocity * self._dm_integral) < 0.
                        self._dm_integral *= np.exp(-dt_i * np.where(reversing, 8., 0.))
                        self._dm_integral += (ki_eff * self.hardware_config.ki_scale) * residual * dt_i
                        np.clip(self._dm_integral, -DM_I_LIMIT, DM_I_LIMIT, out=self._dm_integral)
                    # Hold settled integral while stationary after arrival so the arm does not sag.
            if (self._ready and not self._geometry.hand_guiding and elapsed > 0
                    and (self._goal is not None or self._home is not None)):
                self._update_ripple_guard(q, elapsed)
            if self._guide_origin is not None:
                self._follow_measured(stamp, q)
            if self._home is not None and self._geometry.hand_guiding and self.hardware_config.arm == "rs":
                self._check_guided_home_start(q)
            self._geometry.check_hold(q, self._policy.reference, parking=self._home is not None)
            self._xyz, self._rotation, _ = self._policy.fk(q)
        except Exception as exc:
            self._xyz = None
            self._pause_motion(exc)
        else:
            if elapsed > 0:
                self._try_advance(elapsed, stamp, sending=False)
        self._ready = True
        self._changed.notify_all()

    def _update_ripple_guard(self, q, elapsed):
        tracking = self._policy.tracking
        if tracking is not None and tracking.has_active_ripple():
            guard = tracking.ripple_guard
            unscaled = tracking.ripple_torque(q) * tracking.urdf_ripple.active_axes_mask()
        elif self._policy.urdf_ripple is not None and self._policy.urdf_ripple.has_active_scale():
            guard = self._policy.urdf_ripple.ripple_guard
            unscaled = self._policy.urdf_ripple.unscaled_torque(q) * self._policy.urdf_ripple.active_axes_mask()
        else:
            return
        vel = self._velocity if self._motor_velocity is None else self._motor_velocity
        _, acc = self._tracking_derivatives()
        tripped = guard.update(vel, self._bus.torques, self._gravity, unscaled, elapsed, acceleration=acc)
        for j, alpha in tripped:
            msg = (f"{JOINTS[j]} 齿槽前馈疑似错相 (α={alpha:+.2f})，已自动平滑关闭该轴齿槽补偿，"
                   f"建议重跑 examples/13_ripple_calibrate.py / "
                   f"Auto-muted out-of-phase cogging ripple on {JOINTS[j]}")
            print(f"警告/Warning · {msg}", file=sys.stderr, flush=True)
            if self._hold_notice is None:
                self._hold_notice = msg

    def _send_hold(self):
        # Capture one stationary reference, then keep it fixed across subsequent faults.
        if self._hold_reason is None:
            self._hold_measured()
        else:
            previous = self._policy.reference
            try:
                self._check_stationary_step(previous, previous)
            except MotionRejected:
                self._hold_measured()
        self._geometry.check_hold(self._previous_q, self._policy.reference)
        self._gravity = self._compute_gravity(self._previous_q)
        self._guide_origin = None
        self._bus.send(self._policy.reference, self._gravity, self._stamp)

    def _pause_motion(self, reason, *, refresh=False):
        message = str(reason) or type(reason).__name__
        try:
            if not refresh:
                try:
                    self._send_hold()
                except Exception:
                    refresh = True
            if refresh:
                # A delayed calculation or partial send may have left the arm elsewhere.
                # Re-read all drives before a single verified stationary send.
                if self._read_joints() is None:
                    raise RuntimeError("Missing six-axis feedback")
                self._send_hold()
        except Exception as hold_error:
            raise ControlFault(f"{message}；无法维持六轴保持。{hold_error}") from hold_error
        if self._hold_reason != message:
            self._hold_notice = message
        self._hold_epoch += 1
        self._hold_reason = message
        if self._home is not None:
            self._home_error, self._home = MotionRejected(message), None
        if self._goal is not None:
            self._motion_error = reason if isinstance(reason, MotionRejected) else MotionRejected(message)
            self._goal = self._motion = None
            self._reached = False
        self._changed.notify_all()

    def _try_advance(self, interval, stamp, *, sending):
        if self._goal is None and self._home is None:
            return
        previous = self._policy.reference.copy()
        try:
            self._advance_motion(interval, stamp, sending=sending)
        except Exception as exc:
            # Never send a partially computed candidate after an actor or path error.
            self._policy.reference = previous
            self._pause_motion(exc)

    def _advance_motion(self, interval, stamp, *, sending):
        motion = self._home
        if motion is None:
            if self._goal is None:
                return
            if monotonic() >= self._deadline:
                self._goal = None
                self._changed.notify_all()
                return
            motion = self._motion
            # Calibration callbacks only collect samples or raise. Run in the
            # servo loop so _try_advance enters verified hold on the same tick.
            if not sending and getattr(motion, "on_feedback", None) is not None:
                velocity = self._velocity if self._motor_velocity is None else self._motor_velocity
                motion.on_feedback(stamp, self._policy.reference, self._previous_q, velocity,
                                   self._bus.torques, self._gravity)
        # Walk the checked joint-space edge at the MIT send rate. Arrival,
        # transfer to the next waypoint and policy inference require new feedback.
        if motion.traversing and not sending and motion.goal is not None:
            motion.pace_from_feedback(self._previous_q, self._feedback_dt())
        if motion.done:
            return
        if sending:
            if motion.traversing:
                motion.stream_path(interval, self._previous_q, self._velocity)
            elif getattr(motion, "fine_streaming", False):
                motion.stream_fine(interval, self._previous_q, self._velocity)
            return
        if motion.traversing:
            if isinstance(motion, PlannedMotion) and motion.goal is not None:
                motion.blend_path(interval, stamp, self._previous_q, self._velocity, self._xyz, self._rotation,
                                  self._tolerance)
            return
        if isinstance(motion, PlannedMotion):
            motion.advance(interval, stamp, self._previous_q, self._velocity, self._xyz, self._rotation,
                           0. if motion is self._home else self._tolerance,
                           motor_velocity=self._motor_velocity, interpolate_fine=True)
        else:
            motion.advance(interval, stamp, self._previous_q, self._velocity, self._xyz, self._rotation,
                           0. if motion is self._home else self._tolerance,
                           motor_velocity=self._motor_velocity)
        if motion.done and motion is not self._home:
            self._goal, self._reached = None, True
            self._changed.notify_all()

    def _tracking_derivatives(self):
        motion = self._home
        if motion is None and self._goal is not None:
            motion = self._motion
        if motion is not None and not motion.done:
            if motion.traversing:
                velocity, acceleration = motion.segment.derivatives()
                if isinstance(motion, PlannedMotion) and motion.fine_streaming:
                    return velocity + motion.ramp.velocity, acceleration + motion.ramp.acceleration
                return velocity, acceleration
            if getattr(motion, "fine_streaming", False):
                return motion.ramp.velocity, motion.ramp.acceleration
        return np.zeros(6), np.zeros(6)

    def _send_tick(self, last_send, send_period, read_due, epoch):
        now = monotonic()
        raw_dt = max(0., now - last_send)
        # Keep every single-tick step <= send_period (preserving speed/rate bounds) while
        # carrying up to 2*send_period of OS/CAN stall deficit to catch-up ticks.
        if self._goal is None and self._home is None:
            self._send_debt = 0.
            step_dt = min(raw_dt, send_period)
        else:
            total_dt = raw_dt + self._send_debt
            step_dt = min(total_dt, send_period)
            self._send_debt = min(max(0., total_dt - step_dt), 2. * send_period)
        self._try_advance(step_dt, now, sending=True)
        if self._hold_epoch == epoch:  # Entering hold already sent its verified reference.
            friction = damping = None
            trace = RippleTrace() if self._bus.recording_torque else None
            tracking = not self._geometry.hand_guiding and self._hold_reason is None
            if tracking:
                velocity, acceleration = self._tracking_derivatives()
                motion = self._home if self._home is not None else (self._motion if self._goal is not None else None)
                smooth_ff = (motion is not None and not motion.done
                             and (motion.traversing or getattr(motion, "fine_streaming", False)))
                vel_ff = np.clip(velocity, -1.5, 1.5)
            if self._policy.tracking is not None and tracking:
                q_ff = self._policy.reference if smooth_ff else self._previous_q
                # Evaluate high-order magnetic cogging at the extrapolated physical rotor angle
                # (measured angle + smooth reference velocity * sample age) so tracking lag never
                # shifts k=126/240 ripple feedforward out of phase.
                age = (np.clip(now - self._axis_stamps, 0., .02)
                       + np.asarray(self.hardware_config.ripple_lead_s, dtype=float)) if smooth_ff else 0.
                q_rotor = self._previous_q + velocity * age
                rip_vel = velocity if smooth_ff else None
                fric_acc = _midpath_friction_accel(motion, acceleration)
                rs_strib = RS_STRIBECK_BOOST if smooth_ff else None
                friction = self._policy.tracking.friction_torque(
                    velocity, acceleration=fric_acc, stribeck_boost=rs_strib)
                tau = self._policy.tracking_torque(q_ff, self._policy.reference, velocity, acceleration,
                                                   ripple_q=q_rotor, ripple_velocity=rip_vel,
                                                   friction_acceleration=fric_acc, stribeck_boost=rs_strib,
                                                   ripple_trace=trace)
                # RobStride rs-00 MIT protocol clamps wire kd to 5.0 Nm*s/rad; apply any configured
                # rs-00 kd > 5.0 as 250 Hz low-pass smoothed host-side viscous damping (cutting drive
                # velocity-quantization chatter while supporting higher wrist kp against stick-slip).
                if self._motor_velocity is not None:
                    if self._rs_vel_lpf is None:
                        self._rs_vel_lpf = self._motor_velocity.copy()
                    else:
                        alpha_rs = 1. - np.exp(-send_period / DM_DAMPING_VEL_LPF_TAU)
                        self._rs_vel_lpf = self._rs_vel_lpf + alpha_rs * (self._motor_velocity - self._rs_vel_lpf)
                    rs_kd_extra = np.array([
                        max(0., j.kd - 5.0) if j.model == "rs-00" else 0.
                        for j in self.hardware_config.joints
                    ])
                    if np.any(rs_kd_extra > 0.):
                        v_ref_rs = velocity if smooth_ff else np.zeros(6)
                        damping = np.clip(rs_kd_extra * (v_ref_rs - self._rs_vel_lpf), -2.5, 2.5)
                        limits = self._policy.model.effortLimit[:6]
                        before = tau + damping
                        tau = np.clip(before, -limits, limits)
                        if trace is not None:
                            trace.apply_limits(before, tau, limits)
                self._bus.send(self._policy.reference, tau, self._stamp, velocity=vel_ff, ripple_trace=trace)
            elif self._guide_origin is None:
                tau = self._gravity
                if tracking:
                    if smooth_ff:
                        # 200 Hz smooth RNEA (gravity + Coriolis + link inertia) on reference derivatives
                        # eliminates 100 Hz gravity staircases and unloads inertial lag from the MIT spring.
                        tau = self._policy.dynamic_torque(
                            self._policy.reference, self._policy.reference, velocity, acceleration)
                        # Apply reversal accel lead on cyclic sweeps and interior cruise of C2 splines
                        # (e.g. Cartesian linear moves where J2/J3/J4 cross v=0 mid-path), while omitting
                        # it during terminal deceleration into a stop so friction FF is not cut early.
                        fric_acc = _midpath_friction_accel(motion, acceleration)
                        stribeck = DM_STRIBECK_BOOST if self.hardware_config.arm == "dm" else None
                        v_fric = velocity
                        if (self.hardware_config.arm == "dm"
                                and isinstance(motion, PlannedMotion) and not motion.traversing):
                            err = (self._policy.reference - velocity * DM_FEEDBACK_DELAY) - self._previous_q
                            alpha_e = 1. - np.exp(-send_period / DM_STICTION_ERR_LPF_TAU)
                            self._dm_err_lpf = self._dm_err_lpf + alpha_e * (err - self._dm_err_lpf)
                            e_db = np.sign(self._dm_err_lpf) * np.maximum(
                                np.abs(self._dm_err_lpf) - DM_STICTION_ERR_DEADBAND, 0.)
                            slow = np.exp(-(velocity / DM_I_LOW_SPEED) ** 2)
                            v_fric = velocity + slow * DM_STICTION_ERR_GAIN * e_db
                        else:
                            self._dm_err_lpf.fill(0.)
                        friction = self._policy.urdf_friction_torque(
                            v_fric, acceleration=fric_acc, stribeck_boost=stribeck)
                        self._dm_fric_hold = friction.copy() if self.hardware_config.arm == "dm" else np.zeros(6)
                        tau = tau + friction
                    else:
                        self._dm_err_lpf.fill(0.)
                        if self.hardware_config.arm == "dm" and np.any(self._dm_fric_hold):
                            # Smoothly fade out residual stiction FF over ~40 ms instead of dropping in 1 tick.
                            self._dm_fric_hold *= np.exp(-send_period / .04)
                            self._dm_fric_hold[np.abs(self._dm_fric_hold) < 1e-3] = 0.
                            friction = self._dm_fric_hold
                            tau = tau + friction
                    limits = self._policy.model.effortLimit[:6]
                    if self._policy.urdf_ripple is not None:
                        age = (np.clip(now - self._axis_stamps, 0., .02)
                               + np.asarray(self.hardware_config.ripple_lead_s, dtype=float)) if smooth_ff else 0.
                        q_rotor = self._previous_q + velocity * age
                        tau = tau + self._policy.urdf_ripple_torque(
                            q_rotor, velocity=(velocity if smooth_ff else None), ripple_trace=trace)
                    # Damiao MIT firmware clamps wire kd to 5.0 Nm*s/rad; apply any configured kd > 5.0
                    # as 200 Hz low-pass smoothed host-side viscous damping plus gentle static-friction integral.
                    if self.hardware_config.arm == "dm":
                        tau = tau + self._dm_integral
                        if self._motor_velocity is not None:
                            if self._dm_vel_lpf is None:
                                self._dm_vel_lpf = self._motor_velocity.copy()
                            else:
                                alpha = 1. - np.exp(-send_period / DM_DAMPING_VEL_LPF_TAU)
                                self._dm_vel_lpf = self._dm_vel_lpf + alpha * (self._motor_velocity - self._dm_vel_lpf)
                            kd_extra = np.maximum(0., np.array([j.kd for j in self.hardware_config.joints]) - 5.0)
                            if np.any(kd_extra > 0.):
                                v_ref = velocity if smooth_ff else np.zeros(6)
                                damping = np.clip(kd_extra * (v_ref - self._dm_vel_lpf), -4.0, 4.0)
                                tau = tau + damping
                    before = tau
                    tau = np.clip(before, -limits, limits)
                    if trace is not None:
                        trace.apply_limits(before, tau, limits)
                self._bus.send(self._policy.reference, tau, self._stamp,
                               velocity=vel_ff if tracking and smooth_ff else None, ripple_trace=trace)
            else:
                self._bus.send(self._policy.reference, self._gravity, self._stamp,
                               guide_blend=self._guide_blend)
            # Timestamp a completed write, never the computation of a target
            # or a partial motor batch. RS feedback uses the oldest axis stamp.
            if (self._home is not None and self.hardware_config.arm == "rs"
                    and self._home.holding_zero and self._home.zero_sent_at is None
                    and np.array_equal(self._policy.reference, self._geometry.home)):
                self._home.zero_sent_at = monotonic()
                self._changed.notify_all()
            if (tracking and self._move_trace is not None and self._goal is not None
                    and isinstance(motion, PlannedMotion)):
                self._move_trace.record_send(monotonic(), self._policy.reference, self._previous_q,
                                             vel_ff, tau, friction, damping)
        if self._move_trace is not None and not self._closing:
            # Include the planning interval, when there is no active motion yet.
            sent = monotonic()
            self._move_trace.max_send_pose_age = max(self._move_trace.max_send_pose_age, sent - self._stamp)
            self._move_trace.path_send(sent, self._motion, read_due)
        return now

    def _observe_trace(self):
        if self._move_trace is not None and not self._closing and self._ready and self._xyz is not None:
            self._move_trace.observe(self._previous_q, self._policy.reference, self._xyz,
                                     self._rotation, self._velocity, self._motor_velocity)

    def _feedback_dt(self):
        if self._guide_origin is not None:
            return GUIDE_DT
        motion = self._home if self._home is not None else (self._motion if self._goal is not None else None)
        # The request lock also covers IK, collision checks and spline setup.
        if motion is not None or self._request.locked():
            return PATH_FEEDBACK_DT
        return CONTROL_DT

    def _loop(self):
        try:
            # Only report ready on streamed feedback newer than the register handoff.
            send_period = 1 / self._bus.rate
            handoff = last_read = next_read = next_send = last_send = monotonic()
            while not self._stop.is_set():
                with self._changed:
                    if self._stop.is_set():
                        break
                    tick = monotonic()
                    # Shorten a pending idle interval when planning starts.
                    # Never postpone a scheduled read or change a sample timestamp.
                    next_read = min(next_read, last_read + self._feedback_dt())
                    epoch = self._hold_epoch
                    read_due = tick >= next_read
                    send_first = (read_due and self._ready and not self._closing
                                  and (tick - self._stamp) < CONTROL_DT)
                    try:
                        if send_first:
                            last_send = self._send_tick(last_send, send_period, read_due, epoch)
                            self._feedback_tick(None)
                            self._observe_trace()
                        else:
                            if read_due:
                                self._feedback_tick(None if self._ready else handoff)
                            last_send = self._send_tick(last_send, send_period, read_due, epoch)
                            if read_due:
                                self._observe_trace()
                    except (ControlFault, DriveFeedbackFault):
                        raise
                    except Exception as exc:
                        if not self._ready:
                            raise  # Six-axis streaming takeover is not confirmed yet.
                        self._move_trace = self._xyz = None
                        self._pause_motion(exc, refresh=True)
                        last_send = next_send = monotonic()
                        next_read = tick
                        read_due = True
                    if read_due and self._ready:
                        last_read = tick
                        step_dt = self._feedback_dt()
                        next_read += step_dt
                        if next_read <= tick:
                            next_read = tick + step_dt
                next_send += send_period
                now = monotonic()
                if next_send < now - 2. * send_period:
                    next_send = now
                elif next_send > now:
                    remaining = next_send - now
                    if remaining > SEND_SPIN_WINDOW + 1e-4:
                        self._stop.wait(remaining - SEND_SPIN_WINDOW)
                    while not self._stop.is_set() and monotonic() < next_send:
                        pass
        except Exception as exc:
            with self._changed:
                self._fault, self._running = str(exc) or type(exc).__name__, False
                self._changed.notify_all()
            self._stop.set()
        finally:
            # Single owner closes the transport, including on feedback or send failure.
            try:
                self._bus.close()
            except Exception as exc:
                with self._changed:
                    self._fault = f"{self._fault or 'shutdown'}; {exc}"
                    self._changed.notify_all()

    def _finish(self):
        self._stop.set()
        with self._changed:
            self._running = False
            self._changed.notify_all()
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join()
        else:
            self._bus.close()
        self._thread = None
        if self._gc_guarded:
            self._gc_guarded = False
            _exit_servo_gc_guard()

    def end(self, *, home=True):
        """On normal shutdown return J1–J6 to zero, then disable. home=False stops directly."""
        with self._changed:
            session = self._session
            if not home and self._thread is not None:
                self._stop.set()
                self._goal = None
                self._changed.notify_all()
        self._end(home=home, session=session)

    def _end(self, *, home, session):
        with self._lifecycle:
            if self._thread is None or session != self._session:
                return
            with self._changed:
                self._closing = True
                self._goal = self._motion = self._home = self._home_error = None
                self._changed.notify_all()
            try:
                if home:
                    self._return_home()
            except BaseException as exc:
                with self._changed:
                    if self._running and not self._stop.is_set():
                        self._home = None
                        try:
                            # Stop pursuing the blocked waypoint. Keep gravity compensation and
                            # a verified stationary reference at the latest measured posture.
                            self._pause_motion(exc)
                        except Exception as hold_error:
                            self._fault = f"Cannot verify an active hold after homing failure: {hold_error}"
                            self._stop.set()
                        else:
                            self._home_error = HomeHoldingError(f"回零未确认，正在有力保持。{exc}")
                            raise self._home_error from exc
                self._finish_and_report()
                raise
            self._finish_and_report()
            with self._changed:
                self._homed_and_disabled = home

    def _hold_measured(self):
        self._check_running()
        self._bus.require_fresh(self._stamp, "Before holding measured joints")
        q = self._previous_q
        hold = q.copy() if self._geometry.hand_guiding else np.clip(q, self._geometry.command_low, self._geometry.command_high)
        # The previous waypoint may still be ahead of the arm when motion fails.
        self._check_stationary_step(self._policy.reference, hold)
        if self._policy.tracking is not None:
            self._policy.tracking.integral.fill(0.)
        self._dm_integral.fill(0.)
        self._dm_err_lpf.fill(0.)
        self._dm_fric_hold.fill(0.)
        self._policy.reference = hold

    def _check_stationary_step(self, previous, target):
        check = self._geometry.check_guided_step if self._geometry.hand_guiding else self._geometry.check_step
        check(self._previous_q, previous, target, self._velocity)

    def _check_guided_home_start(self, q):
        if np.any(q < self._geometry.home_feedback_low) or np.any(q > self._geometry.model_high):
            raise MotionRejected("当前姿态超出回零规划范围 / Pose outside homing limits")

    def _finish_and_report(self):
        self._finish()
        if self._fault:
            raise ControlFault(f"PolicyIK control fault: {self._fault}")

    def _rs_home_confirmed(self, path):
        """Require all six post-write readings, including for a guided return."""
        tolerance = min(self._geometry.home_tolerance, RS_HOME_TOLERANCE)
        return (path.zero_sent_at is not None
                and self._stamp > path.zero_sent_at
                and np.max(self._axis_stamps) <= path.zero_sent_at + RS_ZERO_WAIT
                and np.array_equal(self._policy.reference, self._geometry.home)
                and np.max(np.abs(self._previous_q - self._geometry.home)) <= tolerance
                and (self._geometry.hand_guiding or np.max(np.abs(self._velocity)) <= HOME_REST_SPEED))

    def _return_home(self):
        rs = self.hardware_config.arm == "rs"
        with self._changed:
            if self._stop.is_set():
                raise RuntimeError("Joint homing interrupted")
            self._require_feedback()
            if self._xyz is None:
                raise MotionRejected(self._hold_reason or "末端位姿不可用")
            if self._guide_origin is not None:
                self._hold_measured()
                self._guide_origin = None
            guided = self._geometry.hand_guiding
            epoch = self._hold_epoch
            start = self._previous_q.copy()
            if guided and rs:
                self._check_guided_home_start(start)
                start = np.clip(start, self._geometry.command_low, self._geometry.command_high)
                self._geometry.check_hold(self._previous_q, start, parking=True)
                self._policy.reference = start
        if guided:
            # RS hand guiding uses the direct quintic. stream_path checks the
            # measured edge, next command and coast before each reference change.
            route = [start, self._geometry.home]
            spline_knots = None
        else:
            route, _ = self._geometry.plan(start, None, 0.)
            spline_knots = self._geometry.smooth_path(route)
        with self._changed:
            self._check_running()
            if self._stop.is_set():
                raise RuntimeError("Joint homing interrupted")
            if self._hold_epoch != epoch:
                raise MotionRejected(self._hold_reason or "回零规划期间进入保持")
            self._hold_reason = self._hold_notice = None
            speed = min(self._home_speed, RS_HOME_SPEED) if rs else self._home_speed
            path = self._install_path(route, speed, None, spline_knots=spline_knots)
            self._home = path
            self._changed.notify_all()

            def interrupted():
                return self._home_error is not None or self._stop.is_set() or not self._running

            def reached_reference():
                return path.zero_sent_at is not None if rs else path.holding_zero

            self._changed.wait_for(lambda: reached_reference() or interrupted(), timeout=path.timeout)
            if rs and path.zero_sent_at is not None:
                remaining = max(0., path.zero_sent_at + RS_ZERO_WAIT - monotonic())
                self._changed.wait_for(lambda: self._rs_home_confirmed(path) or interrupted(), timeout=remaining)
            elif not rs and path.holding_zero:
                settle_timeout = GUIDE_HOME_SETTLE if guided else HOME_SETTLE_TIMEOUT
                self._changed.wait_for(lambda: path.done or interrupted(), timeout=settle_timeout)
            if self._home_error is not None:
                raise self._home_error
            if interrupted():
                raise RuntimeError("Joint homing interrupted")
            if rs or not guided:
                confirmed = self._rs_home_confirmed(path) if rs else path.done
                if not confirmed:
                    stage = "holding zero" if path.holding_zero else f"waypoint {path.index+1}/{len(path.waypoints)}"
                    measured_deg = np.rad2deg(self._previous_q).round(2).tolist()
                    ref_deg = np.rad2deg(self._policy.reference).round(2).tolist()
                    raise RuntimeError(f"Joint homing timed out ({stage}). "
                                       f"Reference J1–J6 (deg): {ref_deg}. Measured: {measured_deg}")
                self._require_feedback()
                # Use the same confirmation rule after the freshness check.
                # The ordinary pose controller retains its rest-speed condition.
                if rs:
                    still_home = self._rs_home_confirmed(path)
                else:
                    still_home = (np.array_equal(self._policy.reference, self._geometry.home)
                                  and np.max(np.abs(self._previous_q - self._geometry.home)) <= self._geometry.home_tolerance
                                  and np.max(np.abs(self._velocity)) <= HOME_REST_SPEED)
                if not still_home:
                    raise RuntimeError("Home no longer confirmed by the latest encoder sample")
            else:
                if not path.holding_zero:
                    measured_deg = np.rad2deg(self._previous_q).round(2).tolist()
                    ref_deg = np.rad2deg(self._policy.reference).round(2).tolist()
                    raise RuntimeError(f"Joint homing timed out. "
                                       f"Reference J1–J6 (deg): {ref_deg}. Measured: {measured_deg}")
                self._require_feedback()
            self._stop.set()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        with self._changed:
            if self._running and isinstance(self._home_error, HomeHoldingError):
                if exc is self._home_error:
                    return
                raise self._home_error  # Retry only on the operator's explicit end() call.
        if isinstance(exc, Exception) and not isinstance(exc, ControlFault):
            with self._changed:
                if self._running and not self._stop.is_set():
                    try:
                        self._pause_motion(exc, refresh=True)
                    except ControlFault as fault:
                        self._fault = str(fault)
                        self._stop.set()
                    else:
                        self._closing = True
                        raise PositionHoldingError(f"程序异常，六轴正在保持。{exc}") from exc
        try:
            self.end()
        except ControlFault as shutdown:
            if not isinstance(exc, ControlFault) or str(shutdown) != str(exc):
                raise
