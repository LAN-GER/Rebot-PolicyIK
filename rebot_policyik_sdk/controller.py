"""Blocking position and pose control for the B601-RS."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic

import numpy as np

from .hardware_config import DEFAULT_CONFIG, load_config
from .policy import JOINTS, JointPolicy
import pinocchio as pin
from .motion import (HardwareGeometry, HOME_REST_SPEED, HOME_SETTLE_TIMEOUT, HOME_TOLERANCE,
                     MotionRejected, PlannedMotion, WAYPOINT_TOLERANCE)
from .motion_planner import rotation_error
from .rs_bus import RSBus
from .servo_io import CONTROL_DT, FIRST_TRIAL_SPEED, DEFAULT_J2_ZERO_DEG, DEFAULT_J3_ZERO_DEG


class ControlFault(RuntimeError):
    """Feedback, drive or transport failure that prevents continued servo control."""


class HomeHoldingError(RuntimeError):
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
        self.last_path_send = None
        self.max_path_send_gap = 0.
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
                      max_path_send_gap_ms=1000 * self.max_path_send_gap)
        if target_rotation is not None:
            result["rotation_error_deg"] = float(np.rad2deg(np.linalg.norm(rotation_error(target_rotation, self.rotation))))
        motion = self.motion
        result["policy_evaluations"] = motion.policy_evaluations if motion else 0
        if motion is not None:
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
    """One controller owns the six RS arm motors from start() through end().

    XYZ and tolerance are in base-frame metres. Normal exit homes the six joints
    to their encoder zeros before disabling the drives.
    Supply a supported arm at startup/shutdown and exclusive access to its CAN bus.
    """

    controller_name = "RRT-Connect + PolicyIK"

    def __init__(self, *, actor_path=None, config_path=DEFAULT_CONFIG, max_joint_speed=FIRST_TRIAL_SPEED,
                 max_fine_speed=FIRST_TRIAL_SPEED, max_home_speed=FIRST_TRIAL_SPEED,
                 j2_zero_tolerance_deg=DEFAULT_J2_ZERO_DEG,
                 j3_zero_tolerance_deg=DEFAULT_J3_ZERO_DEG):
        for name, value in (("max_joint_speed", max_joint_speed), ("max_fine_speed", max_fine_speed),
                            ("max_home_speed", max_home_speed)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive (rad/s)")
        self._speed = max_joint_speed
        self._fine_speed = min(max_joint_speed, max_fine_speed)
        self._home_speed = min(max_joint_speed, max_home_speed)
        weights = Path(__file__).with_name("b601_rs.pt") if actor_path is None else actor_path
        config = load_config(config_path)
        self._policy = JointPolicy(weights, config=config, j2_zero_tolerance_deg=j2_zero_tolerance_deg,
                                   j3_zero_tolerance_deg=j3_zero_tolerance_deg)
        self._geometry = HardwareGeometry(self._policy)
        self._bus = RSBus(config)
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
        self._move_trace = None
        self._session = 0
        self._homed_and_disabled = False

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
                self._session += 1
                self._homed_and_disabled = False
                self._fault = self._goal = self._xyz = self._home = None
                self._ready = self._closing = False
                self._motion = self._motion_error = self._home_error = None
            try:
                self._bus.connect()
                self._take_over()
                self._running = True
                self._thread = Thread(target=self._loop, name="PolicyIK-RS", daemon=False)
                self._thread.start()
                with self._changed:
                    if not self._changed.wait_for(lambda: self._ready or self._fault, timeout=2):
                        raise RuntimeError("RS control loop did not acquire feedback")
                    self._check_running()
            except BaseException:
                self._finish()
                raise
        return self

    def _take_over(self):
        with ThreadPoolExecutor(max_workers=len(JOINTS)) as readers:
            _, q = self._bus.measured_start(readers, "Before MIT mode")
            self._policy.reset(q)  # Validate and seed a reference before any mode or enable write.
            self._geometry.check_hold(q, self._policy.reference)
            self._bus.mode_mit()
            stamp, q = self._bus.measured_start(readers, "After MIT mode")
            self._check_takeover_pose(q)
            self._policy.reset(q)
            self._geometry.check_hold(q, self._policy.reference)
            # Keep the same hold targets throughout activation. After each blocking
            # acknowledgement, check the actual arm before sending to the enabled prefix.
            for index, name in enumerate(JOINTS):
                self._bus.enable_joint(index, stamp)
                stamp, q = self._bus.measured_start(readers, f"After enabling {name}")
                self._check_takeover_pose(q)
                self._geometry.check_hold(q, self._policy.reference)
                self._gravity = self._policy.gravity(q)
                self._bus.send(self._policy.reference, self._gravity, stamp)
        self._previous_q, self._stamp = q, stamp

    def _check_takeover_pose(self, q):
        self._policy.check_feedback_limits(q)
        error = np.abs(self._policy.reference - q)
        if error.max() > 0.04:
            axis = int(error.argmax())
            raise RuntimeError(f"{JOINTS[axis]} tracking error {error[axis]:.4f} rad exceeds 0.04 rad")

    def _check_running(self):
        if self._fault:
            raise ControlFault(f"PolicyIK control fault: {self._fault}")
        if not self._running:
            raise RuntimeError("PolicyIK is stopped")

    def _check_can_move(self):
        self._check_running()
        if self._closing or self._stop.is_set():
            raise RuntimeError("PolicyIK is shutting down")

    def _require_feedback(self):
        self._check_running()
        if self._xyz is None or monotonic() - self._stamp > 2 * CONTROL_DT:
            raise RuntimeError("No fresh TCP position")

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
        """Measured gripper_end (x, y, z, roll, pitch, yaw), in metres/radians."""
        with self._changed:
            self._require_feedback()
            return (*self._xyz.tolist(), *pin.rpy.matrixToRpy(self._rotation).tolist())

    def get_position(self):
        """Return the measured gripper centre (x, y, z) in base-frame metres."""
        with self._changed:
            self._require_feedback()
            return tuple(self._xyz.tolist())

    def move_to_ik(self, x, y, z, *, tolerance=0.001, timeout=15.0, diagnostics=None):
        """Move to XYZ with free orientation."""
        return self._move(x, y, z, None, tolerance, timeout, diagnostics)

    def move_to_pose(self, x, y, z, roll=0., pitch=0., yaw=0., *, tolerance=.001,
                     timeout=15., diagnostics=None):
        """Reach gripper_end XYZ and base-frame RPY. Angular tolerance is one degree."""
        return self._move(x, y, z, (roll, pitch, yaw), tolerance, timeout, diagnostics)

    def _move(self, x, y, z, rpy, tolerance, timeout, diagnostics):
        if not self._request.acquire(blocking=False):
            raise RuntimeError("A move is already active")
        try:
            with self._changed:
                self._check_can_move()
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
                measured = self._previous_q.copy()
                reference = self._policy.reference.copy()
                if diagnostics is not None:
                    trace = self._move_trace = _MoveTrace(measured, reference, self._xyz, self._rotation,
                                                          self._velocity, self._motor_velocity)
                deadline = monotonic() + timeout
            # Numerical IK and OMPL run on this thread, outside the bus lock.
            path, _ = self._geometry.plan(measured, goal, tolerance, None, rotation)
            join_reference = None
            if (not np.array_equal(reference, path[0])
                    and self._geometry.can_join_first_edge(reference, path)):
                join_reference = reference
            with self._changed:
                self._check_can_move()
                if self._session != session:
                    raise RuntimeError("PolicyIK session ended during planning")
                if monotonic() >= deadline:
                    return False
                self._motion = self._install_path(path, self._speed, goal, join_reference=join_reference,
                                                  rotation=rotation)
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
                        raise self._motion_error
                    return self._reached
                finally:
                    if self._session == session:
                        self._goal = self._motion = None
                        if not self._reached and self._running and not self._closing and not self._stop.is_set():
                            # Stop pursuing the last moving reference under the same lock as servo output.
                            try:
                                self._hold_measured()
                            except Exception as exc:
                                self._fault = f"Cannot verify hold after interrupted move: {exc}"
                                self._running = False
                                self._stop.set()
                                self._changed.notify_all()
                                raise ControlFault(self._fault) from exc
        finally:
            if trace is not None:
                with self._changed:
                    if self._move_trace is trace:
                        self._move_trace = None
                    diagnostics.update(trace.report(goal, rotation))

    def _install_path(self, path, speed, goal, *, join_reference=None, rotation=None):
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
        return PlannedMotion(self._geometry, self._policy, path, speed, goal, rotation, fine_speed=self._fine_speed)

    def _feedback_tick(self, after):
        sample = self._bus.feedback(after=after)
        if sample is None:
            return
        stamp, q, self._motor_velocity = sample
        elapsed = stamp - self._stamp
        if elapsed <= 0 or monotonic() - stamp > 2 * CONTROL_DT:
            raise RuntimeError("Invalid RS feedback timestamp")
        self._policy.check_feedback_limits(q)
        position, rotation, _ = self._policy.fk(q)
        velocity = (q - self._previous_q) / elapsed
        self._velocity = velocity
        self._previous_q, self._stamp, self._xyz = q, stamp, position
        self._rotation = rotation
        self._geometry.check_hold(q, self._policy.reference)
        self._gravity = self._policy.gravity(q)
        self._advance_motion(elapsed, stamp, sending=False)
        self._ready = True
        self._changed.notify_all()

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
        # Walk the checked joint-space edge at the MIT send rate. Arrival,
        # transfer to the next waypoint and policy inference require new feedback.
        if motion.traversing and not sending and motion.goal is not None:
            motion.segment.pace_from_feedback(self._previous_q)
        if motion.traversing != sending or motion.done:
            return
        try:
            self._advance_checked(motion, interval, stamp, sending)
        except MotionRejected as exc:
            if motion is self._home:
                self._home_error, self._home = exc, None
            else:
                self._motion_error, self._goal = exc, None
            self._changed.notify_all()
        else:
            if motion.done and motion is not self._home:
                self._goal, self._reached = None, True

    def _advance_checked(self, motion, interval, stamp, sending):
        q, velocity = self._previous_q, self._velocity
        previous = self._policy.reference.copy()
        try:
            if sending:
                motion.stream_path(interval, q, velocity)
            else:
                motion.advance(interval, stamp, q, velocity, self._xyz, self._rotation,
                               0. if motion is self._home else self._tolerance,
                               motor_velocity=self._motor_velocity)
        except Exception as exc:
            # A failed actor or candidate must never leak a partially updated target to MIT.
            self._policy.reference = previous
            try:
                self._geometry.check_step(q, previous, previous, velocity)
            except MotionRejected:
                try:
                    self._hold_measured()
                except Exception as hold_error:
                    raise ControlFault(f"No verified hold after motion failure: {hold_error}") from exc
            if isinstance(exc, MotionRejected):
                raise
            raise MotionRejected(f"Motion computation failed: {exc}") from exc

    def _loop(self):
        try:
            # Only report ready on streamed feedback newer than the register handoff.
            send_period = 1 / self._bus.rate
            handoff = next_read = last_send = monotonic()
            while not self._stop.is_set():
                tick = monotonic()
                with self._changed:
                    if self._stop.is_set():
                        break
                    read_due = tick >= next_read
                    if read_due:
                        self._feedback_tick(None if self._ready else handoff)
                        if self._ready:
                            next_read += CONTROL_DT
                            if next_read <= tick:
                                next_read = tick + CONTROL_DT
                    now = monotonic()
                    # A delayed send never catches up by jumping several reference steps.
                    self._advance_motion(min(now - last_send, send_period), now, sending=True)
                    last_send = now
                    self._bus.send(self._policy.reference, self._gravity, self._stamp)
                    if self._move_trace is not None and not self._closing:
                        self._move_trace.path_send(monotonic(), self._motion, read_due)
                    if read_due and self._move_trace is not None and not self._closing and self._ready:
                        self._move_trace.observe(self._previous_q, self._policy.reference, self._xyz,
                                                 self._rotation, self._velocity, self._motor_velocity)
                self._stop.wait(max(0, send_period - (monotonic() - tick)))
        except Exception as exc:
            with self._changed:
                self._fault, self._running = str(exc), False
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
                            self._hold_measured()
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
        self._require_feedback()
        q = self._previous_q
        hold = np.clip(q, self._geometry.command_low, self._geometry.command_high)
        previous = self._policy.reference
        try:
            self._geometry.check_step(q, previous, hold, self._velocity)
        except MotionRejected:
            self._geometry.check_step(q, previous, previous, self._velocity)
        else:
            self._policy.reference = hold

    def _finish_and_report(self):
        self._finish()
        if self._fault:
            raise ControlFault(f"PolicyIK control fault: {self._fault}")

    def _return_home(self):
        with self._changed:
            if self._stop.is_set():
                raise RuntimeError("Joint homing interrupted")
            self._require_feedback()
            measured = self._previous_q.copy()
        route, _ = self._geometry.plan(measured, None, 0.)
        with self._changed:
            self._check_running()
            if self._stop.is_set():
                raise RuntimeError("Joint homing interrupted")
            path = self._install_path(route, self._home_speed, None)
            self._home = path
            self._changed.notify_all()

            def interrupted():
                return self._home_error is not None or self._stop.is_set() or not self._running

            self._changed.wait_for(lambda: path.holding_zero or interrupted(), timeout=path.timeout)
            if path.holding_zero:
                self._changed.wait_for(lambda: path.done or interrupted(), timeout=HOME_SETTLE_TIMEOUT)
            if self._home_error is not None:
                raise self._home_error
            if interrupted():
                raise RuntimeError("Joint homing interrupted")
            if not path.done:
                stage = "holding zero" if path.holding_zero else f"waypoint {path.index+1}/{len(path.waypoints)}"
                measured_deg = np.rad2deg(self._previous_q).round(2).tolist()
                ref_deg = np.rad2deg(self._policy.reference).round(2).tolist()
                raise RuntimeError(f"Joint homing timed out ({stage}). "
                                   f"Reference J1–J6 (deg): {ref_deg}. Measured: {measured_deg}")
            self._require_feedback()
            if (np.any(self._policy.reference != 0.) or np.max(np.abs(self._previous_q)) > HOME_TOLERANCE
                    or np.max(np.abs(self._velocity)) > HOME_REST_SPEED):
                raise RuntimeError("Home no longer confirmed by the latest encoder sample")
            self._stop.set()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, tb):
        with self._changed:
            if self._running and isinstance(self._home_error, HomeHoldingError):
                if exc is self._home_error:
                    return
                raise self._home_error  # Retry only on the operator's explicit end() call.
        try:
            self.end()
        except ControlFault as shutdown:
            if not isinstance(exc, ControlFault) or str(shutdown) != str(exc):
                raise
