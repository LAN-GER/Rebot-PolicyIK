"""Plan from encoder measurements; validate each path or policy reference before MIT output."""

from collections import Counter
from threading import Lock

import mujoco
import numpy as np
# Load the spline backend before motor takeover. Importing SciPy on the first
# trajectory can starve the Python servo thread during planning.
from scipy.interpolate import CubicSpline

from .motion_planner import EDGE_RESOLUTION, JointPlanner, ROTATION_WEIGHT, rotation_error
from .pose_io import FINE_RESPONSE_TIME, POSE_STEP
from .servo_io import CONTROL_DT, FIRST_TRIAL_SPEED, reference_step_limit
from .workspace import workspace_excludes


FINE_BLEND_TIME = .15  # ramp in corrections on entry
FINE_STEP_TIME = .10   # each incremental correction settles within 100 ms
FINE_MAX_ACCEL = np.deg2rad(30.)
FINE_HOLD_RATIO = .70  # stop correcting inside this fraction of tolerance
FINE_HOLD_GRACE = .20  # cap the extra time spent seeking the inner band
FINE_REGION = .006  # metres, also applied to the weighted rotation error
POSE_BLEND_TIME = .25
POSE_BLEND_ENTRY_RATIO = 1.5  # ignore small temporary tracking lag while the path is moving
POSE_BLEND_TAIL_ENTRY_RATIO = 1.15  # near rest in the last 250 ms, persistent sag will not clear on its own
POSE_BLEND_TAIL_WINDOW = .25
POSE_BLEND_FINAL_WINDOW = .10  # final 100 ms at <= 1 deg/s: dynamic lag is gone, blend any >1x static sag
POSE_BLEND_RESPONSE_FACTOR = 2.  # the drives are still closing part of the error
POSE_BLEND_WINDOW = .40  # seconds of nominal travel at the end of the last edge
ORIENTATION_TOLERANCE = np.deg2rad(1.)
ARRIVAL_SPEED = .025  # rad/s per joint for measured arrival
WAYPOINT_TOLERANCE = .002  # rad per joint
HANDOFF_JOINT_TOLERANCE = np.deg2rad(2.)
HANDOFF_SPEED = np.deg2rad(4.)  # measured encoder speed at the last Cartesian waypoint
GOAL_DWELL = .20  # seconds under a fixed MIT reference
GOAL_JOINT_SPAN = np.deg2rad(.10)
HOME_TOLERANCE = np.deg2rad(2.)  # per-axis measured error at the final zero reference
HOME_REST_SPEED = .05  # rad/s per joint
HOME_SETTLE_TIMEOUT = 3.  # seconds holding the final zero reference
REFERENCE_LEAD = .04  # rad; pace new references, never trip or disable on encoder lag
QUINTIC_AMAX = 5.773502691896258  # peak |s''(u)| of 10u^3 - 15u^4 + 6u^5
MAX_JOINT_ACCEL = 1.4  # rad/s^2 (~80 deg/s^2); keeps starts and stops smooth at high speeds
SCURVE_MIN_TRAVEL = .15  # rad (~8.6 deg); use C2 S-curve on longer moves to avoid slow stick-slip tails


def _segment_profile(start, target, speed, homing):
    """Return ``(duration, scurve_ramp_or_None)`` honoring ``speed`` and ``MAX_JOINT_ACCEL``."""
    delta = float(np.max(np.abs(target - start)))
    if not homing and delta > SCURVE_MIN_TRAVEL:
        t_ramp = 1.875 * speed / MAX_JOINT_ACCEL
        if delta > speed * t_ramp:
            duration = max(CONTROL_DT, delta / speed + t_ramp)
            return duration, float(np.clip(t_ramp / duration, 1e-3, .5))
    factor = 2. if homing else 1.875
    t_vel = factor * delta / speed
    t_acc = float(np.sqrt(QUINTIC_AMAX * delta / MAX_JOINT_ACCEL)) if delta > 0. else 0.
    return max(CONTROL_DT, t_vel, t_acc), None


def segment_duration(start, target, speed, homing):
    # Seeed safe_home ramps for twice the longest joint travel / max_vel.
    return _segment_profile(start, target, speed, homing)[0]


def _axis_fractions(q, previous, step):
    """Per-axis progress allowed by the lead bound in the direction of travel."""
    remaining = np.maximum(0., REFERENCE_LEAD - np.sign(step) * (previous - q))
    distance = np.abs(step)
    return np.divide(remaining, distance, out=np.ones_like(remaining), where=distance > remaining)


def reference_fraction(q, previous, step):
    return float(np.min(_axis_fractions(q, previous, step)))


class MotionRejected(ValueError):
    """No safe progress towards this goal. The previous verified hold remains active."""


class RefinementStalled(MotionRejected):
    """Request one new approach closer to the same verified IK endpoint."""

    def __init__(self, message, *, recoverable=True):
        super().__init__(message)
        self.recoverable = recoverable


class HardwareGeometry:
    def __init__(self, policy):
        self.arm = policy.config.arm
        self.home = np.deg2rad(policy.config.home_deg)
        self.home_tolerance = np.deg2rad(policy.config.home_tolerance_deg)
        self.model = mujoco.MjModel.from_xml_path(str(policy.config.collision_model))
        self.data = mujoco.MjData(self.model)
        self.tcp = self.data.site("tcp")
        joints = [self.model.joint(f"joint{i}") for i in range(1, 7)]
        self.q_idx = np.array([j.qposadr[0] for j in joints])
        self.v_idx = np.array([j.dofadr[0] for j in joints])
        self.model_low = np.maximum(policy.model.lowerPositionLimit[:6], [j.range[0] for j in joints])
        self.model_high = np.minimum(policy.model.upperPositionLimit[:6], [j.range[1] for j in joints])
        self.ik_low = np.maximum(policy.low, self.model_low)
        self.ik_high = np.minimum(policy.high, self.model_high)
        self.home_feedback_low = self.model_low - (policy.low - policy.feedback_low)
        self.command_low, self.command_high = self.ik_low.copy(), self.ik_high.copy()
        self.hand_guiding = False
        if np.any(self.command_low >= self.command_high):
            raise ValueError("Incompatible SDK and collision model limits")
        self.planner = JointPlanner(self)
        # Planning runs on the requesting thread. The feedback loop owns a
        # separate collision query, so long solves cannot mutate its probes.
        self.guard = JointPlanner(self)
        self.plan_lock = Lock()
        for q in (np.zeros(6), (self.command_low + self.command_high) / 2):
            xyz, rotation, _ = policy.fk(q)
            if (np.max(np.abs(self.guard.tcp_at(q) - xyz)) > 1e-5
                    or np.max(np.abs(self.guard.tcp.xmat.reshape(3, 3) - rotation)) > 1e-5):
                raise ValueError("Collision model and Seeed TCP frames disagree")

    def set_hand_guiding(self, enabled):
        # Both planner instances share these arrays. Change only between requests.
        self.hand_guiding = enabled
        self.command_low[:] = self.model_low if enabled else self.ik_low
        self.command_high[:] = self.model_high if enabled else self.ik_high

    def check_hold(self, q, reference, *, initial_contact_pairs=frozenset(), parking=False):
        if self.hand_guiding and not (parking and self.arm == "rs"):
            return frozenset()
        if initial_contact_pairs:
            measured_pairs = self.guard.departure_contacts(q, reference, initial_contact_pairs)
            if measured_pairs is not None:
                return measured_pairs
        elif self.guard.measured_edge_valid(q, reference):
            return frozenset()
        reason = "Measured pose or holding reference violates the collision model"
        # The guard stops at the rejected sample. A padded contact can still have a positive gap.
        if self.guard.in_bounds(reference) and (contacts := list(self.guard.blocking_contacts())):
            model = self.guard.model
            blocked = [c for c in contacts if frozenset(model.geom_bodyid[c.geom]) not in initial_contact_pairs]
            contact = min(blocked or contacts, key=lambda c: c.dist)
            a, b = (model.body(model.geom_bodyid[i]).name for i in contact.geom)
            kind = "模型间距不足" if contact.dist > 0 else "模型接触或重叠"
            reason += (f" · {a} ↔ {b} {kind} · gap={1000 * contact.dist:.5f} mm"
                       f", margin={1000 * self.guard.contact_margin(contact):.3f} mm · J3={np.rad2deg(q[2]):+.3f}°")
        raise RuntimeError(reason)

    def check_guided_step(self, measured, previous, target, velocity):
        # Hand guiding is operator-supervised (like Seeed GravityCompensation):
        # do not fault/disable on MuJoCo collision margins or velocity projection.
        return

    def check_step(self, measured, previous, target, velocity):
        # Manual following uses check_guided_step. The subsequent automatic
        # RS return still needs both the reference and the coast checks.
        if self.hand_guiding and self.arm != "rs":
            return
        guard = self.guard
        q = np.clip(measured, self.command_low, self.command_high)
        coast = np.clip(q + CONTROL_DT * velocity, self.command_low, self.command_high)
        if self.hand_guiding:
            # These four sweeps share endpoints. Reuse only exact matches
            # within this RS return step, never across feedback packets.
            checked = set()
            edges = ((measured, target), (previous, target), (measured, coast), (coast, target))
            clear = (all(guard.in_bounds(p) for p in (previous, target, coast))
                     and all(guard.collision_free_edge(a, b, checked=checked) for a, b in edges))
        else:
            clear = (guard.measured_edge_valid(measured, target) and guard.edge_valid(previous, target)
                     and guard.measured_edge_valid(measured, coast) and guard.edge_valid(coast, target))
        if not clear:
            raise MotionRejected("Next reference or one-tick velocity projection failed collision/limit checks")

    def can_join_first_edge(self, reference, path):
        # The reference can differ from the measured planning origin under load.
        # Check the entire alternative first edge outside the servo thread.
        with self.plan_lock:
            return self.planner.edge_valid(reference, path[1])

    def _verify_spline_locked(self, planner, knots, *, parameterization="uniform"):
        """Verify joint limits and collision clearance along a cubic spline."""
        pts = np.asarray(knots, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 6 or len(pts) < 2 or not np.isfinite(pts).all():
            return False
        seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total = float(np.sum(seg_lengths))
        if total <= 1e-12:
            return planner.valid(pts[0])
        if parameterization == "chord":
            keep = np.r_[True, seg_lengths > 1e-12]
            pts = pts[keep]
            if len(pts) < 2:
                return planner.valid(pts[0])
            seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            total = float(np.sum(seg_lengths))
            arc = np.r_[0., np.cumsum(seg_lengths)] / total
            arc[-1] = 1.
        else:
            arc = np.linspace(0., 1., len(pts))
        spline = CubicSpline(arc, pts, axis=0, bc_type="not-a-knot")
        # A spline can dip past a joint stop between two valid samples.
        # Check its coordinate extrema analytically, including the knots.
        if np.any(pts < planner.low) or np.any(pts > planner.high):
            return False
        roots = np.concatenate(spline.derivative().roots(extrapolate=False))
        interior = roots[(roots > 0.) & (roots < 1.)]  # excludes flat-interval NaNs
        if interior.size and not planner.in_bounds(spline(interior)):
            return False
        # Check dense interior samples with full edge_valid between consecutive samples
        # so every EDGE_RESOLUTION substep along the curved spline is collision-verified.
        samples = max(60, len(pts) * 2, min(400, int(np.ceil(total / (3. * EDGE_RESOLUTION))) + 1))
        grid = np.linspace(0., 1., samples)
        curve = np.asarray(spline(grid), dtype=float)
        curve[0] = pts[0]
        curve[-1] = pts[-1]
        if not planner.valid(curve[0]):
            return False
        for a, b in zip(curve, curve[1:]):
            if not planner.edge_valid(a, b):
                return False
        return True

    def smooth_path(self, path):
        """Convert a verified multi-segment polyline into a collision-verified C2 spline."""
        pts = [np.asarray(p, dtype=float) for p in path]
        filtered = [pts[0]]
        for p in pts[1:]:
            if float(np.linalg.norm(p - filtered[-1])) > 1e-6:
                filtered.append(p)
        if len(filtered) < 3:
            return None
        with self.plan_lock:
            planner = self.planner
            planner.sync()
            # A short last edge towards a joint stop may need more anchors
            # to keep the preceding corner from bending the endpoint tangent.
            for blend_frac, terminal_steps in ((.30, 1), (.16, 1), (.08, 1), (.16, 6)):
                knots = _build_corner_blend_knots(filtered, blend_frac, terminal_steps)
                if self._verify_spline_locked(planner, knots, parameterization="chord"):
                    return knots
        return None

    def plan_linear(self, measured, goal, tolerance, rotation=None, *,
                    reference=None, step_m=0.005, step_rad=np.deg2rad(2.0),
                    parameterization="uniform"):
        """Plan a collision-verified Cartesian straight-line trajectory in SE(3)."""
        with self.plan_lock:
            planner = self.planner
            start = np.clip(measured, self.command_low, self.command_high)
            self.data.qpos[self.q_idx] = start
            mujoco.mj_kinematics(self.model, self.data)
            planner.sync()
            if not planner.valid(start):
                raise MotionRejected("Starting pose violates the collision model")
            if workspace_excludes(self, goal, tolerance):
                raise MotionRejected("Target outside joint-limited workspace")
            if reference is not None:
                ref = np.asarray(reference, dtype=float)
                if (not np.array_equal(ref, start)
                        and np.all(ref >= self.command_low) and np.all(ref <= self.command_high)
                        and float(np.max(np.abs(ref - start))) <= .04
                        and planner.valid(ref) and planner.edge_valid(start, ref)):
                    knots_ref, rot_ref, _ = planner.linear_pose_trajectory(
                        ref, goal, rotation, step_m=step_m, step_rad=step_rad)
                    if (knots_ref is not None
                            and self._verify_spline_locked(planner, knots_ref, parameterization=parameterization)):
                        return knots_ref, knots_ref[-1].copy(), rot_ref
            knots, target_rot, reason = planner.linear_pose_trajectory(
                start, goal, rotation, step_m=step_m, step_rad=step_rad)
            if knots is None:
                raise MotionRejected(reason or "Cartesian linear path rejected")
            if not self._verify_spline_locked(planner, knots, parameterization=parameterization):
                raise MotionRejected("Linear spline interior violates joint limits or collision model")
            return knots, knots[-1].copy(), target_rot

    def verify_spline(self, knots, *, parameterization="uniform"):
        """Public thread-safe check for whether a joint spline stays clear of limits and collisions."""
        with self.plan_lock:
            planner = self.planner
            planner.sync()
            return self._verify_spline_locked(planner, knots, parameterization=parameterization)

    def verify_shaped_segment(self, segment, *, samples=48):
        """Thread-safe collision/limit check of a shaped JointTrajectorySegment curve."""
        if getattr(segment, "spline", None) is None or getattr(segment, "_shaper", None) is None:
            return True
        from time import sleep
        times = np.linspace(0., segment.duration, max(32, int(samples)))
        curve = np.empty((len(times), 6), dtype=float)
        for i, t in enumerate(times):
            if t <= 0.:
                curve[i] = segment.start
            elif t >= segment.duration:
                curve[i] = segment.target
            else:
                q_sh = np.zeros(6)
                for amp, delay in zip(*segment._shaper):
                    q_sh = q_sh + amp * segment._nominal_q(t - delay)
                curve[i] = q_sh
        with self.plan_lock:
            planner = self.planner
            planner.sync()
            if not planner.valid(curve[0]):
                return False
            for idx, (a, b) in enumerate(zip(curve, curve[1:])):
                if not planner.edge_valid(a, b):
                    return False
                if (idx & 7) == 7:
                    sleep(0)  # Yield GIL so 250 Hz RS servo thread never starves on feedback age.
            return True

    def plan(self, measured, goal, tolerance, endpoint=None, rotation=None):
        with self.plan_lock:
            planner = self.planner
            start = np.clip(measured, self.command_low, self.command_high)
            self.data.qpos[self.q_idx] = start
            mujoco.mj_kinematics(self.model, self.data)
            planner.sync()
            if not planner.valid(start):
                raise MotionRejected("Starting pose violates the collision model")
            if goal is None:
                candidates = [self.home] if planner.valid(self.home) else []
            elif endpoint is not None:
                candidates = [endpoint] if planner.valid(endpoint) else []
            else:
                if workspace_excludes(self, goal, tolerance):
                    raise MotionRejected("Target outside joint-limited workspace")
                candidates = planner.goal_postures(start, goal, rotation)
            if not candidates:
                raise MotionRejected("No collision-free joint configuration for the target")
            path = planner.path_to(start, candidates)
            if not path:
                raise MotionRejected("RRT-Connect found no exact collision-free path")
            if goal is None:
                return [start, *(path[1:] or [self.home])], self.home
            if endpoint is not None:
                return [start, *(path[1:] or [path[-1]])], path[-1]
            distance = min(.0003, tolerance * .25)
            return [start, *planner.handoff_waypoints(path, goal, distance, rotation)], path[-1]


class JointSegment:
    """Synchronized minimum-jerk reference with measured arrival and speed bounds."""

    def __init__(self, reference, speed, target=None, *, parking=True, homing=False,
                 waypoint_tolerance=WAYPOINT_TOLERANCE, rest_speed=ARRIVAL_SPEED,
                 home_tolerance=HOME_TOLERANCE):
        self.start = reference.copy()
        self.target = np.zeros(6) if target is None else target.copy()
        self.rest_speed = HOME_REST_SPEED if parking else rest_speed
        self.parking = parking
        self.position_tolerance = home_tolerance if parking else waypoint_tolerance
        self.duration, self._scurve_ramp = _segment_profile(reference, self.target, speed, homing or parking)
        self.pace = 1.
        self.applied_pace = 0.
        self.limiting_axis = None
        peak_factor = (1. / (1. - self._scurve_ramp)) if self._scurve_ramp is not None else 1.875
        self.peak_velocity = peak_factor * (self.target - self.start) / self.duration
        self.reference = self.start
        self.elapsed = 0.
        self.max_axis_speed = 0.
        self.settled_since = None
        self.done = False

    def pace_from_feedback(self, q, period=CONTROL_DT):
        # Spread the remaining lead over the next feedback period. Keep the
        # per-send bound below as well, including when fresh samples are late.
        fractions = _axis_fractions(q, self.reference, self.peak_velocity * period)
        axis = int(np.argmin(fractions))
        self.pace = float(fractions[axis])
        self.limiting_axis = axis if self.pace < 1. else None

    def advance_reference(self, interval, q):
        dt = min(interval * self.pace, CONTROL_DT, self.duration - self.elapsed)
        # A single time scale keeps the quintic on the verified six-axis edge.
        dt *= reference_fraction(q, self.reference, self.peak_velocity * dt)
        self.applied_pace = dt / interval if interval > 0 else 0.
        self.elapsed = min(self.duration, self.elapsed + dt)
        if self._scurve_ramp is not None:
            s, _, _ = _scurve(self.elapsed / self.duration, self._scurve_ramp)
            self.reference = self.start + (self.target - self.start) * s
        else:
            remaining = 1. - self.elapsed / self.duration
            scale = remaining**3 * (10. - 15. * remaining + 6. * remaining**2)
            self.reference = self.target + (self.start - self.target) * scale
        return self.reference

    def derivatives(self):
        u = self.elapsed / self.duration
        rate = self.applied_pace / self.duration
        delta = self.target - self.start
        if self._scurve_ramp is not None:
            _, ds, d2s = _scurve(u, self._scurve_ramp)
            return delta * (ds * rate), delta * (d2s * rate**2)
        return (delta * (30 * u**2 * (1 - u)**2 * rate),
                delta * (60 * u * (1 - u) * (1 - 2*u) * rate**2))

    def tail_limits(self):
        """Worst full-pace speed and acceleration remaining after peak speed."""
        u = self.elapsed / self.duration
        travel = np.max(np.abs(self.target - self.start))
        if self._scurve_ramp is not None:
            r = self._scurve_ramp
            _, ds, _ = _scurve(u, r)
            vc = 1. / (1. - r)
            x = .5 if u <= 1. - .5 * r else max(0., (1. - u) / r)
            dh = 30. * x**2 * (1. - x)**2
            return travel * ds / self.duration, travel * (vc / r) * dh / self.duration**2
        peak = max(u, .5 + np.sqrt(3.) / 6.)
        return (travel * 30 * u**2 * (1 - u)**2 / self.duration,
                travel * 60 * peak * (1 - peak) * (2 * peak - 1) / self.duration**2)

    def advance(self, interval, stamp, q, velocity):
        self.advance_reference(interval, q)
        at_target = np.all((self.target - self.position_tolerance <= q) &
                           (q <= self.target + self.position_tolerance))
        self.max_axis_speed = np.max(np.abs(velocity))
        at_rest = self.max_axis_speed <= self.rest_speed
        if interval > 2 * CONTROL_DT:
            self.settled_since = None
        if self.elapsed >= self.duration and at_target and at_rest:
            if self.settled_since is None:
                self.settled_since = stamp
            self.done = stamp - self.settled_since >= (.2 if self.parking else CONTROL_DT)
        else:
            self.settled_since = None
        return self.reference


def _quintic(u):
    return u**3 * (10. - 15. * u + 6. * u**2)


def _fine_derivatives(u):
    return (30. * u**2 * (1. - u)**2 / FINE_STEP_TIME,
            60. * u * (1. - u) * (1. - 2. * u) / FINE_STEP_TIME**2)


class _FineRamp:
    """Superpose minimum-jerk increments so replanning never resets speed or acceleration."""

    def __init__(self):
        self.active = []
        self.velocity = np.zeros(6)
        self.acceleration = np.zeros(6)
        self.target = None

    def _scale(self, step, speed, accel):
        # Bound the sum over the whole remaining horizon. Include every extremum
        # of each active quintic's velocity and acceleration in the partition.
        peaks = np.array([.5 - np.sqrt(3.) / 6., .5, .5 + np.sqrt(3.) / 6., 1.])
        ages = np.array([age for age, _ in self.active] + [0.])
        grid = np.sort(np.clip(np.r_[np.linspace(0., 1., 21),
                                     (peaks - ages[:, None]).ravel()], 0., 1.))
        v, a = _fine_derivatives(np.minimum(1., ages[:, None] + grid))
        increments = np.array([delta for _, delta in self.active] + [step])
        scale = 1.
        for profile, limit in ((v, speed), (a, accel)):
            # Within each interval each term is monotone. Bound both signs
            # independently, preserving the direction of the six-axis step.
            terms = profile[:, :, None] * increments[:, None, :]
            for sign in (-1., 1.):
                upper = np.maximum(sign * terms[:, :-1], sign * terms[:, 1:])
                remaining = limit - upper[:-1].sum(axis=0)
                ratios = np.divide(remaining, upper[-1], out=np.ones_like(remaining), where=upper[-1] > 0.)
                scale = min(scale, float(ratios.min()))
        return max(0., scale)

    def stage(self, reference, step, speed, accel=FINE_MAX_ACCEL):
        delta = self._scale(step, speed, accel) * step
        if np.any(delta):
            self.active.append((0., delta))
            self.target = (reference if self.target is None else self.target) + delta
        return delta

    def sample(self, dt):
        remaining = []
        q = self.target.copy()
        self.velocity.fill(0.)
        self.acceleration.fill(0.)
        for age, delta in self.active:
            u = age + dt / FINE_STEP_TIME
            if u < 1. - 1e-12:
                remaining.append((u, delta))
                q -= (1. - _quintic(u)) * delta
                v, a = _fine_derivatives(u)
                self.velocity += v * delta
                self.acceleration += a * delta
        self.active = remaining
        if not remaining:
            self.target = None
        return q


class PlannedMotion:
    """Track verified edges and optionally blend local pose corrections into the last one."""

    def __init__(self, geometry, policy, path, speed, goal, rotation=None, *,
                 fine_speed=FIRST_TRIAL_SPEED, pose_blend=True, spline_knots=None,
                 spline_parameterization="chord", input_shaper=None, min_ramp_s=0.):
        self.geometry, self.policy, self.speed = geometry, policy, speed
        self.fine_speed = min(speed, fine_speed)
        self.goal = goal
        self.zero_sent_at = None
        self.rotation = rotation
        self.progress_error = np.inf
        self.last_progress = None
        self.policy_evaluations = 0
        self.goal_hold_since = None
        self.goal_hold_interruptions = Counter()
        self.fine = self.done = False
        self.ramp = _FineRamp()
        self._fine_since = self._next_policy = None
        self._blend_enabled = rotation is not None and pose_blend and goal is not None
        self._blend_ready_since = None
        self._blend_weight = 0.
        self.blend_updates = 0
        self.blend_lead = None
        self._in_tolerance_since = None
        self._settling = False
        self.waypoints = list(path)
        self.has_start_bridge = not np.array_equal(path[0], policy.reference)
        self._spline_knots = None
        self._spline_parameterization = spline_parameterization
        self._input_shaper = input_shaper
        self._min_ramp_s = float(min_ramp_s)
        if spline_knots is not None:
            knots = np.asarray(spline_knots, dtype=float)
            if (knots.ndim == 2 and knots.shape[1] == 6 and len(knots) >= 2
                    and np.allclose(knots[0], path[0], atol=1e-9)):
                self._spline_knots = knots
        if self._spline_knots is not None:
            self.waypoints = ([path[0], self._spline_knots[-1]] if self.has_start_bridge
                              else [self._spline_knots[-1]])
        elif not self.has_start_bridge:
            self.waypoints = self.waypoints[1:]
        self.index = 0
        self._next_segment()
        if self._spline_knots is not None:
            if self.has_start_bridge:
                spline_seg = JointTrajectorySegment(
                    self._spline_knots, speed, parking=goal is None,
                    home_tolerance=self.geometry.home_tolerance,
                    parameterization=self._spline_parameterization,
                    input_shaper=self._input_shaper,
                    min_ramp_s=self._min_ramp_s)
                total = self.segment.duration + spline_seg.duration
            else:
                total = self.segment.duration
            self.timeout = 1.5 * total + 3. * max(1, len(self.waypoints))
        else:
            self.timeout = sum(segment_duration(a, b, speed, goal is None)
                               for a, b in zip([policy.reference, *self.waypoints], self.waypoints))
            self.timeout = 1.5 * self.timeout + 3 * len(self.waypoints)

    def _next_segment(self):
        last = self.index == len(self.waypoints) - 1
        handoff = last and self.goal is not None
        if last and self._spline_knots is not None:
            self.segment = JointTrajectorySegment(
                self._spline_knots, self.speed,
                parking=last and self.goal is None,
                rest_speed=HANDOFF_SPEED if handoff else ARRIVAL_SPEED,
                waypoint_tolerance=HANDOFF_JOINT_TOLERANCE if handoff else WAYPOINT_TOLERANCE,
                home_tolerance=self.geometry.home_tolerance,
                parameterization=self._spline_parameterization,
                input_shaper=self._input_shaper,
                min_ramp_s=self._min_ramp_s)
            return
        self.segment = JointSegment(self.policy.reference, self.speed, self.waypoints[self.index],
                                    parking=last and self.goal is None, homing=self.goal is None,
                                    rest_speed=HANDOFF_SPEED if handoff else ARRIVAL_SPEED,
                                    waypoint_tolerance=HANDOFF_JOINT_TOLERANCE if handoff else WAYPOINT_TOLERANCE,
                                    home_tolerance=self.geometry.home_tolerance)

    @property
    def traversing(self):
        return not self.fine and self.segment.elapsed < self.segment.duration

    @property
    def fine_streaming(self):
        return bool(self.ramp.active)

    def stream_fine(self, interval, q, velocity):
        """Check each send, including the deceleration after entering tolerance."""
        if not self.fine_streaming:
            return
        self._send_correction(self.ramp.sample(interval), q, velocity)

    def _send_correction(self, candidate, q, velocity):
        self._check_fine_reference(candidate)
        if reference_fraction(q, self.policy.reference, candidate - self.policy.reference) < 1.:
            raise RefinementStalled("Fine reference exceeds tracking lead")
        self.geometry.check_step(q, self.policy.reference, candidate, velocity)
        self.policy.reference = candidate

    def _path_feedback(self, q):
        # The path clock compares against its nominal reference. Include the
        # correction already sent when budgeting lead, on both clocks.
        if self.blend_updates:
            return q - (self.policy.reference - self.segment.reference)
        return q

    def pace_from_feedback(self, q, period):
        self.segment.pace_from_feedback(self._path_feedback(q), period)

    def stream_path(self, interval, q, velocity):
        """Send-side sampling of the planned edge. Only fresh feedback can finish a waypoint."""
        previous_path = self.segment.reference
        candidate = self.segment.advance_reference(interval, self._path_feedback(q))
        if self.blend_updates:
            # Translate the ramp's absolute endpoint with the nominal path.
            # Keep accumulated corrections even between overlapping ramps.
            shift = candidate - previous_path
            if self.ramp.active:
                self.ramp.target += shift
                candidate = self.ramp.sample(interval)
            else:
                candidate = self.policy.reference + shift
            self._send_correction(candidate, q, velocity)
            if self.segment.elapsed >= self.segment.duration:
                self.fine = True  # preserve the ramp, PPO clock and action history
            return
        self.geometry.check_step(q, self.policy.reference, candidate, velocity)
        self.policy.reference = candidate

    @property
    def holding_zero(self):
        return self.segment.parking and self.segment.elapsed >= self.segment.duration

    def _check_fine_reference(self, candidate):
        probe = self.geometry.guard
        if np.linalg.norm(probe.tcp_at(candidate) - self.goal) > FINE_REGION:
            raise RefinementStalled("PolicyIK reference would leave the fine-control region")
        if self.rotation is not None and ROTATION_WEIGHT * np.linalg.norm(
                rotation_error(self.rotation, probe.tcp.xmat.reshape(3, 3))) > FINE_REGION:
            raise RefinementStalled("Orientation reference would leave the fine-control region")

    def _hold_goal(self, interval, stamp, q, velocity, position, rotation, tolerance):
        reference = self.policy.reference
        distance = np.linalg.norm(position - self.goal)
        angle = np.linalg.norm(rotation_error(self.rotation, rotation)) if self.rotation is not None else 0.
        reason = None
        if interval > 2 * CONTROL_DT:
            reason = "反馈间断"
        elif distance > tolerance:
            reason = "实测位置超差"
        elif angle > ORIENTATION_TOLERANCE:
            reason = "实测姿态超差"
        elif np.max(np.abs(reference - q)) > HANDOFF_JOINT_TOLERANCE:
            reason = "关节参考偏差超过 2°"
        if reason is not None:
            self.goal_hold_interruptions[reason] += 1
            self.goal_hold_since = None
            self._in_tolerance_since = None
            self._settling = False
            return False

        # Only seek the inner band if streaming corrections have already begun.
        # A path that arrived on its own should go straight into confirmation.
        if self._fine_since is not None and not self._settling:
            if self._in_tolerance_since is None:
                self._in_tolerance_since = stamp
            inside = (distance <= FINE_HOLD_RATIO * tolerance and
                      angle <= FINE_HOLD_RATIO * ORIENTATION_TOLERANCE)
            if not inside and stamp - self._in_tolerance_since < FINE_HOLD_GRACE:
                return False
            self._settling = True

        # Stop accepting corrections, then drain the verified ramp before
        # counting any time toward the stationary position window.
        if self.fine_streaming:
            self.goal_hold_since = None
            return True

        # Maintain the exact same verified reference through confirmation and after return.
        self.geometry.check_step(q, reference, reference, velocity)
        if self.goal_hold_since is not None:
            self._hold_low = np.minimum(self._hold_low, q)
            self._hold_high = np.maximum(self._hold_high, q)
            if np.max(self._hold_high - self._hold_low) > GOAL_JOINT_SPAN:
                self.goal_hold_interruptions["窗口内关节跨度超过 0.10°"] += 1
                self.goal_hold_since = None
        if self.goal_hold_since is None:
            self.goal_hold_since = stamp
            self._hold_low = self._hold_high = q.copy()
        self.segment.settled_since = None
        self.segment.max_axis_speed = np.max(np.abs(velocity))
        self.last_progress = None
        self.done = stamp - self.goal_hold_since >= GOAL_DWELL
        return True

    def blend_path(self, interval, stamp, q, velocity, position, rotation, tolerance):
        """Feedback only. Correct a persistent miss, excluding the remaining planned motion."""
        seg = self.segment
        if (not self._blend_enabled or not self.traversing or self.index != len(self.waypoints) - 1
                or seg.elapsed < .5 * seg.duration or seg.duration - seg.elapsed > POSE_BLEND_WINDOW
                or np.array_equal(seg.target, seg.start)):
            return
        distance = np.linalg.norm(self.goal - position)
        angle = np.linalg.norm(rotation_error(self.rotation, rotation))
        goal_error = max(distance, ROTATION_WEIGHT * angle)
        if self.blend_updates and goal_error > FINE_REGION:
            raise RefinementStalled("Measured TCP left the PolicyIK fine-control region")
        speed, accel = seg.tail_limits()
        if (interval > 2 * CONTROL_DT or seg.pace < 1. or speed > HANDOFF_SPEED
                or np.max(np.abs(velocity)) > HANDOFF_SPEED
                or np.max(np.abs(q - seg.target)) > HANDOFF_JOINT_TOLERANCE
                or np.max(np.abs(q - self.policy.reference)) > HANDOFF_JOINT_TOLERANCE
                or goal_error >= FINE_REGION or (distance <= tolerance and angle <= ORIENTATION_TOLERANCE)
                or speed >= self.speed or accel >= MAX_JOINT_ACCEL):
            self._blend_ready_since = None
            return

        probe = self.geometry.guard
        nominal = probe.tcp_at(seg.reference)
        nominal_rot = probe.tcp.xmat.reshape(3, 3).copy()
        if max(np.linalg.norm(self.goal - nominal),
               ROTATION_WEIGHT * np.linalg.norm(rotation_error(self.rotation, nominal_rot))) > FINE_REGION:
            self._blend_ready_since = None
            return
        # The planner may trim the last edge slightly short of the actual goal.
        # Move that endpoint bias with the uncorrected nominal reference.
        endpoint = probe.tcp_at(seg.target)
        end_rot = probe.tcp.xmat.reshape(3, 3)
        translation = nominal + (self.goal - endpoint) - position
        angular = rotation_error(self.rotation @ end_rot.T @ nominal_rot, rotation)
        miss, turn = np.linalg.norm(translation), np.linalg.norm(angular)
        # Leave a margin for encoder quantization and lag that settles on its own.
        # Near rest in the last 250 ms, dynamic lag has faded so a smaller persistent error
        # (> 1.15x tolerance) indicates static load sag that should blend without restarting.
        remaining = seg.duration - seg.elapsed
        peak_speed = max(speed, float(np.max(np.abs(velocity))))
        if self.blend_updates:
            threshold = 1.
        elif remaining <= POSE_BLEND_FINAL_WINDOW and peak_speed <= .25 * HANDOFF_SPEED:
            threshold = 1.
        elif remaining <= POSE_BLEND_TAIL_WINDOW and peak_speed <= .5 * HANDOFF_SPEED:
            threshold = POSE_BLEND_TAIL_ENTRY_RATIO
        else:
            threshold = POSE_BLEND_ENTRY_RATIO
        if (max(miss, ROTATION_WEIGHT * turn) > FINE_REGION
                or (miss <= threshold * tolerance and turn <= threshold * ORIENTATION_TOLERANCE)):
            self._blend_ready_since = None
            return
        if self._blend_ready_since is None:
            self._blend_ready_since = stamp
        if stamp - self._blend_ready_since < CONTROL_DT:
            return
        if self._fine_since is None:
            self.policy.reset_history()
        self._correct(interval, stamp, q, velocity, position, rotation, tolerance, True,
                      translation, angular, goal_error, self.speed - speed, MAX_JOINT_ACCEL - accel)

    def _blend_gain(self, stamp, goal_error):
        blend_time = POSE_BLEND_TIME if self.blend_updates or self.traversing else FINE_BLEND_TIME
        blend = _quintic(min(1., (stamp - self._fine_since) / blend_time))
        if self.blend_updates or self.traversing:
            # Rate-limit the spatial weight even when encoder quantization changes it abruptly.
            spatial = _quintic(np.clip((FINE_REGION - goal_error) / (FINE_REGION - .001), 0., 1.))
            change = CONTROL_DT / POSE_BLEND_TIME
            self._blend_weight += np.clip(spatial - self._blend_weight, -change, change)
            blend = min(blend, self._blend_weight)
        return blend

    def _correct(self, interval, stamp, q, velocity, position, rotation, tolerance, interpolate_fine,
                 translation, angular, goal_error, speed_budget=np.inf, accel_budget=FINE_MAX_ACCEL):
        policy, guard = self.policy, self.geometry
        previous = policy.reference.copy()
        if interpolate_fine:
            # Feedback and safety remain at 100 Hz. Only the correction
            # runs at the training rate. Skip missed slots without bursts.
            if self._next_policy is None:
                self._next_policy = stamp
                self._fine_since = stamp - CONTROL_DT
            if stamp + 1e-9 < self._next_policy:
                return
            self._next_policy += CONTROL_DT
            if self._next_policy <= stamp:
                self._next_policy = stamp + CONTROL_DT
            interval = CONTROL_DT
        # Let small in-tolerance corrections settle at the measured arrival speed.
        distance = np.linalg.norm(translation)
        angle = np.linalg.norm(angular) if angular is not None else 0.
        ramp_speed = min(self.fine_speed, speed_budget)
        inside = distance <= tolerance and angle <= ORIENTATION_TOLERANCE
        fine_speed = min(ramp_speed, ARRIVAL_SPEED) if inside else ramp_speed
        self.policy_evaluations += 1
        dt = min(CONTROL_DT, interval)
        bound = fine_speed * dt
        guard.guard.tcp_at(q)
        jac = guard.guard.task_jacobian(angular is not None)
        response = FINE_RESPONSE_TIME
        if self.traversing:
            response *= POSE_BLEND_RESPONSE_FACTOR
        share = dt / response
        if angular is None:
            policy.advance(self.goal, q, velocity, position, rotation, interval, fine_speed)
            step = policy.reference - previous
            policy.reference = previous  # Stage the proposal until the guard accepts it.
            if not np.isfinite(step).all() or np.max(np.abs(step)) > bound + 1e-12:
                raise RefinementStalled("PolicyIK proposal exceeds the fine-control step limit", recoverable=False)
        else:
            residual = np.r_[translation, ROTATION_WEIGHT * angular]
            step = policy.pose_step(jac, residual, velocity)
            if not np.isfinite(step).all():
                raise RefinementStalled("Non-finite pose correction", recoverable=False)
        # The encoder residual includes motion the drives have yet to follow.
        # Bound the predicted translation and rotation of each new correction.
        action_unit = POSE_STEP if angular is not None else reference_step_limit(distance)
        task_step = jac @ step
        scale = max(1., np.max(np.abs(step)) / bound,
                    np.linalg.norm(task_step[:3]) / (share * max(distance, tolerance)))
        if angular is not None:
            scale = max(scale, np.linalg.norm(task_step[3:]) /
                        (share * ROTATION_WEIGHT * max(angle, ORIENTATION_TOLERANCE)))
        candidate = np.clip(previous + step / scale, guard.command_low, guard.command_high)
        self._check_fine_reference(candidate)
        step = candidate - previous
        fraction = reference_fraction(q, previous, step)
        if fraction < 1.:
            candidate = previous + fraction * step
            self._check_fine_reference(candidate)
        guard.check_step(q, previous, candidate, velocity)
        if interpolate_fine:
            # Account for corrections still in flight before reserving a
            # new endpoint. Only the checked send samples reach the bus.
            base = previous if self.ramp.target is None else self.ramp.target
            blend = self._blend_gain(stamp, goal_error)
            delta = np.clip(base + blend * (candidate - previous),
                            guard.command_low, guard.command_high) - base
            delta *= reference_fraction(q, base, delta)
            applied = self.ramp.stage(previous, delta, ramp_speed, min(FINE_MAX_ACCEL, accel_budget))
            if self.ramp.target is not None:
                self._check_fine_reference(self.ramp.target)
                guard.check_step(q, previous, self.ramp.target, velocity)
            if self.traversing and np.any(applied):
                if not self.blend_updates:
                    self.blend_lead = self.segment.duration - self.segment.elapsed
                self.blend_updates += 1
            policy.last_action = applied / action_unit
            return
        policy.last_action = (candidate - previous) / action_unit
        policy.reference = candidate

    def advance(self, interval, stamp, q, velocity, position, rotation, tolerance=0., *,
                motor_velocity=None, interpolate_fine=False):
        if self.done:
            return
        policy, guard = self.policy, self.geometry
        previous = policy.reference.copy()
        last_reference_sent = (self.goal is not None and self.index == len(self.waypoints) - 1
                               and self.segment.elapsed >= self.segment.duration)
        if (self.fine or last_reference_sent) and self._hold_goal(
                interval, stamp, q, velocity, position, rotation, tolerance):
            return
        if self.fine:
            distance = np.linalg.norm(position - self.goal)
            angular = rotation_error(self.rotation, rotation) if self.rotation is not None else None
            angle = np.linalg.norm(angular) if angular is not None else 0.
            if max(distance, angle * ROTATION_WEIGHT) > FINE_REGION:
                raise RefinementStalled("Measured TCP left the PolicyIK fine-control region")
            error = max(distance, tolerance * angle / ORIENTATION_TOLERANCE)
            if self.last_progress is None or error < .9 * self.progress_error:
                self.progress_error, self.last_progress = error, stamp
            elif error > tolerance and stamp - self.last_progress >= 1.:
                raise RefinementStalled("PolicyIK fine control stopped making progress")
            self._correct(interval, stamp, q, velocity, position, rotation, tolerance, interpolate_fine,
                          self.goal - position, angular, max(distance, angle * ROTATION_WEIGHT))
            return
        candidate = self.segment.advance(interval, stamp, q, velocity)
        guard.check_step(q, previous, candidate, velocity)
        policy.reference = candidate
        # The first optional bridge slews the previous command to the
        # measured planning origin. It isn't a physical waypoint to reacquire.
        start_bridge_sent = (self.has_start_bridge and self.index == 0
                             and self.segment.elapsed >= self.segment.duration)
        if not self.fine and (self.segment.done or start_bridge_sent):
            self.index += 1
            if self.index < len(self.waypoints):
                self._next_segment()
            elif self.goal is None:
                self.done = True
            else:
                self.fine = True
                self._fine_since = self._next_policy = None
                policy.reset_history()


def _scurve(tau, ramp):
    """C2 quintic-blended S-curve mapping tau in [0, 1] -> (s, ds/dtau, d2s/dtau2)."""
    tau = float(np.clip(tau, 0., 1.))
    r = float(np.clip(ramp, 1e-3, .5))
    vc = 1. / (1. - r)
    if tau < r:
        x = tau / r
        h = x**3 * (10. - 15. * x + 6. * x**2)
        dh = 30. * x**2 * (1. - x)**2
        H = x**4 * (2.5 - 3. * x + x**2)
        return vc * r * H, vc * h, (vc / r) * dh
    if tau <= 1. - r:
        return vc * (tau - .5 * r), vc, 0.
    x = (1. - tau) / r
    h = x**3 * (10. - 15. * x + 6. * x**2)
    dh = 30. * x**2 * (1. - x)**2
    H = x**4 * (2.5 - 3. * x + x**2)
    return 1. - vc * r * H, vc * h, -(vc / r) * dh


def _build_corner_blend_knots(pts, blend_frac, terminal_steps=1):
    """Build C2-friendly anchor knots along a multi-segment polyline with rounded corners."""
    n = len(pts)
    knots = [pts[0]]
    for i in range(n - 1):
        p0, p1 = pts[i], pts[i + 1]
        edge = p1 - p0
        edge_len = float(np.linalg.norm(edge))
        a = 0. if i == 0 else blend_frac
        b = 1. if i == n - 2 else 1. - blend_frac
        span = max(0., b - a)
        # Keep long straight edges straight by anchoring every ~0.25 rad.
        substeps = max(1, int(np.ceil(span * edge_len / 0.25)))
        if i == n - 2:
            substeps = max(substeps, terminal_steps)
        for k in range(substeps + 1):
            t = a + span * (k / substeps)
            q = p0 + t * edge
            if float(np.linalg.norm(q - knots[-1])) > 1e-6:
                knots.append(q)
        if i < n - 2:
            # Quadratic Bezier apex at interior corner p1 keeps the C2 spline
            # tangent-aligned with both adjacent edges without outward overshoot.
            q_before = p0 + (1. - blend_frac) * edge
            q_after = p1 + blend_frac * (pts[i + 2] - p1)
            apex = 0.25 * q_before + 0.5 * p1 + 0.25 * q_after
            if float(np.linalg.norm(apex - knots[-1])) > 1e-6:
                knots.append(apex)
    if float(np.linalg.norm(pts[-1] - knots[-1])) > 1e-9:
        knots.append(pts[-1])
    else:
        knots[-1] = pts[-1].copy()
    return np.asarray(knots, dtype=float)


def make_zvd_shaper(freq_hz, zeta=0.15):
    """Build a 3-impulse Zero-Vibration-Derivative (ZVD) input shaper ``(amplitudes, delays_s)``.

    Robust to ±20% natural frequency shifts across arm reach while keeping exact endpoints,
    C2 derivative continuity, and strict velocity/acceleration bounds via convex combination.
    """
    fn = float(freq_hz)
    z = float(np.clip(zeta, 0.0, 0.7))
    if not np.isfinite(fn) or fn <= 0.:
        raise ValueError("freq_hz must be finite and positive")
    rt = float(np.sqrt(max(1. - z * z, 1e-6)))
    k = float(np.exp(-z * np.pi / rt))
    td = 1. / (fn * rt)
    denom = (1. + k) ** 2
    amps = (1. / denom, (2. * k) / denom, (k * k) / denom)
    delays = (0., 0.5 * td, td)
    return amps, delays


def make_ei_shaper(freq_hz, zeta=0.12, v_tol=0.05):
    """Build a 3-impulse Extra-Insensitive (EI) input shaper ``(amplitudes, delays_s)``.

    Uses the same total delay ``T_d = 1 / f_d`` as ZVD while widening the ``<= v_tol``
    insensitivity band by ~40% (~±28% around ``freq_hz``) to cover reach-dependent modal
    shifts along a trajectory, while preserving strict convex-combination guarantees.
    """
    fn = float(freq_hz)
    z = float(np.clip(zeta, 0.0, 0.6))
    vt = float(np.clip(v_tol, 0.0, 0.25))
    if not np.isfinite(fn) or fn <= 0.:
        raise ValueError("freq_hz must be finite and positive")
    rt = float(np.sqrt(max(1. - z * z, 1e-6)))
    k = float(np.exp(-z * np.pi / rt))
    td = 1. / (fn * rt)
    a1 = (1. + vt) / 4.
    a3 = (1. + vt) * (k * k) / 4.
    a2 = (1. - vt) * k / 2.
    total = a1 + a2 + a3
    amps = (a1 / total, a2 / total, a3 / total)
    t2 = 0.5 * td * (1. + 0.09 * z * (1. - vt))
    delays = (0., t2, td)
    return amps, delays


class JointTrajectorySegment:
    """C2-smooth continuous multi-waypoint spline streamed without intermediate stops."""

    def __init__(self, knots, speed, *, max_accel=None, parking=False,
                 waypoint_tolerance=HANDOFF_JOINT_TOLERANCE, rest_speed=HANDOFF_SPEED,
                 home_tolerance=HOME_TOLERANCE, parameterization="uniform", input_shaper=None,
                 min_ramp_s=0.):
        if max_accel is None:
            max_accel = MAX_JOINT_ACCEL

        pts = np.asarray(knots, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 6 or len(pts) < 2 or not np.isfinite(pts).all():
            raise ValueError("Expected at least two finite 6-joint waypoints")
        self.start = pts[0].copy()
        self.target = pts[-1].copy()
        seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        total_len = float(np.sum(seg_lengths))
        self.parking = parking
        self.position_tolerance = home_tolerance if parking else waypoint_tolerance
        self.rest_speed = HOME_REST_SPEED if parking else rest_speed
        if total_len <= 1e-12:
            self.spline = None
            self.ramp = 0.25
            self.duration = CONTROL_DT
            self.peak_velocity = np.zeros(6)
            self._taus = np.array([0., 1.])
            self._tail_max_speed = np.array([0., 0.])
            self._tail_max_accel = np.array([0., 0.])
        else:
            if parameterization == "chord":
                keep = np.r_[True, seg_lengths > 1e-12]
                pts = pts[keep]
                seg_lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                total_len = float(np.sum(seg_lengths))
                arc = np.r_[0., np.cumsum(seg_lengths)] / total_len
                arc[-1] = 1.
            else:
                arc = np.linspace(0., 1., len(pts))
            self.spline = CubicSpline(arc, pts, axis=0, bc_type="not-a-knot")
            # Sample along the actual S-curve to compute exact velocity & acceleration bounds.
            taus = np.linspace(0., 1., max(300, len(pts) * 4))
            grid = np.linspace(0., 1., len(taus))
            dq_du_all = self.spline(grid, 1)
            max_dq_du = float(np.max(np.abs(dq_du_all)))
            t_est = max(CONTROL_DT, max_dq_du / speed)
            ramp_floor = float(min_ramp_s) / max(t_est, CONTROL_DT) if min_ramp_s > 0. else 0.
            self.ramp = float(np.clip(max(.9 / max(t_est, 1.8), ramp_floor), .08, .45))
            s_vals = np.empty_like(taus)
            ds_vals = np.empty_like(taus)
            d2s_vals = np.empty_like(taus)
            for idx, tau in enumerate(taus):
                s_vals[idx], ds_vals[idx], d2s_vals[idx] = _scurve(tau, self.ramp)
            q1 = self.spline(s_vals, 1)
            q2 = self.spline(s_vals, 2)
            v_unit = q1 * ds_vals[:, None]
            a_unit = q1 * d2s_vals[:, None] + q2 * (ds_vals[:, None]**2)
            t_vel = 1.001 * float(np.max(np.abs(v_unit))) / speed
            max_a_unit = float(np.max(np.abs(a_unit)))
            t_acc = float(np.sqrt(1.001 * max_a_unit / max_accel)) if max_a_unit > 0. else 0.
            self.duration = max(CONTROL_DT, t_vel, t_acc)
            self.peak_velocity = np.max(np.abs(v_unit), axis=0) / self.duration
            v_abs = np.max(np.abs(v_unit), axis=1) / self.duration
            a_abs = np.max(np.abs(a_unit), axis=1) / (self.duration**2)
            self._taus = taus
            self._tail_max_speed = np.maximum.accumulate(v_abs[::-1])[::-1]
            self._tail_max_accel = np.maximum.accumulate(a_abs[::-1])[::-1]
        self._nominal_duration = self.duration
        self._shaper = None
        if input_shaper is not None and self.spline is not None:
            amps, delays = input_shaper
            self._shaper = (tuple(float(a) for a in amps), tuple(float(d) for d in delays))
            self.duration = self._nominal_duration + self._shaper[1][-1]
        self.pace = 1.
        self.applied_pace = 0.
        self.limiting_axis = None
        self.reference = self.start.copy()
        self.elapsed = 0.
        self.max_axis_speed = 0.
        self.settled_since = None
        self.done = False

    def _nominal_q(self, t):
        if t <= 0.:
            return self.start
        if t >= self._nominal_duration:
            return self.target
        s, _, _ = _scurve(t / self._nominal_duration, self.ramp)
        # The S-curve can round to 1 before the last tick. Evaluating the
        # final cubic there can put a zero target a few ulps below its stop.
        return self.target if s >= 1. else np.asarray(self.spline(s), dtype=float)

    def _nominal_vel_acc(self, t, rate_scale=1.0):
        if t <= 0. or t >= self._nominal_duration:
            return np.zeros(6), np.zeros(6)
        s, ds, d2s = _scurve(t / self._nominal_duration, self.ramp)
        rate = rate_scale / self._nominal_duration
        du_dt = ds * rate
        d2u_dt2 = d2s * (rate**2)
        q1 = np.asarray(self.spline(s, 1), dtype=float)
        q2 = np.asarray(self.spline(s, 2), dtype=float)
        return q1 * du_dt, q1 * d2u_dt2 + q2 * (du_dt**2)

    def _local_velocity(self):
        if self.spline is None:
            return np.zeros(6)
        if self._shaper is None:
            s, ds, _ = _scurve(self.elapsed / self._nominal_duration, self.ramp)
            return self.spline(s, 1) * (ds / self._nominal_duration)
        vel = np.zeros(6)
        for amp, delay in zip(*self._shaper):
            v_i, _ = self._nominal_vel_acc(self.elapsed - delay, 1.0)
            vel = vel + amp * v_i
        return vel

    def pace_from_feedback(self, q, period=CONTROL_DT):
        v = self._local_velocity()
        fractions = _axis_fractions(q, self.reference, v * period)
        axis = int(np.argmin(fractions))
        self.pace = float(fractions[axis])
        self.limiting_axis = axis if self.pace < 1. else None

    def advance_reference(self, interval, q):
        dt = min(interval * self.pace, CONTROL_DT, self.duration - self.elapsed)
        v = self._local_velocity()
        dt *= reference_fraction(q, self.reference, v * dt)
        self.applied_pace = dt / interval if interval > 0 else 0.
        self.elapsed = min(self.duration, self.elapsed + dt)
        if self.spline is None or self.elapsed >= self.duration:
            self.reference = self.target.copy()
        elif self._shaper is None:
            self.reference = self._nominal_q(self.elapsed)
        else:
            q_sh = np.zeros(6)
            for amp, delay in zip(*self._shaper):
                q_sh = q_sh + amp * self._nominal_q(self.elapsed - delay)
            self.reference = q_sh
        return self.reference

    def derivatives(self):
        if self.spline is None:
            return np.zeros(6), np.zeros(6)
        if self._shaper is None:
            return self._nominal_vel_acc(self.elapsed, self.applied_pace)
        vel = np.zeros(6)
        acc = np.zeros(6)
        for amp, delay in zip(*self._shaper):
            v_i, a_i = self._nominal_vel_acc(self.elapsed - delay, self.applied_pace)
            vel = vel + amp * v_i
            acc = acc + amp * a_i
        return vel, acc

    def tail_limits(self):
        """Worst full-pace speed and acceleration remaining along this spline."""
        if self.spline is None or self.elapsed >= self.duration:
            return 0., 0.
        lag = 0. if self._shaper is None else self._shaper[1][-1]
        tau = float(np.clip((self.elapsed - lag) / self._nominal_duration, 0., 1.))
        idx = min(int(np.searchsorted(self._taus, tau, side="left")), len(self._taus) - 1)
        return float(self._tail_max_speed[idx]), float(self._tail_max_accel[idx])

    def advance(self, interval, stamp, q, velocity):
        self.advance_reference(interval, q)
        at_target = np.all(np.abs(self.target - q) <= self.position_tolerance)
        self.max_axis_speed = float(np.max(np.abs(velocity)))
        at_rest = self.max_axis_speed <= self.rest_speed
        if interval > 2 * CONTROL_DT:
            self.settled_since = None
        if self.elapsed >= self.duration and at_target and at_rest:
            if self.settled_since is None:
                self.settled_since = stamp
            self.done = stamp - self.settled_since >= (.2 if self.parking else CONTROL_DT)
        else:
            self.settled_since = None
        return self.reference


class ContinuousTrajectoryMotion:
    """Stream a collision-verified continuous joint spline inside PolicyIK's servo loop."""

    def __init__(self, geometry, policy, knots, speed, goal, rotation=None, *,
                 parameterization="uniform", input_shaper=None, min_ramp_s=0.):
        self.geometry, self.policy, self.speed = geometry, policy, speed
        self.goal = goal
        self.rotation = rotation
        self.policy_evaluations = 0
        self.goal_hold_interruptions = Counter()
        self.fine = self.done = False
        self.has_start_bridge = False
        self.waypoints = [np.asarray(knots[0], dtype=float), np.asarray(knots[-1], dtype=float)]
        self.index = 0
        self.segment = JointTrajectorySegment(
            knots, speed, parameterization=parameterization,
            input_shaper=input_shaper, min_ramp_s=min_ramp_s)
        self.timeout = 1.5 * self.segment.duration + 5.

    @property
    def traversing(self):
        return self.segment.elapsed < self.segment.duration

    @property
    def holding_zero(self):
        return False

    def pace_from_feedback(self, q, period):
        self.segment.pace_from_feedback(q, period)

    def stream_path(self, interval, q, velocity):
        candidate = self.segment.advance_reference(interval, q)
        self.geometry.check_step(q, self.policy.reference, candidate, velocity)
        self.policy.reference = candidate

    def advance(self, interval, stamp, q, velocity, position, rotation, tolerance=0., *, motor_velocity=None):
        if self.done:
            return
        previous = self.policy.reference.copy()
        candidate = self.segment.advance(interval, stamp, q, velocity)
        self.geometry.check_step(q, previous, candidate, velocity)
        self.policy.reference = candidate
        if self.segment.done:
            self.done = True
