"""Plan from encoder measurements; validate each path or policy reference before MIT output."""

from collections import Counter
from threading import Lock

import mujoco
import numpy as np

from .motion_planner import JointPlanner, ROTATION_WEIGHT, rotation_error
from .servo_io import CONTROL_DT, FIRST_TRIAL_SPEED, reference_step_limit
from .workspace import workspace_excludes


FINE_REGION = .006  # metres, also applied to the weighted rotation error
FINE_RESPONSE_TIME = .30  # seconds over which to apply a measured task-space residual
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


def segment_duration(start, target, speed, homing):
    # Seeed safe_home ramps for twice the longest joint travel / max_vel.
    delta = float(np.max(np.abs(target - start)))
    factor = 2. if homing else 1.875
    t_vel = factor * delta / speed
    t_acc = float(np.sqrt(QUINTIC_AMAX * delta / MAX_JOINT_ACCEL)) if delta > 0. else 0.
    return max(CONTROL_DT, t_vel, t_acc)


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


class HardwareGeometry:
    def __init__(self, policy):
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

    def check_hold(self, q, reference, *, initial_contact_pairs=frozenset()):
        if self.hand_guiding:
            return frozenset()
        if initial_contact_pairs:
            measured_pairs = self.guard.departure_contacts(q, reference, initial_contact_pairs)
            if measured_pairs is not None:
                return measured_pairs
        elif self.guard.measured_edge_valid(q, reference):
            return frozenset()
        reason = "Measured pose or holding reference violates the collision model"
        # The guard stops at the rejected sample. A padded contact can still have a positive gap.
        if self.guard.in_bounds(reference) and self.guard.probe.ncon:
            model = self.guard.model
            contacts = self.guard.probe.contact
            blocked = [c for c in contacts if frozenset(model.geom_bodyid[c.geom]) not in initial_contact_pairs]
            contact = min(blocked or contacts, key=lambda c: c.dist)
            a, b = (model.body(model.geom_bodyid[i]).name for i in contact.geom)
            kind = "模型间距不足" if contact.dist > 0 else "模型接触或重叠"
            reason += (f" · {a} ↔ {b} {kind} · gap={1000 * contact.dist:.3f} mm"
                       f", margin={1000 * contact.includemargin:.3f} mm · J3={np.rad2deg(q[2]):+.3f}°")
        raise RuntimeError(reason)

    def check_guided_step(self, measured, previous, target, velocity):
        # Hand guiding is operator-supervised (like Seeed GravityCompensation):
        # do not fault/disable on MuJoCo collision margins or velocity projection.
        return

    def check_step(self, measured, previous, target, velocity):
        if self.hand_guiding:
            return
        guard = self.guard
        q = np.clip(measured, self.command_low, self.command_high)
        coast = np.clip(q + CONTROL_DT * velocity, self.command_low, self.command_high)
        if not (guard.measured_edge_valid(measured, target) and guard.edge_valid(previous, target)
                and guard.measured_edge_valid(measured, coast) and guard.edge_valid(coast, target)):
            raise MotionRejected("Next reference or one-tick velocity projection failed collision/limit checks")

    def can_join_first_edge(self, reference, path):
        # The reference can differ from the measured planning origin under load.
        # Check the entire alternative first edge outside the servo thread.
        with self.plan_lock:
            return self.planner.edge_valid(reference, path[1])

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
        self.duration = segment_duration(reference, self.target, speed, homing or parking)
        self.pace = 1.
        self.applied_pace = 0.
        self.limiting_axis = None
        self.peak_velocity = 1.875 * (self.target - self.start) / self.duration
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
        remaining = 1. - self.elapsed / self.duration
        scale = remaining**3 * (10. - 15. * remaining + 6. * remaining**2)
        self.reference = self.target + (self.start - self.target) * scale
        return self.reference

    def derivatives(self):
        u = self.elapsed / self.duration
        rate = self.applied_pace / self.duration
        delta = self.target - self.start
        return (delta * (30 * u**2 * (1 - u)**2 * rate),
                delta * (60 * u * (1 - u) * (1 - 2*u) * rate**2))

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


class PlannedMotion:
    """Consume verified waypoints using feedback; only then enable local policy actions."""

    def __init__(self, geometry, policy, path, speed, goal, rotation=None, *, fine_speed=FIRST_TRIAL_SPEED):
        self.geometry, self.policy, self.speed = geometry, policy, speed
        self.fine_speed = min(speed, fine_speed)
        self.goal = goal
        self.rotation = rotation
        self.progress_error = np.inf
        self.last_progress = None
        self.policy_evaluations = 0
        self.goal_hold_since = None
        self.goal_hold_interruptions = Counter()
        self.fine = self.done = False
        self._fine_start = None
        self._fine_target = None
        self._fine_elapsed = 0.
        self._fine_duration = CONTROL_DT
        self.fine_velocity = np.zeros(6)
        self.waypoints = list(path)
        self.has_start_bridge = not np.array_equal(path[0], policy.reference)
        if not self.has_start_bridge:
            self.waypoints = self.waypoints[1:]
        self.timeout = sum(segment_duration(a, b, speed, goal is None)
                           for a, b in zip([policy.reference, *self.waypoints], self.waypoints))
        self.timeout = 1.5 * self.timeout + 3 * len(self.waypoints)
        self.index = 0
        self._next_segment()

    def _next_segment(self):
        last = self.index == len(self.waypoints) - 1
        handoff = last and self.goal is not None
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
        return self.fine and self._fine_target is not None and self._fine_elapsed < self._fine_duration

    def stream_fine(self, interval, q, velocity):
        """Smoothly interpolate a 30 Hz fine-refinement step across 250/500 Hz send ticks."""
        if not self.fine_streaming:
            self.fine_velocity.fill(0.)
            return
        dt = min(interval, self._fine_duration - self._fine_elapsed)
        self._fine_elapsed += dt
        u = min(1., self._fine_elapsed / self._fine_duration)
        candidate = self._fine_start + u * (self._fine_target - self._fine_start)
        self.geometry.check_step(q, self.policy.reference, candidate, velocity)
        self.policy.reference = candidate
        if self._fine_elapsed >= self._fine_duration:
            self.fine_velocity.fill(0.)

    def _clear_fine_ramp(self):
        self._fine_start = self._fine_target = None
        self._fine_elapsed = 0.
        self.fine_velocity.fill(0.)

    def stream_path(self, interval, q, velocity):
        """Send-side sampling of the planned edge. Only fresh feedback can finish a waypoint."""
        candidate = self.segment.advance_reference(interval, q)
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
        reason = None
        if interval > 2 * CONTROL_DT:
            reason = "反馈间断"
        elif np.linalg.norm(position - self.goal) > tolerance:
            reason = "实测位置超差"
        elif self.rotation is not None and np.linalg.norm(
                rotation_error(self.rotation, rotation)) > ORIENTATION_TOLERANCE:
            reason = "实测姿态超差"
        elif np.max(np.abs(reference - q)) > HANDOFF_JOINT_TOLERANCE:
            reason = "关节参考偏差超过 2°"
        if reason is not None:
            self.goal_hold_interruptions[reason] += 1
            self.goal_hold_since = None
            return False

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
            self._clear_fine_ramp()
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
            # Let small in-tolerance corrections settle at the measured arrival speed.
            fine_speed = min(self.fine_speed, ARRIVAL_SPEED) if error <= tolerance else self.fine_speed
            policy.advance(self.goal, q, velocity, position, rotation, interval, fine_speed)
            self.policy_evaluations += 1
            candidate = policy.reference
            policy.reference = previous  # Stage the policy output until the guard accepts it.
            dt = min(CONTROL_DT, interval)
            bound = fine_speed * dt
            step = candidate - previous
            if not np.isfinite(step).all() or np.max(np.abs(step)) > bound + 1e-12:
                raise RefinementStalled("PolicyIK proposal exceeds the fine-control step limit")
            guard.guard.tcp_at(q)
            jac = guard.guard.task_jacobian(angular is not None)
            share = dt / FINE_RESPONSE_TIME
            if angular is not None:
                # For 6D pose refinement, move straight along the measured position/orientation residual
                # rather than letting the free-orientation PPO proposal kick the wrist sideways.
                desired_task = share * np.r_[self.goal - position, ROTATION_WEIGHT * angular]
                step = jac.T @ np.linalg.solve(jac @ jac.T + .01**2 * np.eye(6), desired_task)
            # The encoder residual includes motion the drives have yet to follow.
            # Bound the predicted translation and rotation of each new correction.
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
            policy.last_action = (candidate - previous) / reference_step_limit(distance)
            guard.check_step(q, previous, candidate, velocity)
            if interpolate_fine:
                self._fine_start = previous
                self._fine_target = candidate
                self._fine_elapsed = 0.
                self._fine_duration = CONTROL_DT
                self.fine_velocity = (candidate - previous) / CONTROL_DT
                return
        else:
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


class JointTrajectorySegment:
    """C2-smooth continuous multi-waypoint spline streamed without intermediate stops."""

    def __init__(self, knots, speed, *, max_accel=MAX_JOINT_ACCEL,
                 waypoint_tolerance=HANDOFF_JOINT_TOLERANCE, rest_speed=HANDOFF_SPEED):
        from scipy.interpolate import CubicSpline

        pts = np.asarray(knots, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 6 or len(pts) < 2 or not np.isfinite(pts).all():
            raise ValueError("Expected at least two finite 6-joint waypoints")
        arc = np.linspace(0., 1., len(pts))
        self.start = pts[0].copy()
        self.target = pts[-1].copy()
        self.spline = CubicSpline(arc, pts, axis=0, bc_type="not-a-knot")
        # Sample along the actual S-curve to compute exact velocity & acceleration bounds.
        taus = np.linspace(0., 1., max(300, len(pts) * 4))
        grid = np.linspace(0., 1., len(taus))
        dq_du_all = self.spline(grid, 1)
        max_dq_du = float(np.max(np.abs(dq_du_all)))
        t_est = max(CONTROL_DT, max_dq_du / speed)
        self.ramp = float(np.clip(.9 / max(t_est, 1.8), .08, .45))
        s_vals = np.empty_like(taus)
        ds_vals = np.empty_like(taus)
        d2s_vals = np.empty_like(taus)
        for idx, tau in enumerate(taus):
            s_vals[idx], ds_vals[idx], d2s_vals[idx] = _scurve(tau, self.ramp)
        q1 = self.spline(s_vals, 1)
        q2 = self.spline(s_vals, 2)
        v_unit = q1 * ds_vals[:, None]
        a_unit = q1 * d2s_vals[:, None] + q2 * (ds_vals[:, None]**2)
        t_vel = float(np.max(np.abs(v_unit))) / speed
        max_a_unit = float(np.max(np.abs(a_unit)))
        t_acc = float(np.sqrt(max_a_unit / max_accel)) if max_a_unit > 0. else 0.
        self.duration = max(CONTROL_DT, t_vel, t_acc)
        self.parking = False
        self.position_tolerance = waypoint_tolerance
        self.rest_speed = rest_speed
        self.pace = 1.
        self.applied_pace = 0.
        self.limiting_axis = None
        self.peak_velocity = np.max(np.abs(v_unit), axis=0) / self.duration
        self.reference = self.start.copy()
        self.elapsed = 0.
        self.max_axis_speed = 0.
        self.settled_since = None
        self.done = False

    def _local_velocity(self):
        s, ds, _ = _scurve(self.elapsed / self.duration, self.ramp)
        return self.spline(s, 1) * (ds / self.duration)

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
        s, _, _ = _scurve(self.elapsed / self.duration, self.ramp)
        self.reference = self.target.copy() if self.elapsed >= self.duration else np.asarray(self.spline(s), dtype=float)
        return self.reference

    def derivatives(self):
        s, ds, d2s = _scurve(self.elapsed / self.duration, self.ramp)
        rate = self.applied_pace / self.duration
        du_dt = ds * rate
        d2u_dt2 = d2s * (rate**2)
        q1 = np.asarray(self.spline(s, 1), dtype=float)
        q2 = np.asarray(self.spline(s, 2), dtype=float)
        return q1 * du_dt, q1 * d2u_dt2 + q2 * (du_dt**2)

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
            self.done = stamp - self.settled_since >= CONTROL_DT
        else:
            self.settled_since = None
        return self.reference


class ContinuousTrajectoryMotion:
    """Stream a collision-verified continuous joint spline inside PolicyIK's servo loop."""

    def __init__(self, geometry, policy, knots, speed, goal, rotation=None):
        self.geometry, self.policy, self.speed = geometry, policy, speed
        self.goal = goal
        self.rotation = rotation
        self.policy_evaluations = 0
        self.goal_hold_interruptions = Counter()
        self.fine = self.done = False
        self.has_start_bridge = False
        self.waypoints = [np.asarray(knots[0], dtype=float), np.asarray(knots[-1], dtype=float)]
        self.index = 0
        self.segment = JointTrajectorySegment(knots, speed)
        self.timeout = 1.5 * self.segment.duration + 5.

    @property
    def traversing(self):
        return self.segment.elapsed < self.segment.duration

    @property
    def holding_zero(self):
        return False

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
