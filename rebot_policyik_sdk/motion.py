"""Plan from encoder measurements; validate each path or policy reference before MIT output."""

from collections import Counter
from threading import Lock

import mujoco
import numpy as np

from .motion_planner import JointPlanner, ROTATION_WEIGHT, rotation_error
from .servo_io import CONTROL_DT, FIRST_TRIAL_SPEED, reference_step_limit
from .workspace import workspace_excludes


FINE_REGION = .006  # metres, also applied to the weighted rotation error
FINE_RESPONSE_TIME = .25  # seconds over which to apply a measured task-space residual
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


def segment_duration(start, target, speed, homing):
    # Seeed safe_home ramps for twice the longest joint travel / max_vel.
    factor = 2. if homing else 1.875
    return max(CONTROL_DT, factor * np.max(np.abs(target - start)) / speed)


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

    def check_hold(self, q, reference):
        check = self.guard.collision_free_edge if self.hand_guiding else self.guard.measured_edge_valid
        if not check(q, reference):
            raise RuntimeError("Measured pose or holding reference violates the collision model")

    def check_guided_step(self, measured, previous, target, velocity):
        check = self.guard.collision_free_edge
        coast = measured + CONTROL_DT * velocity
        if not (check(measured, target) and check(previous, target)
                and check(measured, coast) and check(coast, target)):
            raise MotionRejected("Hand-guiding reference or velocity projection violates the collision model")

    def check_step(self, measured, previous, target, velocity):
        if self.hand_guiding and not self.guard.in_bounds(previous):
            # Enter the home path smoothly from a calibrated negative zero reading.
            if (np.any(previous < self.home_feedback_low) or np.any(previous > self.model_high)
                    or np.any(target < np.minimum(previous, self.model_low)) or np.any(target > self.model_high)):
                raise MotionRejected("Homing reference outside model limits")
            self.check_guided_step(measured, previous, target, velocity)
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

    def pace_from_feedback(self, q):
        # Spread the remaining lead over the next feedback window. Keep the
        # per-send bound below as well, including when fresh samples are late.
        fractions = _axis_fractions(q, self.reference, self.peak_velocity * (2 * CONTROL_DT))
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

    def advance(self, interval, stamp, q, velocity, position, rotation, tolerance=0., *, motor_velocity=None):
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
            if angular is not None:
                # Preserve the learned translational step while correcting its predicted rotation.
                residual = np.r_[np.zeros(3), .25 * ROTATION_WEIGHT * angular - jac[3:] @ step]
                step += jac.T @ np.linalg.solve(jac @ jac.T + .01**2 * np.eye(6), residual)
            # The encoder residual includes motion the drives have yet to follow.
            # Bound the predicted translation and rotation of each new correction.
            task_step = jac @ step
            share = dt / FINE_RESPONSE_TIME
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
        else:
            candidate = self.segment.advance(interval, stamp, q, velocity)
        guard.check_step(q, previous, candidate, velocity)
        policy.reference = candidate
        # The first optional bridge slews the previous MIT command to the
        # measured planning origin. It isn't a physical waypoint to reacquire.
        home_origin_sent = (self.goal is None and self.has_start_bridge and self.index == 0
                            and self.segment.elapsed >= self.segment.duration)
        if not self.fine and (self.segment.done or home_origin_sent):
            self.index += 1
            if self.index < len(self.waypoints):
                self._next_segment()
            elif self.goal is None:
                self.done = True
            else:
                self.fine = True
                policy.reset_history()
