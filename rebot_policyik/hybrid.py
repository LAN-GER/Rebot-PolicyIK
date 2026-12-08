"""Guarded joint-path execution and local PolicyIK refinement in MuJoCo."""

import mujoco
import numpy as np

from .env import CONTROL_DT
from .motion_planner import JointPlanner
from .servo_io import reference_step_limit
from .workspace import workspace_excludes


HANDOFF_DISTANCE = .003
MAX_GOAL_STEPS = 900
FAILURE_MESSAGES = {
    "unreachable": "目标超出关节限位下的工作空间 / Outside joint-limited workspace",
    "invalid_start": "当前姿态在限位或碰撞余量之外 / Start violates limits or clearance",
    "no_valid_goal_posture": "未找到满足限位和碰撞余量的终点姿态 / No valid goal posture",
    "no_exact_path": "规划时限内未找到完整无碰撞路径 / No collision-free path within time limit",
    "motion_guard": "下一步未通过关节限位或碰撞检查 / Next step failed limit or collision check",
    "refinement_limit": "精调超出局部范围 / Refinement left local region",
    "timeout": "目标超时 / Timed out",
}


class HybridMotion:
    def __init__(self, env, actor, seed=0):
        if env.gravity_data is None or not env.servo_feedback:
            raise ValueError("Hybrid motion needs gravity-compensated servos and feedback observations")
        self.env, self.actor = env, actor
        self.planner = JointPlanner(env, seed)
        self.preview = mujoco.MjData(env.model)
        self.phase = "hold"
        self.failure = None
        self.hold_reference = env.reference.copy() if hasattr(env, "reference") else env.start.copy()
        self.path = []
        self.fine_steps = 0
        self.handoff_mm = None
        self.reapproaches = 0

    def reject(self, reason):
        self.hold()
        self.failure = reason
        return False

    def begin(self, goal, *, home=False, home_reference=None):
        env, planner = self.env, self.planner
        self.path, self.fine_steps, self.handoff_mm = [], 0, None
        self.failure, self.homing = None, home
        self.reapproaches = 0
        planner.sync()
        self.obs = env.set_goal(goal)
        if not home and workspace_excludes(env, env.goal, env.tolerance):
            return self.reject("unreachable")
        measured = env.data.qpos[env.q_idx]
        start = np.clip(measured, env.command_low, env.command_high)
        if np.max(np.abs(measured - start)) > 1e-5 or not planner.valid(start):
            return self.reject("invalid_start")
        if home:
            parking = np.zeros(6) if home_reference is None else home_reference
            postures = [parking] if planner.valid(parking) else []
        else:
            postures = planner.goal_postures(start, env.goal)
        if not postures:
            return self.reject("no_valid_goal_posture")
        self.path = planner.path_to(start, postures)
        if not self.path:
            self.path = []
            return self.reject("no_exact_path")
        self.follow(self.path, HANDOFF_DISTANCE)
        return True

    def follow(self, path, handoff_distance):
        self.waypoints = (list(path[1:]) or [path[0]]) if self.homing else self.planner.handoff_waypoints(
            path, self.env.goal, handoff_distance)
        self.settled = self.index = self.fine_ticks_since_progress = 0
        self.phase = "path"

    def reapproach(self):
        # Once per goal, RRT-Connect may bring an out-of-distribution local
        # controller closer to the verified endpoint and let it settle first.
        env, planner = self.env, self.planner
        planner.sync()
        measured = env.data.qpos[env.q_idx]
        start = np.clip(measured, planner.low, planner.high)
        if np.max(np.abs(measured - start)) > 1e-5 or not planner.valid(start):
            return False
        path = planner.path_to(start, [self.path[-1]])
        if not path:
            return False
        self.reapproaches += 1
        self.follow(path, min(.0003, env.tolerance * .4))
        return True

    def safe_action(self, action):
        env, p = self.env, self.planner
        q = env.data.qpos[env.q_idx]
        ref = np.clip(env.reference + reference_step_limit(env.error) * np.clip(action, -1., 1.),
                      env.command_low, env.command_high)
        p.sync()
        if not np.isfinite(ref).all() or not p.edge_valid(np.clip(q, p.low, p.high), ref):
            return False
        # Preview the same actuators, inertia, gripper motion and gravity as the
        # live simulation. Test the padded collision geometry at every substep.
        def clear(data):
            p.probe.qpos[:] = data.qpos
            actual = data.qpos[env.q_idx]
            return (np.all(actual >= p.low - 1e-5) and np.all(actual <= p.high + 1e-5)
                    and p.clear_geometry())

        mujoco.mj_copyData(self.preview, env.model, env.data)
        return env.advance_reference(self.preview, ref, check=clear)

    def hold(self):
        # With gravity compensation a stationary measured pose can be held at
        # the corresponding joint reference without a persistent TCP controller.
        self.phase = "hold"
        self.hold_reference = np.clip(self.env.data.qpos[self.env.q_idx],
                                      self.env.command_low, self.env.command_high)

    def step(self):
        env = self.env
        cap = reference_step_limit(env.error)
        q = env.data.qpos[env.q_idx]
        speed = np.max(np.abs(env.data.qvel[env.v_idx]))
        if self.phase == "path":
            waypoint = self.waypoints[self.index]
            tight = self.reapproaches and self.index == len(self.waypoints) - 1
            if np.max(np.abs(waypoint - q)) < (.00015 if tight else .002) and speed < (.001 if tight else .025):
                if self.index + 1 < len(self.waypoints):
                    self.index += 1
                elif self.homing:
                    self.hold()
                else:
                    self.phase = "fine"
                    if self.handoff_mm is None:
                        self.handoff_mm = env.error * 1000
                    self.progress_error = env.error
        if self.phase == "path":
            delta = self.waypoints[self.index] - env.reference
            limit = min(cap, .85 * CONTROL_DT)
            action = delta / max(1., np.max(np.abs(delta)) / limit) / cap
        elif self.phase == "fine":
            action = self.actor(self.obs)
        else:
            action = np.clip((self.hold_reference - env.reference) / cap, -1., 1.)

        allowed = self.safe_action(action)
        if self.phase == "fine":
            predicted = np.linalg.norm(self.preview.site("tcp").xpos - env.goal) if allowed else np.inf
            actor_step = True
            if env.error <= env.tolerance * .8 and speed < .01 and predicted > env.error + 1e-6:
                # Already within tolerance at low speed. Reject a policy move
                # away from the goal and verify a measured-position hold instead.
                action = np.clip((q - env.reference) / cap, -1., 1.)
                allowed = self.safe_action(action)
                predicted = np.linalg.norm(self.preview.site("tcp").xpos - env.goal) if allowed else np.inf
                actor_step = False
            if predicted < self.progress_error * .9:
                self.progress_error = predicted
                self.fine_ticks_since_progress = 0
            elif predicted > env.tolerance:
                self.fine_ticks_since_progress += 1
            if predicted > 2 * HANDOFF_DISTANCE or self.fine_ticks_since_progress >= 30:
                if not self.reapproaches and self.reapproach():
                    # Reject the pending policy action. Follow the new path
                    # starting with the next call and the same measured state.
                    return None
                self.reject("refinement_limit" if allowed else "motion_guard")
                return None
            self.fine_steps += int(actor_step)
        if not allowed:
            self.reject("motion_guard")
            return None
        result = env.step(action)
        self.obs = result[0]
        if self.phase == "fine":
            still = np.max(np.abs(env.data.qvel[env.v_idx])) < .01
            self.settled = self.settled + 1 if still and env.error <= env.tolerance * .8 else 0
            if self.settled >= 7:
                self.hold()
        return result
