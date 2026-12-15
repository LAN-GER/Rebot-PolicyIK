"""RRT-Connect planning for the six RS hinges using the supplied collision geometry."""

from copy import copy

import mujoco
import numpy as np
from ompl import base as ob, geometric as og


EDGE_RESOLUTION = np.deg2rad(.5)
GEOM_PADDING = .00075  # metres per collision geom, in the planning model only
# Scale radians into metres when solving a combined position/orientation task.
ROTATION_WEIGHT = .10


def edge_samples(start, end):
    delta = end - start
    count = max(1, int(np.ceil(np.linalg.norm(delta) / EDGE_RESOLUTION)))
    for i in range(count + 1):
        yield start + delta * (i / count)


def rotation_error(target, actual):
    """Shortest rotation taking actual to target, expressed in base axes (rad)."""
    quat, delta = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, (target @ actual.T).ravel())
    mujoco.mju_quat2Vel(delta, quat, 1.)
    return delta


class JointPlanner:
    def __init__(self, env, seed=0):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.model = copy(env.model)
        collidable = (self.model.geom_contype | self.model.geom_conaffinity) != 0
        self.model.geom_margin[collidable] += GEOM_PADDING
        self.probe = mujoco.MjData(self.model)
        self.tcp = self.probe.site("tcp")
        self.low, self.high = env.command_low, env.command_high
        self.jac = np.zeros((3, self.model.nv))
        self.jac_rot = np.zeros_like(self.jac)

    def sync(self):
        self.probe.qpos[:] = self.env.data.qpos
        self.probe.mocap_pos[:] = self.env.data.mocap_pos
        self.probe.mocap_quat[:] = self.env.data.mocap_quat

    def clear_geometry(self):
        mujoco.mj_kinematics(self.model, self.probe)
        mujoco.mj_collision(self.model, self.probe)
        return self.probe.ncon == 0

    def in_bounds(self, q):
        return bool(np.all(q >= self.low) and np.all(q <= self.high))

    def valid(self, q):
        self.probe.qpos[self.env.q_idx] = q
        return self.in_bounds(q) and self.clear_geometry()

    def edge_valid(self, start, end):
        # Interpolation between two points inside a joint-limit box stays inside.
        return self.in_bounds(start) and self.measured_edge_valid(start, end)

    def measured_edge_valid(self, start, end):
        """Check the sweep from feedback (already validated) to a legal command."""
        return self.in_bounds(end) and self.collision_free_edge(start, end)

    def collision_free_edge(self, start, end):
        for q in edge_samples(start, end):
            self.probe.qpos[self.env.q_idx] = q
            if not self.clear_geometry():
                return False
        return True

    def departure_contacts(self, start, end, allowed_pairs):
        """Return the measured contact pairs if the sweep only releases them and ends clear."""
        if not self.in_bounds(end):
            return None
        geom_bodies = self.model.geom_bodyid
        start_pairs = None
        remaining_pairs = allowed_pairs
        for q in edge_samples(start, end):
            self.probe.qpos[self.env.q_idx] = q
            if self.clear_geometry():
                pairs = frozenset()
            else:
                pairs = frozenset(frozenset((geom_bodies[c.geom1], geom_bodies[c.geom2])) for c in self.probe.contact)
            if not pairs <= remaining_pairs:
                return None
            if start_pairs is None:
                start_pairs = pairs
            remaining_pairs = pairs
        return start_pairs if not remaining_pairs else None

    def tcp_at(self, q):
        self.probe.qpos[self.env.q_idx] = q
        mujoco.mj_kinematics(self.model, self.probe)
        return self.tcp.xpos.copy()

    def task_jacobian(self, with_rotation):
        """Jacobian at the most recent tcp_at() pose, in base axes."""
        mujoco.mj_comPos(self.model, self.probe)
        mujoco.mj_jacSite(self.model, self.probe, self.jac, self.jac_rot if with_rotation else None, self.tcp.id)
        jac = self.jac[:, self.env.v_idx]
        if with_rotation:
            jac = np.vstack((jac, ROTATION_WEIGHT * self.jac_rot[:, self.env.v_idx]))
        return jac

    def handoff_waypoints(self, path, goal, distance, rotation=None):
        """Trim the last validated edge, leaving the final Cartesian error to PolicyIK."""
        waypoints = list(path[1:]) or [path[0]]
        a, b = path[-2] if len(path) > 1 else path[0], path[-1]
        def outside(q):
            pos = self.tcp_at(q)
            return (np.linalg.norm(pos - goal) > distance
                    or (rotation is not None and ROTATION_WEIGHT * np.linalg.norm(
                        rotation_error(rotation, self.tcp.xmat.reshape(3, 3))) > distance))

        if outside(a):
            for _ in range(16):
                middle = (a + b) / 2
                if outside(middle):
                    a = middle
                else:
                    b = middle
            a = b
        waypoints[-1] = a
        return waypoints

    def goal_postures(self, start, xyz, rotation=None):
        # A position-only task has many IK branches. Try measured joints first,
        # then other postures if that branch is unreachable or in collision.
        seeds = [start, (self.low + self.high) / 2]
        seeds.extend(self.rng.uniform(self.low, self.high, (36, 6)))
        candidates = []
        for seed in seeds:
            q = seed.copy()
            for _ in range(100):
                delta = xyz - self.tcp_at(q)
                if rotation is not None:
                    angular = rotation_error(rotation, self.tcp.xmat.reshape(3, 3))
                    delta = np.r_[delta, ROTATION_WEIGHT * angular]
                if np.linalg.norm(delta) < .00012:
                    if self.valid(q) and all(np.linalg.norm(q - c) > .1 for c in candidates):
                        candidates.append(q)
                    break
                jac = self.task_jacobian(rotation is not None)
                dq = jac.T @ np.linalg.solve(jac @ jac.T + .015**2 * np.eye(len(delta)), delta)
                step = np.clip(q + dq / max(1., np.max(np.abs(dq)) / .18), self.low, self.high)
                if np.max(np.abs(step - q)) < 1e-7:
                    break
                q = step
            if len(candidates) >= 5 or (candidates and np.linalg.norm(candidates[0] - start) < .7):
                break
        def cost(q):
            # Leave the local controller room to correct in either direction.
            margin = np.minimum(q - self.low, self.high - q)
            return np.linalg.norm(q - start) + 8 * np.linalg.norm(np.maximum(.18 - margin, 0.))

        return sorted(candidates, key=cost)

    def path_to(self, start, postures):
        space = ob.RealVectorStateSpace(len(start))
        bounds = ob.RealVectorBounds(len(start))
        for i, (low, high) in enumerate(zip(self.low, self.high)):
            bounds.setLow(i, float(low))
            bounds.setHigh(i, float(high))
        space.setBounds(bounds)
        setup = og.SimpleSetup(space)

        def as_array(state):
            return np.array([state[i] for i in range(len(start))])

        def state_at(q):
            state = space.allocState()
            for i, angle in enumerate(q):
                state[i] = float(angle)
            return state

        setup.setStateValidityChecker(lambda state: self.valid(as_array(state)))
        si = setup.getSpaceInformation()
        si.setStateValidityCheckingResolution(EDGE_RESOLUTION / space.getMaximumExtent())
        planner = og.RRTConnect(si)
        planner.setRange(.35)
        setup.setPlanner(planner)
        setup.setStartState(state_at(start))
        # Start with the nearest branch. If it is disconnected, let the goal
        # tree use all the remaining verified IK branches in the same query.
        goals = ob.GoalStates(si)
        goals.addState(state_at(postures[0]))
        setup.setGoal(goals)
        setup.solve(.45)
        if not setup.haveExactSolutionPath() and len(postures) > 1:
            setup.clear()
            for q in postures[1:]:
                goals.addState(state_at(q))
            setup.solve(.9)
        if not setup.haveExactSolutionPath():
            return None
        raw = [as_array(s) for s in setup.getSolutionPath().getStates()]
        # Keep the farthest visible vertex at each turn. Recheck every chosen
        # edge at the same resolution, including endpoints, before execution.
        path = [raw[0]]
        i = 0
        while i < len(raw) - 1:
            j = len(raw) - 1
            while j > i and not self.edge_valid(raw[i], raw[j]):
                j -= 1
            if j == i:
                return None
            path.append(raw[j])
            i = j
        return path
