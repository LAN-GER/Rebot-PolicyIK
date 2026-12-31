"""RRT-Connect planning for the six arm hinges using the supplied collision geometry."""

from copy import copy

import mujoco
import numpy as np
from ompl import base as ob, geometric as og


EDGE_RESOLUTION = np.deg2rad(.5)
GEOM_PADDING = .00075  # metres per collision geom, in the planning model only
# Scale radians into metres when solving a combined position/orientation task.
ROTATION_WEIGHT = .10


def _dm_wrist_tangencies(model):
    """Identify only hulls tangent at the nominal DM wrist clearance."""
    if not model.names.startswith(b"B601-DM\0"):
        return frozenset()
    # At exact right angles, J5 rotates about link4's Y axis and J6 is
    # perpendicular to it. Thus every J6 vertex stays at least 40 mm minus
    # its radial distance beyond the J5 mounting plane, for *all* angles.
    try:
        wrist = [model.body(f"link{i}") for i in (4, 5, 6)]
    except KeyError:
        return frozenset()
    for parent, body, axis in zip(wrist[:-1], wrist[1:], ([-1, 0, 0], [0, 1, 0])):
        if body.parentid[0] != parent.id or body.jntnum[0] != 1:
            return frozenset()
        joint = model.joint(body.jntadr[0])
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, np.array(axis, dtype=float), np.pi / 2)
        if (joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE or joint.pos.any()
                or not np.array_equal(joint.axis, [0., 0., 1.])
                or min(np.linalg.norm(body.quat - quat), np.linalg.norm(body.quat + quat)) > 2e-6):
            return frozenset()

    def hulls(body):
        for g in np.flatnonzero((model.geom_bodyid == body.id) & (model.geom_contype != 0)):
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = model.geom_dataid[g]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            yield g, vertices @ rot.reshape(3, 3).T + model.geom_pos[g]

    # Reconstruct supports from the actual convex parts, without depending on
    # their split order. Other parts of link4 extend beyond this plane.
    link4, link5, link6 = wrist
    faces = [(g, v[:, 1].max()) for g, v in hulls(link4)]
    rims = [(g, np.linalg.norm(v[:, :2], axis=1).max()) for g, v in hulls(link6)]
    pairs = set()
    for a, face in faces:
        for b, radius in rims:
            gap = link5.pos[1] - face + link6.pos[2] - radius
            # Single-precision mesh vertices at this scale resolve a few nm.
            if abs(gap - 2 * GEOM_PADDING) <= 5e-9:
                pairs.update(((a, b), (b, a)))
    return frozenset(pairs)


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


def _interpolate_rotation(start_rot, rot_vec, u):
    """Geodesic SO(3) interpolation exp(u * rot_vec) @ start_rot."""
    total = float(np.linalg.norm(rot_vec))
    angle = total * float(u)
    if angle < 1e-12:
        return start_rot.copy()
    axis = rot_vec / total
    quat, mat = np.empty(4), np.empty(9)
    mujoco.mju_axisAngle2Quat(quat, axis, angle)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3) @ start_rot


class JointPlanner:
    def __init__(self, env, seed=0):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.model = copy(env.model)
        collidable = (self.model.geom_contype | self.model.geom_conaffinity) != 0
        self.model.geom_margin[collidable] += GEOM_PADDING
        self._wrist_tangencies = _dm_wrist_tangencies(self.model)
        # Keep the full search distance on both links. Reducing their geom
        # margins would also weaken checks against the floor and other links.
        self._pair_margins = {}
        try:
            margin = self.model.numeric("rs_link2_link5_margin").data[0]
        except KeyError:
            pass
        else:
            if not 0 < margin <= 2 * GEOM_PADDING:
                raise ValueError("Invalid RS Link2/Link5 collision margin")
            a, b = self.model.body("link2").id, self.model.body("link5").id
            self._pair_margins = {(a, b): margin, (b, a): margin}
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
        return self.probe.ncon == 0 or next(self.blocking_contacts(), None) is None

    def contact_margin(self, contact):
        """Effective minimum clearance for the two bodies, in metres."""
        bodies = self.model.geom_bodyid
        pair = (bodies[contact.geom1], bodies[contact.geom2])
        return self._pair_margins.get(pair, contact.includemargin)

    def blocking_contacts(self):
        """Use the same contacts for planning, servo guards and folded departures."""
        for c in self.probe.contact:
            if self._pair_margins and self.contact_margin(c) <= c.dist < c.includemargin:
                continue
            # Mesh rounding persists with exact right angles. Earlier DM
            # scenes also encoded pi/2 as 1.5708 (up to ~0.15 um at 40 mm).
            if (c.includemargin == 2 * GEOM_PADDING
                    and c.dist >= c.includemargin - 2e-7
                    and (c.geom1, c.geom2) in self._wrist_tangencies):
                continue
            yield c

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

    def collision_free_edge(self, start, end, *, checked=None):
        for q in edge_samples(start, end):
            if checked is not None:
                key = q.tobytes()
                if key in checked:
                    continue
            self.probe.qpos[self.env.q_idx] = q
            if not self.clear_geometry():
                return False
            if checked is not None:
                checked.add(key)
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
                pairs = frozenset(frozenset((geom_bodies[c.geom1], geom_bodies[c.geom2]))
                                  for c in self.blocking_contacts())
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

    def _task_residual(self, q, xyz, rotation):
        delta = xyz - self.tcp_at(q)
        if rotation is not None:
            angular = rotation_error(rotation, self.tcp.xmat.reshape(3, 3))
            delta = np.r_[delta, ROTATION_WEIGHT * angular]
        return delta

    def solve_ik(self, seed, xyz, rotation=None, *, max_iters=100, tol=0.00012):
        """Active-set damped least-squares IK with adaptive LM damping and backtracking."""
        with_rotation = rotation is not None
        sig_floor = 0.03 if with_rotation else 0.06
        q = np.clip(np.asarray(seed, dtype=float), self.low, self.high)
        delta = self._task_residual(q, xyz, rotation)
        err = float(np.linalg.norm(delta))
        lam = 0.015
        eye = np.eye(len(delta))
        probe_synced = True
        for _ in range(max_iters):
            if err < tol:
                return q
            if not probe_synced:
                self.tcp_at(q)
            jac = self.task_jacobian(with_rotation)
            sigma_min = float(np.linalg.svd(jac, compute_uv=False)[-1])
            lam_eff = max(lam, 0.04 * max(0., 1. - sigma_min / sig_floor))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (lam_eff * lam_eff) * eye, delta)
            # Active-set projection: freeze joints pushing into hard limits and re-solve
            # in the free subspace so remaining joints compensate directly.
            active = ((q <= self.low + 1e-6) & (dq < 0.)) | ((q >= self.high - 1e-6) & (dq > 0.))
            if np.any(active) and not np.all(active):
                jac_free = jac.copy()
                jac_free[:, active] = 0.
                dq = jac_free.T @ np.linalg.solve(jac_free @ jac_free.T + (lam_eff * lam_eff) * eye, delta)
            max_abs = float(np.max(np.abs(dq)))
            if max_abs < 1e-9:
                break
            if max_abs > 0.25:
                dq = dq * (0.25 / max_abs)
            accepted = False
            for alpha in (1.0, 0.5, 0.25, 0.125):
                cand = np.clip(q + alpha * dq, self.low, self.high)
                if float(np.max(np.abs(cand - q))) < 1e-8:
                    continue
                cand_delta = self._task_residual(cand, xyz, rotation)
                cand_err = float(np.linalg.norm(cand_delta))
                if cand_err < err - 1e-9:
                    q, delta, err = cand, cand_delta, cand_err
                    lam = max(1e-4, lam * 0.6)
                    probe_synced = True
                    accepted = True
                    break
            if not accepted:
                probe_synced = False
                lam *= 2.5
                if lam > 0.5:
                    break
        return q if err < tol else None

    def goal_postures(self, start, xyz, rotation=None):
        # A position-only task has many IK branches. Try measured joints first,
        # then other postures if that branch is unreachable or in collision.
        with_rotation = rotation is not None
        sig_ref = 0.03 if with_rotation else 0.08
        seeds = [start, (self.low + self.high) / 2]
        seeds.extend(self.rng.uniform(self.low, self.high, (36, 6)))
        candidates = []
        sigmas = []
        for seed in seeds:
            q = self.solve_ik(seed, xyz, rotation)
            if q is not None and self.valid(q) and all(np.linalg.norm(q - c) > .1 for c in candidates):
                self.tcp_at(q)
                jac = self.task_jacobian(with_rotation)
                sigma_min = float(np.linalg.svd(jac, compute_uv=False)[-1])
                candidates.append(q)
                sigmas.append(sigma_min)
                if len(candidates) >= 5:
                    break
                if len(candidates) == 1:
                    dist0 = float(np.linalg.norm(candidates[0] - start))
                    if dist0 < .35 or (dist0 < .7 and sigma_min >= .5 * sig_ref):
                        break

        def cost(item):
            q, sigma_min = item
            # Leave the local controller room to correct in either direction and avoid
            # ill-conditioned / near-singular branches when a better-conditioned one exists.
            margin = np.minimum(q - self.low, self.high - q)
            sing = max(0., (sig_ref - sigma_min) / sig_ref)
            return (float(np.linalg.norm(q - start))
                    + 8. * float(np.linalg.norm(np.maximum(.18 - margin, 0.)))
                    + 1.5 * sing * sing)

        return [q for q, _ in sorted(zip(candidates, sigmas), key=cost)]

    def linear_pose_trajectory(self, start, goal_xyz, goal_rotation=None, *,
                               step_m=0.005, step_rad=np.deg2rad(2.0),
                               max_joint_step=np.deg2rad(25.0)):
        """Build a collision-verified joint knot sequence along a straight SE(3) path."""
        q_prev = np.asarray(start, dtype=float).copy()
        start_xyz = self.tcp_at(q_prev)
        start_rot = self.tcp.xmat.reshape(3, 3).copy()
        target_rot = start_rot if goal_rotation is None else np.asarray(goal_rotation, dtype=float)
        goal_xyz = np.asarray(goal_xyz, dtype=float)
        dist = float(np.linalg.norm(goal_xyz - start_xyz))
        rot_vec = rotation_error(target_rot, start_rot)
        angle = float(np.linalg.norm(rot_vec))
        steps = max(1, int(np.ceil(max(dist / step_m, angle / step_rad))))
        knots = [q_prev]
        for i in range(1, steps + 1):
            u = i / steps
            xyz_i = start_xyz + u * (goal_xyz - start_xyz)
            rot_i = _interpolate_rotation(start_rot, rot_vec, u)
            # Tight knot tolerance (1e-7) eliminates knot-to-knot IK stopping noise that
            # CubicSpline would otherwise differentiate into 10-15 Hz acceleration/RNEA jitter.
            q_i = self.solve_ik(q_prev, xyz_i, rot_i, max_iters=60, tol=1e-7)
            if q_i is None:
                q_i = self.solve_ik(q_prev, xyz_i, rot_i, max_iters=60, tol=0.00012)
            if q_i is None:
                return None, target_rot, f"Cartesian linear IK failed at {100. * u:.0f}% ({i}/{steps})"
            if float(np.max(np.abs(q_i - q_prev))) > max_joint_step:
                return None, target_rot, f"Cartesian linear path hit a branch flip or singularity at {100. * u:.0f}% ({i}/{steps})"
            if not self.valid(q_i) or not self.edge_valid(q_prev, q_i):
                return None, target_rot, f"Cartesian linear path violates joint limits or collision model at {100. * u:.0f}% ({i}/{steps})"
            knots.append(q_i)
            q_prev = q_i
        return np.asarray(knots, dtype=float), target_rot, None

    def path_to(self, start, postures):
        if not postures:
            return None
        # Fast path: when the preferred IK branch is directly reachable along a
        # collision-free straight joint segment, skip OMPL RRT-Connect entirely.
        if self.edge_valid(start, postures[0]):
            return [start.copy(), postures[0].copy()]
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
