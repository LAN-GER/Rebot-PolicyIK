"""Conservative position-only workspace exclusion for the simulated B601-RS."""

import mujoco
import numpy as np


def workspace_excludes(env, goal, tolerance, *, max_cells=4096):
    """True only when every allowed joint configuration misses the target ball.

    J1 is relaxed to a full revolution. For the remaining hinges we bound FK
    over joint-angle boxes. Unresolved boxes (including budget exhaustion)
    leave the target available for the controller.
    """
    goal = np.asarray(goal, dtype=float)
    if np.linalg.norm(env.tcp.xpos - goal) <= tolerance:
        return False
    model = env.model
    probe = mujoco.MjData(model)
    probe.qpos[:] = env.data.qpos
    mujoco.mj_kinematics(model, probe)
    joints = [model.joint(f"joint{i}").id for i in range(1, 7)]
    tcp = probe.site("tcp").xpos
    origin = probe.xanchor[joints[0]].copy()
    axis = probe.xaxis[joints[0]].copy()
    delta = goal - origin
    goal_height = delta @ axis
    goal_radius = np.linalg.norm(delta - goal_height * axis)

    center = (env.command_low + env.command_high) / 2
    half = (env.command_high - env.command_low) / 2
    half[0] = 0.  # The cylindrical distance already minimizes over all J1 angles.
    pending = [(center, half)]
    for _ in range(max_cells):
        if not pending:
            return True
        center, half = pending.pop()
        probe.qpos[env.q_idx] = center
        mujoco.mj_kinematics(model, probe)
        delta = tcp - origin
        height = delta @ axis
        radius = np.linalg.norm(delta - height * axis)
        distance = np.hypot(height - goal_height, radius - goal_radius)
        if distance <= tolerance:
            return False

        # Rotate proximal to distal from the box centre. Each earlier rotation
        # rigidly carries the entire downstream chain, preserving its lever arms.
        # The sum of the individual chord lengths bounds total TCP displacement.
        offsets = tcp - probe.xanchor[joints]
        axes = probe.xaxis[joints]
        radial = offsets - (offsets * axes).sum(axis=1)[:, None] * axes
        chords = 2 * np.linalg.norm(radial, axis=1) * np.sin(np.minimum(half, np.pi) / 2)
        if distance - chords.sum() > tolerance + 1e-9:
            continue
        joint = int(chords.argmax())
        half = half.copy()
        half[joint] /= 2
        lower, upper = center.copy(), center.copy()
        lower[joint] -= half[joint]
        upper[joint] += half[joint]
        pending.extend(((lower, half), (upper, half)))
    return not pending
