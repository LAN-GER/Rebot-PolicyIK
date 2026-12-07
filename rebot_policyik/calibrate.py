"""Fit local motion and servo response from simulated perturbations, offline."""

import mujoco
import numpy as np
import torch

from .env import CONTROL_DT, CONTROL_SUBSTEPS, DEFAULT_START_DEG, GRIPPER_OPENING, ReachEnv


def _features(angles):
    a, b = np.triu_indices(5)
    return np.column_stack((np.ones(len(angles)), angles, angles[:, a] * angles[:, b]))


def _postures(center, spread_deg, count, seed):
    offsets = np.random.default_rng(seed).uniform(-1, 1, (count, 6))
    return center + offsets * np.deg2rad(spread_deg)


def _motion_fit(env, center):
    postures = _postures(center, [48, 37, 44, 35, 42, 20], 4096, 91603)
    step = 0.002  # radians
    displacements = np.empty((len(postures), 3, 6))
    for i, q in enumerate(postures):
        for j, index in enumerate(env.q_idx):
            env.data.qpos[env.q_idx] = q
            env.data.qpos[index] += step
            mujoco.mj_kinematics(env.model, env.data)
            plus = env.tcp.xpos.copy()
            env.data.qpos[index] -= 2 * step
            mujoco.mj_kinematics(env.model, env.data)
            displacements[i, :, j] = (plus - env.tcp.xpos) / (2 * step)
    gram = displacements @ displacements.transpose(0, 2, 1)
    maps = np.linalg.solve(gram + 0.015**2 * np.eye(3), displacements).transpose(0, 2, 1)
    return np.linalg.lstsq(_features((postures - center)[:, :5]), maps.reshape(-1, 18), rcond=None)[0]


def _velocity_after_step(env, q, velocity, increment):
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[env.q_idx] = q
    for name in ("joint7", "joint_left", "joint_right"):
        env.data.joint(name).qpos[0] = GRIPPER_OPENING
    env.data.actuator("joint7_servo").ctrl[0] = GRIPPER_OPENING
    env.data.qvel[env.v_idx] = velocity
    env.data.ctrl[env.servos] = q + increment
    mujoco.mj_forward(env.model, env.data)
    mujoco.mj_step(env.model, env.data, nstep=CONTROL_SUBSTEPS)
    return env.data.qvel[env.v_idx[:5]].copy(), bool(env.data.ncon)


def _response_fit(env, center):
    postures = _postures(center, [40, 30, 34, 30, 35, 20], 480, 91605)
    zero = np.zeros(6)
    samples, maps = [], []
    for q in postures:
        if _velocity_after_step(env, q, zero, zero)[1]:
            continue
        inputs, velocities = [], []
        for axis in np.eye(6)[:5]:
            up = _velocity_after_step(env, q, zero, 0.012 * axis)
            down = _velocity_after_step(env, q, zero, -0.012 * axis)
            fast = _velocity_after_step(env, q, 0.12 * axis, zero)
            slow = _velocity_after_step(env, q, -0.12 * axis, zero)
            if any(sample[1] for sample in (up, down, fast, slow)):
                break
            inputs.append((up[0] - down[0]) / 0.024)
            velocities.append((fast[0] - slow[0]) / 0.24)
        if len(inputs) != 5:
            continue
        response = np.asarray(inputs).T
        if np.linalg.cond(response) > 30:
            continue
        rhs = np.column_stack((np.eye(5), np.asarray(velocities).T))
        maps.append(np.linalg.solve(response, rhs).ravel())
        samples.append(q)
    features = _features((np.asarray(samples) - center)[:, :5])
    coefficients, _, rank, _ = np.linalg.lstsq(features, maps, rcond=None)
    if rank != features.shape[1]:
        raise RuntimeError("Insufficient contact-free calibration samples")
    return coefficients


def calibrate(servo):
    env = ReachEnv()
    try:
        env.reset(seed=0)
        if not np.isclose(CONTROL_DT, env.model.opt.timestep * CONTROL_SUBSTEPS):
            raise ValueError("Servo calibration needs a matching control period")
        center = np.deg2rad(DEFAULT_START_DEG)
        coeff = np.column_stack((_motion_fit(env, center), _response_fit(env, center)))
        scale = (env.high[:5] - env.low[:5]) / 2
        offset = (env.high[:5] + env.low[:5]) / 2 - center[:5]
        for buffer, array in ((servo.coefficients, coeff), (servo.angle_scale, scale),
                              (servo.angle_offset, offset)):
            buffer.copy_(torch.as_tensor(array, dtype=buffer.dtype, device=buffer.device))
    finally:
        env.close()
