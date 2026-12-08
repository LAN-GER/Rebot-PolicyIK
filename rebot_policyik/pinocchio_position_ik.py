"""Local implementation of Seeed's XYZ-only comparison baseline and the adapter to the shared MuJoCo servos."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pinocchio as pin

from .servo_io import reference_step_limit


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    error: float
    iterations: int


class PinocchioPositionIK:
    def __init__(self, urdf, frame="gripper_end"):
        self.model = pin.buildModelFromUrdf(str(Path(urdf)))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId(frame)
        self.count = 6
        chain = []
        if self.frame < self.model.nframes:
            jid = self.model.frames[self.frame].parentJoint
            while jid:
                chain.append(self.model.names[jid])
                jid = self.model.parents[jid]
        names = [f"joint{i}" for i in range(1, 7)]
        if chain[::-1] != names or list(self.model.names[1:7]) != names:
            raise ValueError(f"Expected the six-axis chain to {frame}")
        if any(j.nq != 1 or j.nv != 1 for j in self.model.joints[1:]):
            raise ValueError("The comparison baseline requires scalar joints")

    def align_limits(self, environments):
        env = environments[0]
        low = np.maximum(env.command_low, self.model.lowerPositionLimit[:self.count])
        high = np.minimum(env.command_high, self.model.upperPositionLimit[:self.count])
        if np.any(low >= high):
            raise ValueError("No common joint range for the Seeed and MuJoCo models")
        self.model.lowerPositionLimit[:self.count] = low
        self.model.upperPositionLimit[:self.count] = high
        for env in environments:
            if np.any((env.start < low) | (env.start > high)):
                raise ValueError("Starting pose lies outside the shared joint ranges")
            env.command_low, env.command_high = low, high
            for i in range(self.count):
                env.model.joint(f"joint{i+1}").range[:] = (low[i], high[i])

    def solve(self, env):
        q = np.zeros(self.model.nq)
        q[:self.count] = env.data.qpos[env.q_idx]
        pin.framesForwardKinematics(self.model, self.data, q)
        if np.linalg.norm(self.data.oMf[self.frame].translation - env.tcp.xpos) > 1e-5:
            raise ValueError("Seeed end-effector and MuJoCo TCP disagree at the starting pose")
        return self.solve_position(q, env.goal)

    def solve_position(self, q, goal):
        """Local-frame damped least squares, following Seeed revision 131dcf2."""
        model, data = self.model, self.data
        lower, upper = model.lowerPositionLimit, model.upperPositionLimit

        def residual(at):
            pin.framesForwardKinematics(model, data, at)
            pose = data.oMf[self.frame]
            return pose.rotation.T @ (goal - pose.translation)

        error = residual(q)
        norm = float(np.linalg.norm(error))
        for iteration in range(1000):
            if norm < 1e-4:
                return IKResult(q[:self.count], True, norm, iteration)
            pin.computeJointJacobians(model, data, q)
            jac = pin.getFrameJacobian(model, data, self.frame, pin.LOCAL)[:3]
            reg = np.eye(3) * (1e-6 * max(1., 10 * norm))
            free = np.ones(model.nv, dtype=bool)
            step = np.zeros(model.nv)
            while free.any():
                active = jac[:, free]
                step[free] = (0.5 * active.T) @ np.linalg.solve(active @ active.T + reg, error)
                blocked = free & (((q <= lower + 1e-10) & (step < 0))
                                  | ((q >= upper - 1e-10) & (step > 0)))
                if not blocked.any():
                    break
                free[blocked] = False
                step[blocked] = 0.
            if np.linalg.norm(step) < 1e-12:
                return IKResult(q[:self.count], False, norm, iteration)
            for damping_step in range(8):
                candidate = np.clip(pin.integrate(model, q, step * 0.5**damping_step), lower, upper)
                proposed = residual(candidate)
                distance = float(np.linalg.norm(proposed))
                if distance < norm:
                    q, error, norm = candidate, proposed, distance
                    break
            else:
                return IKResult(q[:self.count], False, norm, iteration + 1)
        return IKResult(q[:self.count], norm < 1e-4, norm, 1000)

    @staticmethod
    def action(env, result):
        # The official MeshCat example directly displays result.q. Here both arms
        # move through the same limited 30 Hz reference interface and PD servos.
        return np.clip((result.q - env.reference) / reference_step_limit(env.error), -1., 1.)
