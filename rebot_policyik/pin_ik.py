"""Pinocchio translation-only DLS controller used in the RS benchmarks."""

import numpy as np
import pinocchio as pin

from .env import CONTROL_DT


class PinPositionIK:
    def __init__(self, urdf):
        self.model = pin.buildModelFromUrdf(str(urdf))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId("gripper_end")
        assert self.frame < self.model.nframes
        arm = [self.model.joints[self.model.getJointId(f"joint{i}")] for i in range(1, 7)]
        self.q_indices = [j.idx_q for j in arm]
        self.v_indices = [j.idx_v for j in arm]
        self.q = pin.neutral(self.model)
        self.regularizer = 0.02**2 * np.eye(3)

    def jacobian(self, env):
        self.q[self.q_indices] = env.data.qpos[env.q_idx]
        J = pin.computeFrameJacobian(self.model, self.data, self.q, self.frame, pin.LOCAL_WORLD_ALIGNED)
        return J[:3, self.v_indices]

    def action(self, env, kp=0.35, kd=1.5):
        J = self.jacobian(env)
        dp = (kp * (env.goal - env.tcp.xpos)
              - kd * CONTROL_DT * (J @ env.data.qvel[env.v_idx]))
        dq = J.T @ np.linalg.solve(J @ J.T + self.regularizer, dp)
        # Express the reference increment in the shared normalized action interface.
        cap = 0.0625 * (0.05 + 0.95 * np.clip((env.error - 0.001) / 0.049, 0, 1))
        return dq / max(cap, np.max(np.abs(dq)))
