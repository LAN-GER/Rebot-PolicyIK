"""Seeed's official XYZ-only solve and the adapter to the shared MuJoCo servos."""

from pathlib import Path

import numpy as np
import pinocchio as pin
from kinematics import get_arm_joint_count, pad_q_for_model, pos_rot_to_se3, solve_ik

from .servo_io import reference_step_limit


class SeeedPositionIK:
    def __init__(self, urdf):
        self.model = pin.buildModelFromUrdf(str(Path(urdf)))
        self.data = self.model.createData()
        self.frame = self.model.getFrameId("gripper_end")
        self.count = get_arm_joint_count(self.model, self.frame)
        if self.count != 6 or list(self.model.names[1:7]) != [f"joint{i}" for i in range(1, 7)]:
            raise ValueError("Expected the B601-RS six-axis chain to gripper_end")

    def align_limits(self, environments):
        env = environments[0]
        low = np.maximum(env.low, self.model.lowerPositionLimit[:self.count])
        high = np.minimum(env.high, self.model.upperPositionLimit[:self.count])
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
        q = pad_q_for_model(self.model, env.data.qpos[env.q_idx], self.count)
        pin.framesForwardKinematics(self.model, self.data, q)
        if np.linalg.norm(self.data.oMf[self.frame].translation - env.tcp.xpos) > 1e-5:
            raise ValueError("Seeed gripper_end and MuJoCo TCP disagree at the starting pose")
        return solve_ik(self.model, self.data, self.frame, pos_rot_to_se3(env.goal),
                        q, controlled_joints=self.count, position_only=True)

    @staticmethod
    def action(env, result):
        # The official MeshCat example directly displays result.q. Here both arms
        # move through the same limited 30 Hz reference interface and PD servos.
        return np.clip((result.q - env.reference) / reference_step_limit(env.error), -1., 1.)
