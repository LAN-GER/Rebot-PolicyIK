"""Run the public hardware API in a six-motor MuJoCo loop. Requires mujoco 3.8.1."""

from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from rebot_policyik_sdk import PolicyIK
from test_policyik_sdk import Motor


@unittest.skipUnless(find_spec("mujoco"), "optional MuJoCo dynamics test")
class SimulatedArrival(unittest.TestCase):
    def test_pose_settles_at_higher_stage_speeds_then_homes(self):
        import pinocchio as pin
        from rebot_policyik.sdk_shadow_plant import Plant

        arm = PolicyIK(config_path="rebotarm_rs.yaml", max_joint_speed=np.deg2rad(20), max_fine_speed=np.deg2rad(15),
                       max_home_speed=np.deg2rad(15))
        arm._policy.tracking.ripple_scale = 0.  # Ideal MuJoCo plant has no physical magnetic cogging.
        arm._bus.channel = f"mujoco-{uuid4().hex}"
        plant = Plant(np.zeros(6), np.zeros(6), arm._bus.rate)
        xyz, rotation, _ = arm._policy.fk(np.deg2rad([25., 12., 8., -5., 4., 2.]))
        at_disable = []
        for motor in plant.handles:
            motor.disable = lambda: at_disable.append(plant.data.qpos[plant.idx].copy())
        with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
            bus.return_value.add_robstride_motor.side_effect = lambda i, host, model: plant.handles[i - 1]
            try:
                with arm:
                    self.assertTrue(arm.move_to_pose(*xyz, *pin.rpy.matrixToRpy(rotation), timeout=12.))
                    pose = arm.get_pose()
                    self.assertLessEqual(np.linalg.norm(xyz - pose[:3]), .001)
                    self.assertLessEqual(np.linalg.norm(pin.log3(rotation @ pin.rpy.rpyToMatrix(*pose[3:]).T)),
                                         np.deg2rad(1.))
            finally:
                arm.end(home=False)
        self.assertEqual(len(at_disable), 6)
        self.assertLessEqual(np.max(np.abs(at_disable)), .01)

    def test_sequential_xyz(self):
        self.run_targets([0, 80, 75, 0, 0, 0], np.zeros(6),
                         [[.002, -.003, .005], [-.003, .002, .001]], 10.)

    def test_five_mm_from_noisy_zero(self):
        self.run_targets([1.28906, 0, 0, -.03955, -.02637, 8.88354],
                         np.deg2rad([0, -.02442, -.00732, 0, 0, 0]), [[0, 0, .005]], 4.)

    def run_targets(self, start_deg, encoder_offset, offsets, timeout):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "models/rs/reach.xml"))
        data = mujoco.MjData(model)
        model.opt.timestep = .002
        ids = [model.actuator(f"joint{i}_servo").id for i in range(1, 7)]
        model.actuator_ctrllimited[ids] = False
        start = np.deg2rad(start_deg)
        for i, angle in enumerate(start, 1):
            data.joint(f"joint{i}").qpos[0] = angle
        for joint in ("joint7", "joint_left", "joint_right"):
            data.joint(joint).qpos[0] = .02
        data.actuator("joint7_servo").ctrl[0] = .02
        mujoco.mj_forward(model, data)

        class SimMotor(Motor):
            def __init__(self, i):
                super().__init__(start[i] + encoder_offset[i])
                self.i = i

            def send_mit(self, pos, vel, kp, kd, tau):
                assert self.enabled
                self.sequence += 1
                index = ids[self.i]
                model.actuator_gainprm[index, 0] = kp
                model.actuator_biasprm[index, 1:3] = (-kp, -kd)
                if self.i in (1, 2) and pos < 0:
                    raise AssertionError("Negative J2/J3 MIT position target")
                data.ctrl[index] = pos - encoder_offset[self.i] + (tau + kd * vel) / kp
                if self.i == 5:
                    for _ in range(substeps):
                        mujoco.mj_step(model, data)
                    mujoco.mj_forward(model, data)
                    if data.ncon:
                        raise RuntimeError("Contact in MuJoCo")
                    for i, motor in enumerate(motors, 1):
                        motor.pos = data.joint(f"joint{i}").qpos[0] + encoder_offset[i-1]

        motors = [SimMotor(i) for i in range(6)]
        with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
            bus.return_value.add_robstride_motor.side_effect = lambda i, host, model: motors[i - 1]
            controller = PolicyIK(config_path="rebotarm_rs.yaml")
            controller._policy.tracking.ripple_scale = 0.  # Ideal MuJoCo plant has no physical magnetic cogging.
            substeps = max(1, round(1. / (controller._bus.rate * model.opt.timestep)))
            controller._bus.channel = f"mujoco-{uuid4().hex}"
            try:
                with controller as arm:
                    origin = np.array(arm.get_position())
                    for offset in offsets:
                        goal = origin + offset
                        self.assertTrue(arm.move_to_ik(*goal, tolerance=.001, timeout=timeout))
                        error = np.linalg.norm(np.asarray(arm.get_position()) - goal)
                        self.assertLessEqual(error, .001)
                        print(f"MuJoCo offset {np.round(np.array(offset)*1000)} mm, TCP error {error*1000:.3f} mm")
            finally:
                controller.end(home=False)
            self.assertTrue(all(m.disabled for m in motors))
            peak_deg = max(abs(np.rad2deg(m.pos)) for m in motors)
            self.assertLessEqual(peak_deg, .5)
            print(f"MuJoCo max joint error at disable {peak_deg:.3f} deg")
