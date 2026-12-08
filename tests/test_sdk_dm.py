"""DM profile selection, serial takeover and bounded parking without hardware."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from rebot_policyik.sdk_shadow_plant import Plant
from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.kinematics import joint_to_pose


class DMHardware(unittest.TestCase):
    def test_cross_arm_actor_rejected_before_connect(self):
        with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
            for source, target in (("rs", "dm"), ("dm", "rs")):
                profile = load_config(f"rebotarm_{source}.yaml")
                with self.assertRaisesRegex(ValueError, "training metadata"):
                    PolicyIK(actor_path=profile.actor, config_path=f"rebotarm_{target}.yaml")
            bus.assert_not_called()
            bus.from_dm_serial.assert_not_called()

    def test_stale_serial_reply_aborts_before_mode_or_enable(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        arm._bus.channel = "dm-stale-" + uuid4().hex
        motors = [Mock() for _ in range(6)]
        for motor in motors:
            motor.get_state.return_value = SimpleNamespace(fault_code=0)
            motor.get_state_snapshot.return_value = SimpleNamespace(feedback_age_s=1.)
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = motors
            with self.assertRaisesRegex(RuntimeError, "no fresh six-axis DM"):
                arm.start()
        for motor in motors:
            motor.request_feedback.assert_called_once()
            motor.ensure_mode.assert_not_called()
            motor.enable.assert_not_called()
            motor.send_mit.assert_not_called()

    def test_park_dwell_requires_absolute_two_degree_envelope(self):
        from rebot_policyik_sdk.motion import JointSegment
        from rebot_policyik_sdk.servo_io import CONTROL_DT
        target = np.deg2rad(load_config("rebotarm_dm.yaml").home_deg)
        segment = JointSegment(target, 0.1, target)
        outside = target.copy()
        outside[1] = np.deg2rad(-2.5)
        for i in range(15):
            segment.advance(CONTROL_DT, i * CONTROL_DT, outside, np.zeros(6))
        self.assertFalse(segment.done)
        for i in range(15, 30):
            segment.advance(CONTROL_DT, i * CONTROL_DT, target, np.zeros(6))
        self.assertTrue(segment.done)

    def test_six_axis_serial_move_and_park(self):
        cfg = load_config("rebotarm_dm.yaml")
        arm = PolicyIK(config_path="rebotarm_dm.yaml", max_joint_speed=np.deg2rad(20),
                       max_home_speed=np.deg2rad(15))
        arm._bus.channel = "dm-memory-" + uuid4().hex
        q = np.deg2rad([0, -12, -10, 0, 0, 0])
        plant = Plant(q, np.zeros(6), cfg.rate, cfg)
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            serial = driver.from_dm_serial.return_value
            serial.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i-1]
            try:
                arm.start()
                driver.from_dm_serial.assert_called_once_with(arm._bus.channel, 921600)
                self.assertEqual(serial.add_damiao_motor.call_count, 6)
                driver.assert_not_called()
                expected, _ = joint_to_pose(q, config_path="rebotarm_dm.yaml")
                np.testing.assert_allclose(arm.get_position(), expected, atol=.001)
                target = expected + [0., 0., .005]
                self.assertTrue(arm.move_to_ik(*target, timeout=6.))
                self.assertLess(np.linalg.norm(np.asarray(arm.get_position()) - target), .001)
                arm.end()
                self.assertTrue(arm.homed_and_disabled)
                np.testing.assert_allclose(plant.references, np.deg2rad(cfg.home_deg), atol=1e-12)
                self.assertLessEqual(np.max(np.abs(plant.data.qpos[plant.idx])), np.deg2rad(2.))
                self.assertTrue(all(not m.enabled for m in plant.handles))
            finally:
                arm.end(home=False)
