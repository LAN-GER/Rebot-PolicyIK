"""DM profile selection, serial takeover and bounded parking without hardware."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
from motorbridge import Mode

from rebot_policyik.sdk_shadow_plant import Plant
from rebot_policyik_sdk import MotionRejected, PolicyIK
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
            motor.send_pos_vel.assert_not_called()

    def test_pos_vel_setup_failure_aborts_before_enabling(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        arm._bus.channel = "dm-setup-" + uuid4().hex
        motors = [Mock() for _ in range(6)]
        for motor, pos in zip(motors, np.deg2rad([0., -12., -10., 0., 0., 0.])):
            state = SimpleNamespace(pos=pos, fault_code=0, status_code=0)
            motor.get_state.return_value = state
            motor.get_state_snapshot.return_value = SimpleNamespace(
                state=state, feedback_age_s=0., feedback_sequence=1)
        motors[2].write_register_f32.side_effect = OSError("register write failed")
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = motors
            with self.assertRaisesRegex(RuntimeError, "joint3: POS_VEL setup failed"):
                arm.start()
        for motor in motors:
            motor.enable.assert_not_called()
            motor.send_pos_vel.assert_not_called()
            motor.close.assert_called_once()

    def test_park_dwell_checks_configured_tolerance_around_home_target(self):
        from rebot_policyik_sdk.motion import JointSegment
        from rebot_policyik_sdk.servo_io import CONTROL_DT
        cfg = load_config("rebotarm_dm.yaml")
        target = np.deg2rad(cfg.home_deg)
        tol = np.deg2rad(cfg.home_tolerance_deg)
        segment = JointSegment(target, 0.1, target, home_tolerance=tol)
        outside = target.copy()
        outside[2] -= tol + np.deg2rad(0.1)
        for i in range(15):
            segment.advance(CONTROL_DT, i * CONTROL_DT, outside, np.zeros(6))
        self.assertFalse(segment.done)
        within = np.deg2rad([0.1, -1.39, -3.05, -2.13, 0.38, -0.01])
        for i in range(15, 30):
            segment.advance(CONTROL_DT, i * CONTROL_DT, within, np.zeros(6))
        self.assertTrue(segment.done)

    def test_pos_vel_packets_apply_each_drive_speed_cap(self):
        from time import monotonic
        from rebot_policyik_sdk.rs_bus import DMBus

        cfg = load_config("rebotarm_dm.yaml")
        bus = DMBus(cfg, pos_vel_speed=4.)
        bus.enabled = [Mock() for _ in cfg.joints]
        target = [0.1, -0.2, -0.3, 0.4, 0.5, 0.6]
        bus.send(target, [1.] * 6, monotonic())
        for motor, pos, cap in zip(bus.enabled, target, [4., 4., 4., 3., 3., 3.]):
            motor.send_pos_vel.assert_called_once_with(pos, cap)
            motor.send_mit.assert_not_called()

    def test_positive_j2_zero_feedback_keeps_position_targets_at_or_below_zero(self):
        cfg = load_config("rebotarm_dm.yaml")
        q = np.deg2rad([0., 0., -10., 0., 0., 0.])
        offset = np.zeros(6)
        plant = Plant(q, offset, cfg.rate, cfg)
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        arm._bus.channel = "dm-j2-zero-" + uuid4().hex
        j2 = plant.handles[1]
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver, patch.object(
            j2, "send_pos_vel", wraps=j2.send_pos_vel
        ) as send:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
            offset[1] = np.deg2rad(2.001)
            with self.assertRaisesRegex(ValueError, r"joint2 measured 2.00100 deg .*2.00000 deg"):
                arm.start()
            self.assertTrue(all(m.mode is None and not m.enabled for m in plant.handles))
            send.assert_not_called()

            offset[1] = np.deg2rad(1.71574)
            try:
                arm.start()
                self.assertGreater(arm.get_joint_positions()[1], 0.)
            finally:
                arm.end(home=False)
            self.assertEqual(send.call_args_list[0].args[0], 0.)
            self.assertTrue(all(packet.args[0] <= 0. for packet in send.call_args_list))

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
                self.assertEqual(arm.arm_control_mode, "posvel")
                for motor, joint in zip(plant.handles, cfg.joints):
                    self.assertEqual(motor.mode, Mode.POS_VEL)
                    pv = joint.pos_vel
                    self.assertEqual(motor.registers, {25: pv.vel_kp, 26: pv.vel_ki, 27: pv.pos_kp, 28: pv.pos_ki})
                with self.assertRaisesRegex(MotionRejected, "separate MIT session"):
                    arm.set_hand_guiding(True)
                with arm._changed:
                    expected, _ = joint_to_pose(arm.get_joint_positions(), config_path="rebotarm_dm.yaml")
                    np.testing.assert_allclose(arm.get_position(), expected, atol=1e-9)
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
