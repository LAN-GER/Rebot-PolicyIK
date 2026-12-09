"""Inspect example 9's MIT packets and shutdown with in-memory motors."""

from importlib.util import find_spec
from itertools import product
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pinocchio as pin
import yaml

from rebot_policyik_sdk import ControlFault, HomeHoldingError, MotionRejected, PolicyIK
from test_policyik_sdk import Motor


class RecordingMotor(Motor):
    def __init__(self, angle):
        super().__init__(angle)
        self.packets = []
        self.repeat = False
        self.previous_sequence = None

    def send_mit(self, pos, vel, kp, kd, tau):
        self.packets.append((pos, vel, kp, kd, tau))
        super().send_mit(pos, vel, kp, kd, tau)

    def get_state(self):
        return SimpleNamespace(pos=self.pos, fault_code=0, status_code=int(self.enabled))

    def get_state_snapshot(self):
        sample = super().get_state_snapshot()
        if self.repeat:
            sample.feedback_sequence = self.previous_sequence
        else:
            self.previous_sequence = sample.feedback_sequence
        return sample

    def request_feedback(self):
        self.sequence += 1


def wait_for(condition):
    deadline = monotonic() + 2
    while not condition():
        if monotonic() > deadline:
            raise AssertionError("Timed out waiting for a simulated MIT packet")
        sleep(.005)


class HandGuiding(unittest.TestCase):
    @unittest.skipUnless(find_spec("rebot_dynamics_id"), "requires the dynamics extra")
    def test_rs_dynamic_torque_matches_reference_controller(self):
        policy = PolicyIK(config_path="rebotarm_rs_dynamics.yaml")._policy
        q = np.array([.4, .8, .7, -.2, .1, -.3])
        ref = q + [.012, -.004, .002, .007, -.005, -.01]
        vel = np.array([.11, .2, -.12, -.06, .03, .16])
        acc = np.array([.3, -.5, -.1, .1, -.3, .05])
        # Output of the reference controller's full_dynamic_ripple at this state.
        expected = [.68298322, -1.74923062, 7.43794126, 1.83496452, .09938716, .30935510]
        np.testing.assert_allclose(policy.tracking_torque(q, ref, vel, acc), expected, atol=1e-8)
        policy.tracking.update_integral(q, ref, vel, .03)
        integral = np.array([200., 380., 340., 90., 28., 22.]) * (
            ref - q - np.sign(ref - q) * .00035) * .03
        np.testing.assert_allclose(policy.tracking_torque(q, ref, vel, acc), expected + integral, atol=1e-8)
        policy.tracking.update_integral(q, ref, np.zeros(6), .03)
        np.testing.assert_allclose(policy.tracking.integral, integral * np.exp(-.03))

    @unittest.skipUnless(find_spec("rebot_dynamics_id"), "requires the dynamics extra")
    @patch("rebot_policyik_sdk.rs_bus.Controller")
    def test_rs_tracking_sends_calibrated_hold_and_moving_velocity(self, driver):
        from rebot_policyik_sdk.actuator import RebotArm
        from rebot_policyik_sdk.controllers import RebotArmEndPose

        from rebot_policyik_sdk.hardware_config import config_path

        gains = dict(kp=[148., 177., 158., 58., 34., 29.], kd=[13., 21., 19., 3.4, 2.4, 2.7])
        with TemporaryDirectory() as tmp:
            selector = Path(tmp) / "tuned.yaml"
            selector.write_text(yaml.safe_dump(dict(hardware_yaml=str(config_path("rebotarm_rs_dynamics.yaml")),
                                                    tracking_gains=gains)))
            arm = RebotArm(selector)
        policy = arm.policy
        policy._bus.channel = f"rs-tracking-{uuid4().hex}"
        class TrackingMotor(RecordingMotor):
            def send_mit(self, pos, vel, kp, kd, tau):
                self.packets.append((pos, vel, kp, kd, tau))
                # This kinematic test motor follows the position channel.
                Motor.send_mit(self, pos, 0., kp, kd, tau)

        motors = [TrackingMotor(0.) for _ in range(6)]
        driver.return_value.add_robstride_motor.side_effect = motors
        control = RebotArmEndPose(arm)
        try:
            control.start()
            hold = np.asarray([m.packets[-1] for m in motors]).T
            np.testing.assert_allclose(hold[1], 0.)
            np.testing.assert_allclose(hold[2], gains["kp"])
            np.testing.assert_allclose(hold[3], gains["kd"])
            # At zero reference the hardware-specific term is offset + cosine amplitude.
            self.assertAlmostEqual(hold[4, 0] - policy.get_gravity_torques()[0],
                                   .022848623600859652 + .5577222357533433)
            xyz, rot, _ = policy._policy.fk(np.deg2rad([5., 5., 5., 0., 0., 0.]))
            self.assertTrue(control.move_to_ik(*xyz, *pin.rpy.matrixToRpy(rot)), control.last_error)
            self.assertTrue(any(abs(p[1]) > .01 for m in motors for p in m.packets))
            wait_for(lambda: all(m.packets[-1][1] == 0. for m in motors))
        finally:
            policy.end(home=False)

    def test_profiles_follow_measured_pose_and_restore_hold_and_parking(self):
        for name, dynamics in product(("rs", "dm"), (False, True)):
            with self.subTest(arm=name, dynamics=dynamics), patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
                if dynamics and find_spec("rebot_dynamics_id") is None:
                    self.skipTest("requires the dynamics extra")
                suffix = "_dynamics" if dynamics else ""
                arm = PolicyIK(config_path=f"rebotarm_{name}{suffix}.yaml", hand_guiding=name == "dm")
                config = arm.hardware_config
                q = np.deg2rad(config.home_deg) + np.deg2rad([1., 0., 0., .3, .4, .5])
                motors = [RecordingMotor(angle) for angle in q]
                arm._bus.channel = f"guide-{uuid4().hex}"
                if name == "rs":
                    driver.return_value.add_robstride_motor.side_effect = motors
                else:
                    driver.from_dm_serial.return_value.add_damiao_motor.side_effect = motors
                try:
                    arm.start()
                    arm.set_hand_guiding(True)
                    with self.assertRaises(MotionRejected):
                        arm.move_to_ik(*arm.get_position())
                    guide = config.gravity_compensation
                    wait_for(lambda: motors[0].packets[-1][2] == guide.kp)
                    self.assertTrue(any(guide.kp < packet[2] < config.joints[0].kp for packet in motors[0].packets))
                    with arm._changed:
                        motors[1].pos += np.deg2rad(.5)
                    wait_for(lambda: abs(motors[1].reference - q[1]) > .005)
                    with arm._changed:
                        pos, vel, kp, kd, tau = np.asarray([m.packets[-1] for m in motors]).T
                        np.testing.assert_allclose(pos, arm.get_joint_positions(), atol=1e-8)
                        np.testing.assert_allclose(vel, 0)
                        np.testing.assert_allclose(kp, guide.kp)
                        np.testing.assert_allclose(kd, guide.kd)
                        model = pin.buildModelFromUrdf(str(config.gravity_urdf if dynamics else config.urdf))
                        measured = pin.neutral(model)
                        measured[:6] = pos
                        expected = pin.computeGeneralizedGravity(model, model.createData(), measured)[:6]
                        np.testing.assert_allclose(tau, expected)
                        np.testing.assert_allclose(tau, arm.get_gravity_torques())
                        motors[0].repeat = True
                    wait_for(lambda: motors[0].packets[-1][2] == config.joints[0].kp)
                    with arm._changed:
                        motors[0].repeat = False
                        self.assertTrue(all(m.enabled and not m.disabled for m in motors))
                        self.assertIn("joint1", arm.pop_hold_notice())
                    wait_for(lambda: not arm._bus.repeated_joint)
                    # Only an explicit command enables following again after a hold.
                    arm.set_hand_guiding(True)
                    arm.set_hand_guiding(False)
                    arm.set_hand_guiding(True)
                    wait_for(lambda: motors[0].packets[-1][2] == guide.kp)
                    with patch.object(arm._geometry, "plan", side_effect=MotionRejected("blocked home path")):
                        with self.assertRaises(HomeHoldingError):
                            arm.end()
                    self.assertTrue(all(m.enabled and not m.disabled for m in motors))
                    self.assertEqual(motors[0].packets[-1][2], config.joints[0].kp)
                    arm.end()
                    self.assertTrue(arm.homed_and_disabled)
                    for m, joint in zip(motors, config.joints):
                        self.assertTrue(m.disabled)
                        self.assertEqual(m.packets[-1][2:4], (joint.kp, joint.kd))
                    np.testing.assert_allclose([m.reference for m in motors], np.deg2rad(config.home_deg))
                finally:
                    arm.end(home=False)

    @patch("rebot_policyik_sdk.rs_bus.Controller")
    def test_rs_guiding_across_ppo_limit_and_homing(self, driver):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", hand_guiding=True,
                       max_joint_speed=np.deg2rad(15), max_home_speed=np.deg2rad(15))
        q = np.deg2rad([0., 170.07351, 145., 0., 0., 0.])
        motors = [RecordingMotor(angle) for angle in q]
        driver.return_value.add_robstride_motor.side_effect = motors
        arm._bus.channel = f"guide-{uuid4().hex}"
        try:
            arm.start()
            arm.set_hand_guiding(True)
            wait_for(lambda: motors[1].packets[-1][2] == arm.hardware_config.gravity_compensation.kp)
            with arm._changed:
                self.assertAlmostEqual(motors[1].reference, q[1])
                motors[1].pos += np.deg2rad(.1)
            wait_for(lambda: motors[1].reference > q[1])
            arm.set_hand_guiding(False)
            self.assertGreater(arm.get_joint_positions()[1], np.deg2rad(170))
            with self.assertRaisesRegex(MotionRejected, "joint2"):
                arm.move_to_ik(*arm.get_position())
            self.assertFalse(any(m.disabled for m in motors))
            arm.end()
            self.assertTrue(arm.homed_and_disabled)
        finally:
            arm.end(home=False)

    @patch("rebot_policyik_sdk.rs_bus.Controller")
    def test_guided_hold_outside_model_rejects_automatic_home(self, driver):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", hand_guiding=True)
        q = np.deg2rad([0., 180., 165., 0., 0., 0.])
        motors = [RecordingMotor(angle) for angle in q]
        driver.return_value.add_robstride_motor.side_effect = motors
        arm._bus.channel = f"guide-{uuid4().hex}"
        try:
            arm.start()
            arm.set_hand_guiding(True)
            with self.assertRaisesRegex(HomeHoldingError, "outside homing limits"):
                arm.end()
            self.assertFalse(any(m.disabled for m in motors))
            np.testing.assert_allclose([m.reference for m in motors], q)
        finally:
            arm.end(home=False)

    def test_partial_send_error_holds_at_fresh_pose_or_disables_if_hold_send_fails(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent), patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
                arm = PolicyIK(config_path="rebotarm_rs.yaml")
                motors = [RecordingMotor(q) for q in np.deg2rad([1., 1.5, 1., -.7, .4, 1.7])]
                driver.return_value.add_robstride_motor.side_effect = motors
                arm._bus.channel = f"guide-{uuid4().hex}"
                arm.start()
                try:
                    arm.set_hand_guiding(True)
                    joint = motors[3]
                    send = joint.send_mit
                    dropped = []

                    def fail_during_send(*args):
                        if not dropped or persistent:
                            # Simulate operator displacement since the last controller sample.
                            if not dropped:
                                joint.pos += np.deg2rad(.1)
                                dropped.append(joint.pos)
                            raise OSError("J4 output interrupted")
                        send(*args)

                    with arm._changed, patch.object(joint, "send_mit", fail_during_send):
                        self.assertTrue(arm._changed.wait_for(lambda: arm._hold_reason or arm._fault, 1.))
                        if persistent:
                            self.assertIn("J4 output interrupted", arm._fault)
                        else:
                            self.assertIn("J4 output interrupted", arm.pop_hold_notice())
                            self.assertAlmostEqual(joint.reference, dropped[0])
                            self.assertIsNone(arm._guide_origin)
                            for m, profile in zip(motors, arm.hardware_config.joints):
                                self.assertEqual(m.packets[-1][2:4], (profile.kp, profile.kd))
                                self.assertFalse(m.disabled)
                    if persistent:
                        with self.assertRaisesRegex(ControlFault, "无法维持六轴保持"):
                            arm.end()
                        self.assertTrue(all(m.disabled for m in motors))
                    else:
                        count = joint.sequence
                        wait_for(lambda: joint.sequence > count + 5)
                        self.assertAlmostEqual(joint.reference, dropped[0])
                        self.assertIsNone(arm.pop_hold_notice())
                finally:
                    arm.end(home=False)

    def test_example_sets_effective_home_speed_to_fifteen_degrees_per_second(self):
        example = Path(__file__).resolve().parents[1] / "examples/9_gravity_compensation.py"
        main = run_path(str(example))["main"]
        with patch.dict(main.__globals__, run_console=lambda arm, _: np.rad2deg(arm._home_speed)):
            for name in ("dm", "rs"):
                self.assertAlmostEqual(main(["--config", f"rebotarm_{name}.yaml"]), 15.)

    def test_version_does_not_connect(self):
        example = Path(__file__).resolve().parents[1] / "examples/9_gravity_compensation.py"
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            with self.assertRaises(SystemExit) as exit_code:
                run_path(str(example))["main"](["--version"])
            self.assertEqual(exit_code.exception.code, 0)
            driver.assert_not_called()
            driver.from_dm_serial.assert_not_called()
