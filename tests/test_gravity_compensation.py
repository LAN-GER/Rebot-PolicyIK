"""Inspect example 9's MIT packets and shutdown with in-memory motors."""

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

    def send_mit(self, pos, vel, kp, kd, tau):
        self.packets.append((pos, vel, kp, kd, tau))
        super().send_mit(pos, vel, kp, kd, tau)

    def get_state(self):
        return SimpleNamespace(pos=self.pos, fault_code=0, status_code=int(self.enabled))

    def get_state_snapshot(self):
        return super().get_state_snapshot()

    def request_feedback(self):
        self.sequence += 1


def wait_for(condition):
    deadline = monotonic() + 2
    while not condition():
        if monotonic() > deadline:
            raise AssertionError("Timed out waiting for a simulated MIT packet")
        sleep(.005)


class Feedforward(unittest.TestCase):
    def test_both_arms_use_calibrated_gravity_and_reference_dynamics(self):
        for name, sign in (("rs", 1), ("dm", -1)):
            with self.subTest(arm=name):
                policy = PolicyIK(config_path=f"rebotarm_{name}.yaml")._policy
                model = pin.buildModelFromUrdf(str(policy.config.gravity_urdf))
                data = model.createData()
                ref = sign * np.array([.4, .8, .7, -.2, .1, -.3])
                q = ref + [.012, -.004, .002, .007, -.005, -.01]
                vel = np.array([.11, .2, -.12, -.06, .03, .16])
                acc = np.array([.3, -.5, -.1, .1, -.3, .05])
                # Independently assemble M(q_ref) a_ref + C(q_ref, v_ref) v_ref.
                motion = pin.crba(model, data, ref) @ acc
                motion += pin.computeCoriolisMatrix(model, data, ref, vel) @ vel
                for posture in (ref, q):
                    gravity = pin.computeGeneralizedGravity(model, data, posture).copy()
                    np.testing.assert_allclose(policy.gravity(posture), gravity, atol=1e-12)
                    np.testing.assert_allclose(policy.dynamic_torque(posture, ref, vel, acc),
                                               gravity + motion, atol=1e-12)

    def test_invalid_joint_vectors_are_rejected_before_rnea(self):
        policy = PolicyIK(config_path="rebotarm_dm.yaml")._policy
        q = np.zeros(6)
        for bad in (np.zeros(5), np.full(6, np.nan), np.full(6, np.inf)):
            with self.assertRaises(ValueError):
                policy.gravity(bad)
            with self.assertRaises(ValueError):
                policy.dynamic_torque(q, q, bad, q)

    def test_rs_dynamic_torque_matches_reference_controller(self):
        from rebot_policyik_sdk.rs_tracking import (
            INTEGRAL_DEADBAND, INTEGRAL_DECAY_RATE, INTEGRAL_GATE_SPEED, KI, load_urdf_ripple, urdf_friction_torque,
        )

        policy = PolicyIK(config_path="rebotarm_rs.yaml")._policy
        cfg = policy.config
        self.assertIsNone(cfg.dynamics_yaml)
        q = np.array([.4, .8, .7, -.2, .1, -.3])
        ref = q + [.012, -.004, .002, .007, -.005, -.01]
        vel = np.array([.11, .2, -.12, -.06, .03, .16])
        acc = np.array([.3, -.5, -.1, .1, -.3, .05])
        model = pin.buildModelFromUrdf(str(cfg.gravity_urdf))
        data = model.createData()
        expected = pin.rnea(model, data, ref, vel, acc).copy()
        expected -= pin.computeGeneralizedGravity(model, data, ref)
        expected += pin.computeGeneralizedGravity(model, data, q)
        expected += urdf_friction_torque(model, vel, cfg.friction_scale)
        ripple = load_urdf_ripple(cfg.gravity_urdf, ripple_scale=cfg.ripple_scale)
        self.assertIsNotNone(ripple)
        expected_ref = expected + ripple.torque(ref)
        np.testing.assert_allclose(policy.tracking_torque(q, ref, vel, acc), expected_ref, atol=1e-8)
        np.testing.assert_allclose(policy.tracking_torque(q, ref, vel, acc, ripple_q=q),
                                   expected + ripple.torque(q), atol=1e-8)
        policy.tracking.update_integral(q, ref, vel, .03)
        gate = np.clip(np.abs(vel) / INTEGRAL_GATE_SPEED, 0., 1.)
        residual = np.sign(ref - q) * np.maximum(np.abs(ref - q) - INTEGRAL_DEADBAND, 0.)
        integral = KI * cfg.ki_scale * gate * residual * .03
        np.testing.assert_allclose(policy.tracking_torque(q, ref, vel, acc), expected_ref + integral, atol=1e-8)
        policy.tracking.update_integral(q, ref, np.zeros(6), .03)
        np.testing.assert_allclose(policy.tracking.integral, integral * np.exp(-.03 * INTEGRAL_DECAY_RATE))


class HandGuiding(unittest.TestCase):
    @patch("rebot_policyik_sdk.rs_bus.Controller")
    def test_rs_tracking_sends_calibrated_hold_and_moving_velocity(self, driver):
        from rebot_policyik_sdk.actuator import RebotArm
        from rebot_policyik_sdk.controllers import RebotArmEndPose

        from rebot_policyik_sdk.hardware_config import config_path

        gains = dict(kp=[148., 177., 158., 58., 34., 29.], kd=[13., 21., 19., 3.4, 2.4, 2.7])
        with TemporaryDirectory() as tmp:
            selector = Path(tmp) / "tuned.yaml"
            selector.write_text(yaml.safe_dump(dict(hardware_yaml=str(config_path("rebotarm_rs.yaml")),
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
            # At zero reference the hold torque matches the calibrated tracking model.
            zeros = np.zeros(6)
            np.testing.assert_allclose(hold[4], policy._policy.tracking_torque(zeros, zeros, zeros, zeros), atol=1e-8)
            xyz, rot, _ = policy._policy.fk(np.deg2rad([5., 5., 5., 0., 0., 0.]))
            self.assertTrue(control.move_to_ik(*xyz, *pin.rpy.matrixToRpy(rot)), control.last_error)
            self.assertTrue(any(abs(p[1]) > .01 for m in motors for p in m.packets))
            wait_for(lambda: all(m.packets[-1][1] == 0. for m in motors))
        finally:
            policy.end(home=False)

    def test_profiles_follow_measured_pose_and_restore_hold_and_parking(self):
        for name in ("rs", "dm"):
            with self.subTest(arm=name), patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
                arm = PolicyIK(config_path=f"rebotarm_{name}.yaml", hand_guiding=name == "dm")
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
                        model = pin.buildModelFromUrdf(str(config.gravity_urdf))
                        measured = pin.neutral(model)
                        measured[:6] = pos
                        expected = pin.computeGeneralizedGravity(model, model.createData(), measured)[:6]
                        np.testing.assert_allclose(tau, expected)
                        np.testing.assert_allclose(tau, arm.get_gravity_torques())
                    arm.set_hand_guiding(False)
                    wait_for(lambda: motors[0].packets[-1][2] == config.joints[0].kp)
                    arm.set_hand_guiding(True)
                    wait_for(lambda: motors[0].packets[-1][2] == guide.kp)
                    arm.end()
                    self.assertTrue(arm.homed_and_disabled)
                    for m, joint in zip(motors, config.joints):
                        self.assertTrue(m.disabled)
                        kd_wire = min(joint.kd, 5.0) if joint.model == "rs-00" else joint.kd
                        self.assertEqual(m.packets[-1][2:4], (joint.kp, kd_wire))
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

    def test_rs_guided_return_shares_probes_only_within_a_step(self):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", hand_guiding=True)
        g = arm._geometry
        g.set_hand_guiding(True)
        q = np.zeros(6)
        with patch.object(g.guard, "clear_geometry", wraps=g.guard.clear_geometry) as probe:
            g.check_step(q, q, q, q)
            self.assertEqual(probe.call_count, 1)
            g.check_step(q, q, q, q)
            self.assertEqual(probe.call_count, 2)
        with self.assertRaises(MotionRejected):
            g.check_step(q, q, q, np.array([0., 0., 0., -.2, 0., 0.]))
        outside = g.command_high + .01
        with self.assertRaises(MotionRejected):
            g.check_step(q, outside, q, q)
        with self.assertRaises(MotionRejected):
            g.check_step(q, q, outside, q)

    def test_rs_guided_confirmation_checks_every_stamp_without_a_velocity_gate(self):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", hand_guiding=True)
        arm._geometry.set_hand_guiding(True)
        arm._policy.reference = np.zeros(6)
        arm._previous_q = np.full(6, np.deg2rad(1.))
        arm._velocity = np.full(6, .051)
        path = SimpleNamespace(zero_sent_at=10.)
        arm._axis_stamps = np.linspace(10.01, 10.5, 6)
        arm._stamp = min(arm._axis_stamps)
        self.assertTrue(arm._rs_home_confirmed(path))
        arm._axis_stamps[4] = 10.501
        self.assertFalse(arm._rs_home_confirmed(path))
        arm._axis_stamps[4] = arm._stamp = 10.
        self.assertFalse(arm._rs_home_confirmed(path))
        arm._axis_stamps[4] = arm._stamp = 10.01
        arm._previous_q[3] = np.deg2rad(1.001)
        self.assertFalse(arm._rs_home_confirmed(path))

    @patch("rebot_policyik_sdk.rs_bus.Controller")
    def test_rs_guided_return_holds_if_direct_home_crosses_obstacle(self, driver):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", hand_guiding=True, max_home_speed=np.deg2rad(45.))
        q = np.array([1.80752, 1.64755, .25369, -.20045, 1.26156, -1.47582])
        motors = [RecordingMotor(value) for value in q]
        driver.return_value.add_robstride_motor.side_effect = motors
        arm._bus.channel = f"guide-{uuid4().hex}"
        try:
            arm.start()
            with patch.object(arm._geometry, "can_join_first_edge", side_effect=AssertionError("whole path")), \
                    self.assertRaisesRegex(HomeHoldingError, "collision"):
                arm.end()
            self.assertFalse(arm.homed_and_disabled)
            self.assertTrue(all(m.enabled and not m.disabled for m in motors))
            # A blocked step holds the latest pose, without retreating to the
            # starting angle or sending the blocked reference.
            with arm._changed:
                np.testing.assert_allclose([m.reference for m in motors], arm._previous_q, atol=.01)
        finally:
            arm.end(home=False)

    @patch("rebot_policyik_sdk.rs_bus.Controller")
    def test_guided_session_allows_free_start_fast_motion_and_direct_home(self, driver):
        # DM strict zero violates the 1.5 mm collision margin; hand guiding must still start,
        # follow fast operator moves without velocity-projection faults, and directly home.
        arm = PolicyIK(config_path="rebotarm_dm.yaml", hand_guiding=True,
                       max_joint_speed=np.deg2rad(15), max_home_speed=np.deg2rad(15))
        q = np.zeros(6)
        motors = [RecordingMotor(angle) for angle in q]
        driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: motors[i - 1]
        arm._bus.channel = f"guide-dm-free-{uuid4().hex}"
        try:
            arm.start()
            arm.set_hand_guiding(True)
            wait_for(lambda: motors[0].packets[-1][2] == arm.hardware_config.gravity_compensation.kp)
            with arm._changed:
                motors[1].pos = np.deg2rad(-5.)
                motors[2].pos = np.deg2rad(-5.)
            wait_for(lambda: motors[1].reference < np.deg2rad(-3.) and motors[2].reference < np.deg2rad(-3.))
            arm.end()
            self.assertTrue(arm.homed_and_disabled)
            np.testing.assert_allclose([m.reference for m in motors], np.deg2rad(arm.hardware_config.home_deg))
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
                                kd_wire = min(profile.kd, 5.0) if profile.model == "rs-00" else profile.kd
                                self.assertEqual(m.packets[-1][2:4], (profile.kp, kd_wire))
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

    def test_example_sets_effective_home_speed_to_forty_five_degrees_per_second(self):
        example = Path(__file__).resolve().parents[1] / "examples/9_gravity_compensation.py"
        main = run_path(str(example))["main"]
        with patch.dict(main.__globals__, run_console=lambda arm, _: np.rad2deg(arm._home_speed)):
            for name in ("dm", "rs"):
                self.assertAlmostEqual(main(["--config", f"rebotarm_{name}.yaml"]), 45.)

    def test_version_does_not_connect(self):
        example = Path(__file__).resolve().parents[1] / "examples/9_gravity_compensation.py"
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            with self.assertRaises(SystemExit) as exit_code:
                run_path(str(example))["main"](["--version"])
            self.assertEqual(exit_code.exception.code, 0)
            driver.assert_not_called()
            driver.from_dm_serial.assert_not_called()

    def test_ripple_phase_guard_mutes_only_antiphase_joints_smoothly(self):
        from rebot_policyik_sdk.rs_tracking import RipplePhaseGuard

        guard = RipplePhaseGuard()
        orders = np.array([126., 126., 126., 240., 240., 140.])
        amps = np.array([0.55, 0.40, 0.65, 0.08, 0.12, 0.18])
        # J1 (150 deg) and J5 (125 deg) are anti-phase; J2/J3/J4/J6 are well-calibrated (0–25 deg).
        phase_err = np.deg2rad([150., 0., 20., 15., 125., 25.])
        dt = 0.01
        v = np.deg2rad([15., 15., -15., 12., -12., 18.])
        q = np.zeros(6)
        gravity = np.array([0., -4.0, 6.0, 1.5, 0.1, 0.0])
        friction = np.array([0.7, 0.35, 0.4, 0.17, 0.15, 0.18]) * np.sign(v)

        # Non-finite motor torques must be ignored without muting.
        self.assertEqual(guard.update(v, np.full(6, np.nan), gravity, amps, dt), [])
        self.assertTrue(np.all(guard.scale == 1.))

        tripped = []
        for _ in range(300):  # 3.0 s of 100 Hz constant-speed motion
            q = q + v * dt
            phys_ripple = amps * np.cos(orders * q)
            model_ripple = amps * np.cos(orders * q + phase_err)
            tau_meas = gravity + friction + phys_ripple
            tripped.extend(guard.update(v, tau_meas, gravity, model_ripple, dt, acceleration=np.zeros(6)))

        muted_indices = {idx for idx, _ in tripped}
        self.assertEqual(muted_indices, {0, 4})
        self.assertTrue(guard.muted[0] and guard.muted[4])
        self.assertFalse(any(guard.muted[i] for i in (1, 2, 3, 5)))
        np.testing.assert_allclose(guard.scale[[0, 4]], [0., 0.], atol=1e-9)
        np.testing.assert_allclose(guard.scale[[1, 2, 3, 5]], [1., 1., 1., 1.], atol=1e-9)

        # Tiny DM-style ripple (0.059 Nm, k=40) under quintic acceleration/deceleration inertia
        # must never false-trigger the guard.
        dm_guard = RipplePhaseGuard()
        q = np.zeros(6)
        T = 2.0
        for step in range(200):
            u = step / 200.
            dq = np.full(6, 0.7 * 30. * u**2 * (1. - u)**2 / T)
            ddq = np.full(6, 0.7 * 60. * u * (1. - u) * (1. - 2. * u) / (T**2))
            q = q + dq * dt
            rip = 0.059 * np.sin(40. * q)
            tau_meas = gravity + 1.77 * np.tanh(dq / 0.04) + 0.5 * ddq + rip
            self.assertEqual(dm_guard.update(dq, tau_meas, gravity, rip, dt, acceleration=ddq), [])
        self.assertFalse(dm_guard.muted.any())
        np.testing.assert_allclose(dm_guard.scale, np.ones(6))
