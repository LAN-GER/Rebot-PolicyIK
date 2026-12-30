"""DM profile selection, serial MIT takeover and bounded parking without hardware."""
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
from motorbridge import Mode

from rebot_policyik.sdk_shadow_plant import Plant
from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.kinematics import joint_to_pose


class DMHardware(unittest.TestCase):
    def test_offline_examples_reject_invalid_starts_and_use_configured_square_home(self):
        from pathlib import Path
        from runpy import run_path
        from rebot_policyik_sdk.motion_planner import JointPlanner

        examples = Path(__file__).resolve().parents[1] / "examples"
        profile = "rebotarm_dm.yaml"
        home = np.deg2rad(load_config(profile).home_deg)
        for script, start in (("14_mit_autotune.py", np.deg2rad([0, -45, -60, 0, 0, 0])),
                              ("15_cartesian_square_lin.py", home)):
            with (
                self.subTest(script=script),
                patch("rebot_policyik_sdk.rs_bus.Controller") as bus,
                patch("sys.argv", [script, "--config", profile, "--check-only"]),
                patch.dict("os.environ", POLICYIK_DEBUG="0"),
                patch.object(JointPlanner, "valid", return_value=False) as valid,
            ):
                with self.assertRaises(SystemExit) as result:
                    run_path(str(examples / script), run_name="__main__")
                self.assertEqual(result.exception.code, 1)
                np.testing.assert_array_equal(valid.call_args_list[0].args[0], start)
                bus.assert_not_called()
                bus.from_dm_serial.assert_not_called()

    def test_wrist_sweeps_accept_only_nominal_tangency_in_planner_and_guard(self):
        geometry = PolicyIK(config_path="rebotarm_dm.yaml")._geometry
        q = np.deg2rad([0., -45., -60., 0., 0., 18.])
        for planner in (geometry.planner, geometry.guard):
            planner.sync()
            self.assertTrue(planner.valid(q))
            # With exact right angles there need not be a raw contact at 18°.
            # Inject a sub-tolerance perturbation to exercise the tie-break.
            planner.model.body("link6").pos[2] -= 5e-8
            self.assertTrue(planner.valid(q))
            self.assertGreater(planner.probe.ncon, 0)
            for contact in planner.probe.contact:
                self.assertAlmostEqual(contact.includemargin, .0015, places=12)
                self.assertAlmostEqual(contact.dist, .0015, delta=2e-7)
            planner.model.body("link6").pos[2] += 5e-8
            for amplitude in (30., 24., 18.):
                start, end = q.copy(), q.copy()
                start[5], end[5] = np.deg2rad([-amplitude, amplitude])
                self.assertTrue(planner.edge_valid(start, end))
                self.assertTrue(planner.edge_valid(end, start))
        geometry.check_hold(q, q)
        geometry.check_step(q, q, q, np.zeros(6))

    def test_wrist_tie_break_preserves_deeper_and_simultaneous_contacts(self):
        geometry = PolicyIK(config_path="rebotarm_dm.yaml")._geometry
        guard = geometry.guard
        q = np.deg2rad([0., -45., -60., 0., 0., 18.])
        folded = q.copy()
        folded[1:3] = 0.
        with self.assertRaisesRegex(RuntimeError, "link2 ↔ link4"):
            geometry.check_hold(folded, folded)
        self.assertIsNone(guard.departure_contacts(folded, q, frozenset()))

        # The old hull bridged the wrist recess at this collision-free bend.
        bent = q.copy()
        bent[4] = np.deg2rad(89.)
        self.assertTrue(guard.valid(bent))
        self.assertTrue(guard.edge_valid(q, bent))

        # Narrow the *same* gap by one micron after the hulls were classified.
        guard.model.body("link6").pos[2] -= 1e-6
        with self.assertRaisesRegex(RuntimeError, "link4 ↔ link6"):
            geometry.check_hold(q, q)
        self.assertTrue(all(c.dist > 0 for c in guard.blocking_contacts()))
        guard.model.body("link6").pos[2] -= .002
        self.assertFalse(guard.valid(q))
        self.assertTrue(any(c.dist < 0 for c in guard.blocking_contacts()))

    def test_wrist_tie_break_requires_matching_model_and_nominal_clearance(self):
        from rebot_policyik_sdk.motion_planner import JointPlanner

        self.assertFalse(PolicyIK(config_path="rebotarm_rs.yaml")._geometry.guard._wrist_tangencies)
        geometry = PolicyIK(config_path="rebotarm_dm.yaml")._geometry
        # A changed mounting offset is outside the mesh rounding allowance,
        # even if the measured contact would fall in the angular tolerance.
        geometry.model.body("link6").pos[2] -= 1e-7
        altered = JointPlanner(geometry)
        self.assertFalse(altered._wrist_tangencies)
        self.assertFalse(altered.valid(np.deg2rad([0., -45., -60., 0., 0., 18.])))

    def test_pose_enters_fine_without_pos_vel_delay_and_accepts_direct_arrival(self):
        from rebot_policyik_sdk.motion import PlannedMotion
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        p = arm._policy
        q = np.deg2rad([68.71, -89.28, -52.49, -36.95, 68.71, -.15])
        xyz, rot, _ = p.fk(q)
        goal = xyz + [0., 0., .0015]
        for arrives in (True, False):
            p.reset(q)
            motion = PlannedMotion(arm._geometry, p, [q, q], .2, goal, rot)
            motion.segment.elapsed = motion.segment.duration
            with patch.object(p, "advance", side_effect=AssertionError("pose must use the 6D actor")):
                for tick in range(25):
                    pos = goal if arrives else xyz
                    motion.advance(.01, tick * .01, q, np.zeros(6), pos, rot, .001, interpolate_fine=True)
                    if arrives:
                        self.assertFalse(motion.fine)
                        np.testing.assert_array_equal(p.reference, q)
                    for _ in range(2):
                        motion.stream_fine(.005, q, np.zeros(6))
                    if tick == 20 and arrives:
                        self.assertTrue(motion.done)
            self.assertEqual(motion.done, arrives)
            self.assertEqual(motion.policy_evaluations > 0, not arrives)
            if not arrives:
                self.assertTrue(motion.fine)
                self.assertGreater(p.fk(p.reference)[0][2], xyz[2])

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

    def test_mit_setup_failure_aborts_before_enabling(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        arm._bus.channel = "dm-setup-" + uuid4().hex
        motors = [Mock() for _ in range(6)]
        for motor, pos in zip(motors, np.deg2rad([0., -12., -10., 0., 0., 0.])):
            state = SimpleNamespace(pos=pos, fault_code=0, status_code=0)
            motor.get_state.return_value = state
            motor.get_state_snapshot.return_value = SimpleNamespace(
                state=state, feedback_age_s=0., feedback_sequence=1)
        motors[2].ensure_mode.side_effect = OSError("MIT mode switch failed")
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = motors
            with self.assertRaisesRegex(OSError, "MIT mode switch failed"):
                arm.start()
        for motor in motors:
            motor.enable.assert_not_called()
            motor.send_mit.assert_not_called()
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

    def test_mit_packets_send_configured_gains_and_gravity(self):
        from time import monotonic
        from rebot_policyik_sdk.rs_bus import DMBus

        cfg = load_config("rebotarm_dm.yaml")
        bus = DMBus(cfg)
        bus.enabled = [Mock() for _ in cfg.joints]
        target = [0.1, -0.2, -0.3, 0.4, 0.5, 0.6]
        gravity = [0.0, 2.5, -1.2, 0.3, 0.1, 0.0]
        bus.send(target, gravity, monotonic())
        for motor, joint, pos, tau in zip(bus.enabled, cfg.joints, target, gravity):
            motor.send_mit.assert_called_once_with(pos, 0., joint.kp, joint.kd, tau)

    def test_positive_j2_zero_feedback_keeps_position_targets_at_or_below_zero(self):
        cfg = load_config("rebotarm_dm.yaml")
        q = np.deg2rad([0., 0., -10., 0., 0., 0.])
        offset = np.zeros(6)
        plant = Plant(q, offset, cfg.rate, cfg)
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        arm._bus.channel = "dm-j2-zero-" + uuid4().hex
        j2 = plant.handles[1]
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver, patch.object(
            j2, "send_mit", wraps=j2.send_mit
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

    def test_folded_start_lifts_j3_to_clearance_before_streaming(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        cfg = arm.hardware_config
        arm._bus.channel = "dm-folded-start-" + uuid4().hex
        folded = np.deg2rad([0., -1., .57920, 0., 0., 0.])
        target = folded.copy()
        target[2] = np.deg2rad(-1.)
        plant = Plant(folded, np.zeros(6), cfg.rate, cfg)
        j3_pos = plant.idx[2]

        def step(axis):
            if axis == 5:
                plant.data.qpos[j3_pos] = max(target[2], plant.data.qpos[j3_pos] - np.deg2rad(.25))

        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver, patch.object(
            plant, "_step_after_send", side_effect=step
        ), patch.object(plant.handles[2], "send_mit", wraps=plant.handles[2].send_mit) as send:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
            try:
                arm.start()
                np.testing.assert_allclose(arm._policy.reference, target)
                self.assertLessEqual(arm.get_joint_positions()[2], np.deg2rad(-.5))
            finally:
                arm.end(home=False)
            self.assertTrue(send.called)
            self.assertTrue(all(packet.args[0] == target[2] for packet in send.call_args_list))
        with self.assertRaisesRegex(RuntimeError, "violates the collision model"):
            arm._geometry.check_hold(folded, target)

    def test_folded_start_clears_link5_margin_at_recorded_parking_pose(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        arm._bus.channel = "dm-parked-" + uuid4().hex
        cfg = arm.hardware_config
        q = np.deg2rad([-.57920, .09835, -1.01633, 2.32778, .64477, .01093])
        plant = Plant(q, np.zeros(6), cfg.rate, cfg)
        nominal = q.copy()
        nominal[1:3] = np.deg2rad([0., -1.])
        with self.assertRaisesRegex(RuntimeError, "link2 ↔ link5 模型间距不足"):
            arm._geometry.check_hold(q, nominal)
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
            try:
                arm.start()
                with arm._changed:
                    target = arm._policy.reference.copy()
                    self.assertAlmostEqual(target[2], q[2] - np.deg2rad(.5))
                    self.assertEqual(target[1], 0.)
                    arm._geometry.check_hold(arm.get_joint_positions(), target)
                    with self.assertRaisesRegex(RuntimeError, "link2 ↔ link5"):
                        arm._geometry.check_hold(q, target)
            finally:
                arm.end(home=False)

    def test_folded_start_includes_both_three_degree_boundaries_without_folding_back(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        # Inspect the first hold request before collision checks can reject a pose.
        for j3, target, folded in ((-3.001, -3.001, False), (-3., -3., True), (-2., -2., True),
                                   (-.5, -1., True), (0., -1., True), (2.001, -1., True), (3., -1., True)):
            q = np.deg2rad([0., -1., j3, -30., 0., 0.])
            with self.subTest(j3=j3), patch.object(arm, "_bus") as bus, patch.object(
                arm._geometry, "check_hold", side_effect=RuntimeError("stop at first hold")
            ) as check:
                bus.measured_start.return_value = (0., q)
                with self.assertRaisesRegex(RuntimeError, "stop at first hold"):
                    arm._take_over()
                self.assertEqual(check.call_args.args[1][2], np.deg2rad(target))
                self.assertEqual(bool(check.call_args.kwargs["initial_contact_pairs"]), folded)

    def test_folded_takeover_rejects_excessive_tracking_drift(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        q = np.deg2rad([0., -1., .57920, -30., 0., 0.])
        drift = q.copy()
        drift[2] = np.deg2rad(2.001)
        with patch.object(arm, "_bus") as bus:
            bus.measured_start.side_effect = [(0., q), (1., drift)]
            with self.assertRaisesRegex(RuntimeError, "joint3 tracking error"):
                arm._take_over()
            bus.enable_joint.assert_not_called()

    def test_folded_start_rejects_other_contacts_and_feedback_above_three_degrees(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        cfg = arm.hardware_config
        arm._bus.channel = "dm-folded-blocked-" + uuid4().hex
        for j3, j4, error in ((.57920, 30., "violates the collision model"),
                              (2., -30., "violates the collision model"),
                              (3., -30., "violates the collision model"),
                              (-3., 15., "violates the collision model"),
                              (-3.001, 8., "violates the collision model"),
                              (3.001, -30., r"joint3 measured 3.00100 deg .*3.00000 deg")):
            with self.subTest(j3=j3, j4=j4):
                q = np.deg2rad([0., -1., j3, j4, 0., 0.])
                plant = Plant(q, np.zeros(6), cfg.rate, cfg)
                with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
                    driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
                    with self.assertRaisesRegex((RuntimeError, ValueError), error):
                        arm.start()
                self.assertTrue(all(m.mode is None and not m.enabled for m in plant.handles))

    def test_folded_start_rejects_new_or_returning_contact_while_the_other_pair_remains(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        cfg = arm.hardware_config
        arm._bus.channel = "dm-folded-recontact-" + uuid4().hex
        # At -0.3° only link2↔link5 remains. At +0.57920° both pairs are in contact.
        for initial, feedback in ((-.3, (.57920,)), (.57920, (-.3, .57920))):
            with self.subTest(initial=initial):
                q = np.deg2rad([0., -1., initial, 0., 0., 0.])
                plant = Plant(q, np.zeros(6), cfg.rate, cfg)
                measured = []

                def step(axis):
                    if axis == 5:
                        degrees = feedback[len(measured)]
                        plant.data.qpos[plant.idx[2]] = np.deg2rad(degrees)
                        measured.append(degrees)

                with patch("rebot_policyik_sdk.rs_bus.Controller") as driver, patch.object(
                    plant, "_step_after_send", side_effect=step
                ):
                    driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
                    with self.assertRaisesRegex(RuntimeError, "violates the collision model"):
                        arm.start()
                self.assertEqual(tuple(measured), feedback)
                self.assertTrue(all(not m.enabled for m in plant.handles))
                self.assertIsNone(arm._thread)

    def test_folded_start_disables_drives_if_j3_does_not_clear(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        cfg = arm.hardware_config
        arm._bus.channel = "dm-folded-timeout-" + uuid4().hex
        q = np.deg2rad([0., -1., .57920, -30., 0., 0.])
        plant = Plant(q, np.zeros(6), cfg.rate, cfg)
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver, patch.object(
            plant, "_step_after_send"
        ), patch("rebot_policyik_sdk.controller.DM_FOLD_CLEAR_TIMEOUT", 0.):
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
            with self.assertRaisesRegex(RuntimeError, "DM folded startup timed out"):
                arm.start()
        self.assertTrue(all(m.mode == Mode.MIT and not m.enabled for m in plant.handles))
        self.assertIsNone(arm._thread)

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
                self.assertEqual(arm.arm_control_mode, "mit")
                for motor in plant.handles:
                    self.assertEqual(motor.mode, Mode.MIT)
                arm.set_hand_guiding(True)
                arm.set_hand_guiding(False)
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

    def test_urdf_ripple_writeback_and_runtime_loading(self):
        from pathlib import Path
        from runpy import run_path
        from tempfile import TemporaryDirectory
        import yaml

        from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG

        script = run_path(str(Path(__file__).resolve().parents[1] / "examples/13_ripple_calibrate.py"))
        write_urdf = script["_write_ripple_urdf"]
        dm_cfg = load_config("rebotarm_dm.yaml")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal = root / "dm_cal"
            cal.mkdir()
            urdf = cal / dm_cfg.gravity_urdf.name
            import xml.etree.ElementTree as ET
            root_xml = ET.fromstring(dm_cfg.gravity_urdf.read_text(encoding="utf-8"))
            for jnode in root_xml.findall("joint"):
                for old in list(jnode.findall("torque_ripple")):
                    jnode.remove(old)
            urdf.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root_xml, encoding="unicode") + "\n",
                            encoding="utf-8")
            selector = root / "dm.yaml"
            selector.write_text(yaml.safe_dump(dict(
                hardware_yaml=str(DEFAULT_CONFIG.parent / "rebotarm_dm.yaml"),
                calibration_dir=str(cal),
                ripple_scale=0.5,
            )))

            # Before calibration, urdf_ripple is None.
            arm_before = PolicyIK(config_path=selector)
            self.assertIsNone(arm_before._policy.urdf_ripple)

            # Write J1 (with extra harmonic) and J4 directly into the DM URDF.
            write_urdf(urdf, {
                0: dict(order=560.0, cos_nm=0.2, sin_nm=-0.1,
                        extra=[dict(harmonic_order=40.0, cos_nm=0.05, sin_nm=0.02)]),
                3: dict(order=240.0, cos_nm=-0.04, sin_nm=0.08, extra=[]),
            })
            self.assertTrue(urdf.with_suffix(".urdf.bak").is_file())

            # Partial update on J4 alone must preserve J1's existing <torque_ripple>.
            write_urdf(urdf, {
                3: dict(order=140.0, cos_nm=0.03, sin_nm=-0.06, extra=[]),
            })

            arm_after = PolicyIK(config_path=selector)
            self.assertIsNotNone(arm_after._policy.urdf_ripple)
            q = np.array([0.3, -0.5, -0.7, 0.2, -0.1, 0.4])
            tau = arm_after._policy.urdf_ripple_torque(q)
            exp0 = 0.5 * (0.2 * np.cos(560. * q[0]) - 0.1 * np.sin(560. * q[0])
                          + 0.05 * np.cos(40. * q[0]) + 0.02 * np.sin(40. * q[0]))
            exp3 = 0.5 * (0.03 * np.cos(140. * q[3]) - 0.06 * np.sin(140. * q[3]))
            np.testing.assert_allclose(tau, [exp0, 0., 0., exp3, 0., 0.], atol=1e-6)

    def test_urdf_friction_scale_per_axis_and_smooth_zero_crossing(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        cfg = arm.hardware_config
        self.assertIsInstance(cfg.friction_scale, tuple)
        self.assertEqual(len(cfg.friction_scale), 6)
        # Zero velocity yields zero friction torque; positive/negative velocities are odd-symmetric.
        np.testing.assert_allclose(arm._policy.urdf_friction_torque(np.zeros(6)), np.zeros(6), atol=1e-12)
        v = np.array([0.5, -0.5, 0.08, -0.08, 0.2, -0.2])
        tau_pos = arm._policy.urdf_friction_torque(v)
        tau_neg = arm._policy.urdf_friction_torque(-v)
        np.testing.assert_allclose(tau_pos, -tau_neg, atol=1e-12)
        fc = np.asarray(arm._policy.feedforward.model.friction[:6], dtype=float)
        expected = np.asarray(cfg.friction_scale) * fc * np.tanh(v / 0.04)
        np.testing.assert_allclose(tau_pos, expected, atol=1e-6)

    def test_repeated_sequence_preserves_monotonic_sample_time(self):
        from types import SimpleNamespace
        from rebot_policyik_sdk.rs_bus import DMBus

        bus = DMBus(load_config("rebotarm_dm.yaml"))
        age = [0.001] * 6
        seq = [10] * 6

        class FakeMotor:
            def __init__(self, idx):
                self.idx = idx

            def get_state(self):
                return SimpleNamespace(fault_code=0, status_code=1, pos=0., vel=0., torq=0.)

            def get_state_snapshot(self):
                return SimpleNamespace(
                    state=self.get_state(),
                    feedback_age_s=age[self.idx],
                    feedback_sequence=seq[self.idx],
                )

        bus.bus = SimpleNamespace(poll_feedback_once=lambda: None)
        bus.motors = [FakeMotor(i) for i in range(6)]
        bus.enabled = list(bus.motors)
        stamp1, _, _ = bus.feedback()
        # Simulate slight upward jitter in native feedback_age_s on repeated sequence:
        # sample_time must stay at first-observed timestamp rather than moving backwards below stamp1.
        age[0] = 0.004
        stamp2, _, _ = bus.feedback()
        self.assertGreaterEqual(stamp2, stamp1)

    def test_dm_rnea_friction_lead_and_lpf_host_damping(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        p = arm._policy
        q = np.deg2rad([10., -45., -60., 15., -20., 30.])
        v = np.deg2rad([20., -30., 25., 10., -15., 20.])
        a = np.array([0.8, -1.0, 1.2, 0.5, -0.5, 0.5])
        # RNEA matches gravity at rest and adds inertia + Coriolis when accelerating.
        g = p.gravity(q)
        np.testing.assert_allclose(p.dynamic_torque(q, q, np.zeros(6), np.zeros(6)), g, atol=1e-9)
        dyn = p.dynamic_torque(q, q, v, a)
        self.assertGreater(float(np.max(np.abs(dyn - g))), 0.2)
        # Reversal friction lead pre-loads breakaway torque at v=0, a!=0 and stays 0 at rest.
        np.testing.assert_allclose(p.urdf_friction_torque(np.zeros(6), acceleration=np.zeros(6)), np.zeros(6), atol=1e-12)
        preload = p.urdf_friction_torque(np.zeros(6), acceleration=np.array([1.0, -1.0, 1.0, 0., 0., 0.]))
        self.assertGreater(preload[0], 0.5)
        self.assertLess(preload[1], -0.1)
        self.assertGreater(preload[2], 0.5)
        # Stribeck boost raises low-speed (3 deg/s) J3 friction FF more than high-speed (30 deg/s).
        from rebot_policyik_sdk.controller import DM_DAMPING_VEL_LPF_TAU, DM_STRIBECK_BOOST
        lo = p.urdf_friction_torque(np.full(6, np.deg2rad(3.)), stribeck_boost=DM_STRIBECK_BOOST)
        hi = p.urdf_friction_torque(np.full(6, np.deg2rad(30.)), stribeck_boost=DM_STRIBECK_BOOST)
        base_lo = p.urdf_friction_torque(np.full(6, np.deg2rad(3.)))
        self.assertGreater(lo[2] - base_lo[2], 0.15)
        self.assertGreater(lo[2], hi[2] * 0.95)
        # Host-side extra damping LPF smooths 100 Hz alternating velocity quantization chatter.
        send_period = 1. / arm.hardware_config.rate
        alpha = 1. - np.exp(-send_period / DM_DAMPING_VEL_LPF_TAU)
        lpf = np.zeros(6)
        raw_amp = 0.03
        peaks = []
        for tick in range(40):
            raw = np.full(6, raw_amp if (tick // 2) % 2 == 0 else -raw_amp)
            lpf = lpf + alpha * (raw - lpf)
            if tick >= 10:
                peaks.append(abs(float(lpf[0])))
        self.assertLess(max(peaks), raw_amp * 0.92)


