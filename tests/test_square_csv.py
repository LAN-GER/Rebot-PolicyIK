"""Offline telemetry checks for the Cartesian square example."""
import csv
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from threading import Condition, Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.rs_bus import RSBus
from rebot_policyik_sdk.rs_tracking import RIPPLE_HF_CUTOFF_HZ, RippleTrace, UrdfRipple


main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/15_cartesian_square_lin.py"))["main"]


class SquarePreflightTests(TestCase):
    def test_dm_starts_at_profile_home_and_checks_all_four_edges(self):
        cfg = load_config("rebotarm_dm.yaml")
        geom = Mock(home=np.deg2rad(cfg.home_deg))
        q = np.zeros(6)
        geom.plan.return_value = (None, q)
        geom.plan_linear.return_value = ([q, q], q, None)
        arm = SimpleNamespace(policy=SimpleNamespace(hardware_config=cfg, _geometry=geom))
        main.__globals__["_check_offline"](arm, ["front"], (.3, 0., .36), None, .16, q[:3], None, .002)
        np.testing.assert_allclose(geom.plan.call_args.args[0], np.deg2rad(cfg.home_deg))
        self.assertFalse(np.shares_memory(geom.plan.call_args.args[0], geom.home))
        self.assertEqual(geom.plan_linear.call_count, 4)


class SquareCSVTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "logs" / "square.csv"
        self.policy = p = MagicMock()
        p._changed = Condition()
        p._ready = True
        p._policy.reference = np.arange(6.)
        p._previous_q = np.arange(6.) + 10
        p._motor_velocity = np.arange(6.) + 20
        p._velocity = np.arange(6.) + 40
        p._bus = RSBus(load_config("rebotarm_rs.yaml"))
        p._bus.torques = Mock()
        self.now = 100.
        self.sampled = Event()

        def torque():
            self.sampled.set()
            return np.arange(6.) + 30

        p._bus.torques.copy.side_effect = torque
        p.move_to_pose.side_effect = p.move_linear_pose.side_effect = self.wait_sample
        arm = Mock(policy=p)
        self.enterContext(patch.dict(main.__globals__, RebotArm=Mock(return_value=arm),
                                     print_device=Mock(), _check_offline=Mock(),
                                     monotonic=lambda: self.now,
                                     run_console_session=lambda policy, run: run()))

    def wait_sample(self, *args, cached_axis=None, **kwargs):
        p = self.policy
        with p._changed:
            self.sampled.clear()
            self.now += .01
            times = self.now - .008 + np.arange(6) * .001
            seq = [n + 1 for n in (p._bus.sequences or [0] * 6)]
            if cached_axis is not None:
                times[cached_axis] = p._axis_stamps[cached_axis]
                seq[cached_axis] -= 1
            p._axis_stamps, p._bus.sequences = times, seq
            for i, axis in enumerate(p._bus._sent_references):
                axis.append((self.now - .009, i + 50., i + 70., .3, .1, .2, .75, 0))
                axis.append((self.now - .002, i + 57., i + 80., -.3, -.1, -.2, .5, 1))
            p._changed.notify_all()
        if not self.sampled.wait(2):
            raise AssertionError("Missing telemetry")
        return True

    def rows(self):
        with self.path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_log_both_planes_and_cycles(self):
        main(["--log-csv", str(self.path), "--cycles", "2"])
        rows = self.rows()
        expected = [f"{plane}_{step} (c{cycle})" for cycle in (1, 2) for plane in ("FRONT", "BASE")
                    for step in ("START", "E1", "E2", "E3", "E4")]
        self.assertEqual(list(dict.fromkeys(r["step"] for r in rows)), expected)
        self.assertTrue(np.all(np.diff([float(r["t_s"]) for r in rows]) > 0))
        self.assertEqual(len(rows), len(expected))
        self.assertEqual(len(rows[0]), 92)
        self.assertEqual(list(rows[0])[55:57], ["q_ref_interp_6", "tau_cmd_1"])
        self.assertIsNone(self.policy._bus._sent_references)
        self.assertFalse(self.policy._bus.recording_torque)
        for seq, r in enumerate(rows, 1):
            for j in range(1, 7):
                self.assertEqual([float(r[f"{col}_{j}"]) for col in ("q_ref", "q_meas", "dq", "tau")],
                                 [j - 1, j + 9, j + 19, j + 29])
                self.assertEqual(int(r[f"feedback_seq_{j}"]), seq)
                self.assertAlmostEqual(float(r[f"t_feedback_s_{j}"]), float(r["t_s"]) - .009 + .001 * j)
                self.assertAlmostEqual(float(r[f"t_ref_s_{j}"]), float(r["t_s"]) - .009)
                self.assertAlmostEqual(float(r[f"q_ref_sync_{j}"]), 49. + j)
                self.assertAlmostEqual(float(r[f"q_ref_interp_{j}"]), 49. + 2 * j)
                self.assertEqual([float(r[f"{col}_{j}"]) for col in main.__globals__["COMMAND_FIELDS"]],
                                 [69. + j, .3, .1, .2, .75, 0])

    def test_interrupt_closes_partial_log_and_preserves_encoder_velocity(self):
        self.policy._motor_velocity = None

        def interrupt(*args, **kwargs):
            self.wait_sample()
            raise KeyboardInterrupt

        self.policy.move_linear_pose.side_effect = interrupt
        with self.assertRaises(KeyboardInterrupt):
            main(["--log-csv", str(self.path), "--cycles", "0"])
        rows = self.rows()
        self.assertEqual(rows[-1]["step"], "FRONT_E1 (c1)")
        self.assertEqual(float(rows[-1]["dq_6"]), 45.)
        self.policy.__exit__.assert_called_once()
        self.assertIsNone(self.policy._bus._sent_references)

    def test_reference_boundaries_and_missing_brackets(self):
        lookup = main.__globals__["_reference_at"]
        history = [(1., 2.), (2., 3.), (2., 4.), (3., 6.)]
        self.assertTrue(np.isnan(lookup(history, .9, .5)).all())
        self.assertEqual(lookup(history, 2., .5), (1.5, 4., 4.))
        self.assertEqual(lookup(history, 2.5, .5), (1.5, 4., 5.))
        self.assertEqual(lookup(history, 3., .5), (2.5, 6., 6.))
        sent, actual, interp = lookup(history, 3.1, .5)
        self.assertEqual((sent, actual), (2.5, 6.))
        self.assertTrue(np.isnan(interp))

    def test_cached_joint_retains_its_own_timestamp_and_target(self):
        self.policy.move_linear_pose.side_effect = lambda *a, **kw: self.wait_sample(cached_axis=4)
        main(["--log-csv", str(self.path), "--planes", "front"])
        rows = self.rows()
        self.assertEqual(len(rows), 5)
        for field in ("feedback_seq", "t_feedback_s", "t_ref_s", "q_ref_sync", "q_ref_interp",
                      "tau_cmd", "tau_ripple_140", "tau_ripple_240"):
            self.assertEqual(len({r[f"{field}_5"] for r in rows}), 1)
        for field in ("feedback_seq", "t_feedback_s", "t_ref_s"):
            self.assertEqual(len({r[f"{field}_6"] for r in rows}), 5)

    def test_only_successful_sends_are_recorded_at_each_axis_completion(self):
        bus = self.policy._bus
        bus.enabled = [Mock() for _ in range(6)]
        bus.enabled[2].send_mit.side_effect = OSError("transport")
        bus.require_fresh = Mock()
        with patch("rebot_policyik_sdk.rs_bus.monotonic", side_effect=[1., 1.001]):
            with bus.record_sent_references() as history, self.assertRaises(OSError):
                bus.send(np.arange(6.), np.zeros(6), 0.)
        self.assertEqual(list(history[0]), [(1., 0.)])
        self.assertEqual(list(history[1]), [(1.001, 1.)])
        self.assertFalse(any(history[2:]))
        self.assertIsNone(bus._sent_references)

    def test_check_only_and_default_run_skip_logger(self):
        with patch.dict(main.__globals__, Thread=Mock()) as env:
            main(["--check-only", "--log-csv", str(self.path)])
            self.policy.__enter__.assert_not_called()
            self.assertFalse(self.path.exists())
            self.policy.move_to_pose.side_effect = self.policy.move_linear_pose.side_effect = None
            main([])
            self.assertEqual(self.policy.move_linear_pose.call_count, 8)
            env["Thread"].assert_not_called()
            self.assertIsNone(self.policy._bus._sent_references)

    def test_invalid_output_fails_before_starting_policy(self):
        self.path.parent.mkdir()
        with self.assertRaises(IsADirectoryError):
            main(["--log-csv", str(self.path.parent)])
        self.policy.__enter__.assert_not_called()

    def test_switch_rejects_missing_harmonic_before_start_or_log_creation(self):
        self.policy._policy.tracking.urdf_ripple = None
        with self.assertRaisesRegex(ValueError, "J5"):
            main(["--wrist-240", "off", "--log-csv", str(self.path)])
        self.policy.__enter__.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_invalid_tuning_fails_before_construction_or_output(self):
        for args in (["--j5-240-scale", "-0.1"], ["--j6-240-scale", "1.1"],
                     ["--j6-240-lead-ms", "-1"], ["--j5-240-lead-ms", "25.1"],
                     ["--j5-240-scale", "nan"], ["--j6-240-lead-ms", "inf"],
                     ["--wrist-240", "off", "--j5-240-lead-ms", "0"],
                     ["--wrist-240", "off", "--j6-240-scale", "0"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as exc:
                main([*args, "--log-csv", str(self.path)])
            self.assertEqual(exc.exception.code, 2)
        main.__globals__["RebotArm"].assert_not_called()
        self.assertFalse(self.path.exists())

    def test_independent_240_options_preserve_age_guard_dc_and_other_orders(self):
        slots = [np.array([[240, 0, 0, 0, 240, 140], [.02, 0, 0, 0, .11, .22], np.zeros(6)]),
                 np.array([[0, 0, 0, 0, 140, 240], [0, 0, 0, 0, -.03, .06], np.zeros(6)])]
        scales = (1., 1., 1., 1., (.95, .70), (.95, 1.))
        ripple = UrdfRipple(np.full(6, .01), slots, ripple_scale=scales)
        self.policy._policy.tracking.urdf_ripple = ripple
        leads = (0., 0., 0., 0., .005, .004)
        self.policy.hardware_config = SimpleNamespace(ripple_lead_s=leads)
        ripple.ripple_guard.scale[4:] = [.5, .75]
        original = UrdfRipple(np.full(6, .01), slots, ripple_scale=scales)
        original.ripple_guard.scale[:] = ripple.ripple_guard.scale
        main(["--check-only", "--wrist-240", "on", "--j5-240-scale", ".7", "--j6-240-scale", ".8",
              "--j5-240-lead-ms", "3", "--j6-240-lead-ms", "0"])
        self.policy.__enter__.assert_not_called()
        q = np.array([.1, 0., 0., 0., .12, -.21])
        age = np.array([0., 0., 0., 0., .006, .009])
        for direction in (1, -1, 0):
            vel = direction * np.deg2rad([20., 0., 0., 0., 40., -30.])
            rotor = q + vel * (age + leads)
            trace, ref = RippleTrace(), RippleTrace()
            v = vel if direction else None
            before = original.torque(rotor, velocity=v, ripple_trace=ref)
            after = ripple.torque(rotor, velocity=v, ripple_trace=trace)
            np.testing.assert_array_equal(trace.parts[1], ref.parts[1])
            np.testing.assert_array_equal(before[:4], after[:4])
            np.testing.assert_allclose(after - before, trace.parts[2] - ref.parts[2], atol=1e-14)
            for j, gain, lead, coeff in [(4, .70, .003, .11), (5, .80, 0., .06)]:
                phase = 240 * (q[j] + vel[j] * (age[j] + lead))
                rolloff = 1 + (240 * vel[j] / (2 * np.pi * RIPPLE_HF_CUTOFF_HZ)) ** 4
                expected = ripple.ripple_guard.scale[j] * coeff * gain * np.cos(phase) / rolloff
                self.assertAlmostEqual(trace.parts[2, j], expected)
            np.testing.assert_array_equal(ripple.unscaled_torque(q), original.unscaled_torque(q))
        self.assertEqual(self.policy.hardware_config.ripple_lead_s, leads)
        self.assertEqual(ripple.ripple_scale, scales)
        ripple.ripple_scale = scales
        np.testing.assert_array_equal(ripple.torque(q, velocity=np.ones(6)), original.torque(q, velocity=np.ones(6)))

    def test_single_axis_options_use_profile_defaults_and_scalar_lead(self):
        slots = [np.array([[0, 0, 0, 0, 240, 240], np.zeros(6), np.ones(6)])]
        ripple = UrdfRipple(np.zeros(6), slots, ripple_scale=.8)
        self.policy._policy.tracking.urdf_ripple = ripple
        self.policy.hardware_config = SimpleNamespace(ripple_lead_s=.004)
        vel = np.ones(6) * .3
        rotor = vel * .004
        baseline = ripple.scaled_torque(rotor, velocity=vel)
        main(["--check-only", "--j6-240-lead-ms", "6"])
        actual = ripple.scaled_torque(rotor, velocity=vel)
        np.testing.assert_array_equal(actual[:5], baseline[:5])
        self.assertAlmostEqual(actual[5] / baseline[5], np.sin(240*.3*.006) / np.sin(240*.3*.004))
        ripple.ripple_scale = .8
        main(["--check-only", "--j5-240-scale", "0"])
        actual = ripple.scaled_torque(rotor, velocity=vel)
        self.assertEqual(actual[4], 0.)
        self.assertEqual(actual[5], baseline[5])

    def test_switch_and_telemetry_use_actual_send_tick(self):
        # Synthetic URDF slots in opposite order, including nonzero DC and another 240 axis.
        arm = PolicyIK(config_path="rebotarm_rs.yaml")
        tracking = arm._policy.tracking
        slots = [np.array([[240, 0, 0, 0, 240, 140], [.02, 0, 0, 0, .11, .22], np.zeros(6)]),
                 np.array([[0, 0, 0, 0, 140, 240], [0, 0, 0, 0, -.03, .06], np.zeros(6)])]
        scales = (1., 1., 1., 1., (.95, .70), (.95, 1.))
        ripple = tracking.urdf_ripple = UrdfRipple(np.full(6, .01), slots, ripple_scale=scales)
        tracking.ripple_guard.scale[4:] = [.5, .75]
        arm._previous_q = np.zeros(6)
        arm._policy.reset(arm._previous_q)
        arm._bus.enabled = [Mock() for _ in range(6)]
        arm._bus.require_fresh = Mock()
        arm._try_advance = Mock()
        arm._goal = object()
        arm._motion = SimpleNamespace(done=False, traversing=True)
        arm._motor_velocity = np.zeros(6)
        arm._stamp = 1.
        arm._axis_stamps = np.full(6, .994)
        vel = np.deg2rad([0., 0., 0., 0., 40., -40.])
        arm._tracking_derivatives = Mock(return_value=(vel, np.zeros(6)))
        rotor = vel * (.006 + np.asarray(arm.hardware_config.ripple_lead_s))
        def expected(i, k, coeff):
            return (tracking.ripple_guard.scale[i] * coeff * np.cos(k * rotor[i])
                    / (1 + (k * vel[i] / (2 * np.pi * RIPPLE_HF_CUTOFF_HZ)) ** 4))

        with patch("rebot_policyik_sdk.controller.monotonic", return_value=1.):
            arm._send_tick(.996, .004, False, arm._hold_epoch)
            baseline = [m.send_mit.call_args.args[-1] for m in arm._bus.enabled]
            with arm._bus.record_sent_references(include_torque=True) as history:
                results = {}
                for mode in ("on", "off"):
                    main.__globals__["_configure_wrist_240"](arm, mode)
                    arm._send_tick(.996, .004, False, arm._hold_epoch)
                    results[mode] = np.array([axis[-1][2:] for axis in history])
                    for i, motor in enumerate(arm._bus.enabled):
                        self.assertEqual(history[i][-1][2], motor.send_mit.call_args.args[-1])
                arm._bus.send(np.zeros(6), np.ones(6), 1.)
                self.assertEqual(history[4][-1][2:], (1., 0., 0., 0., 0., 0))
        on, off = results["on"], results["off"]
        np.testing.assert_array_equal(on[:, 0], baseline)
        np.testing.assert_array_equal(on[:4], off[:4])
        np.testing.assert_allclose(on[4:, 2], [expected(4, 140, -.03*.70), expected(5, 140, .22*.95)])
        np.testing.assert_allclose(on[4:, 3], [expected(4, 240, .11*.95), expected(5, 240, .06)])
        np.testing.assert_allclose(off[4:, 2], on[4:, 2])
        np.testing.assert_array_equal(off[4:, 3], 0.)
        np.testing.assert_allclose(on[4:, 0] - off[4:, 0], on[4:, 3])
        np.testing.assert_allclose(off[4:, 1] - off[4:, 2], .0095 * np.array([.5, .75]))
        np.testing.assert_array_equal(on[4:, 4], [.5, .75])
        self.assertEqual(ripple.ripple_scale, scales)

    def test_effective_ripple_accounts_for_both_torque_limits(self):
        trace = RippleTrace()
        trace.add_term(np.full(6, 240), np.full(6, .4))
        trace.apply_guard(np.full(6, .4), np.ones(6))
        limits = np.ones(6)
        trace.apply_limits(np.full(6, 1.2), limits, limits)
        np.testing.assert_allclose(trace.axis(4), [.2, 0., .2, 1., 1])
        trace.apply_limits(np.full(6, 1.3), limits, limits)
        np.testing.assert_allclose(trace.axis(4), [0., 0., 0., 1., 1])
