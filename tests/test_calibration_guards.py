"""Offline regression cases for Examples 13 and 14."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from rs_fixture import synthetic_profile

from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.mit_autotune import (
    analyze_ripple_pair, estimate_initial_mit, gain_allowed, plan_kd_candidates,
    plan_kp_candidates, scale_kd_for_kp,
)


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
calibrate = runpy.run_path(str(EXAMPLES / "13_ripple_calibrate.py"))
tune = runpy.run_path(str(EXAMPLES / "14_mit_autotune.py"))


class CalibrationGuards(TestCase):
    def test_fit_needs_both_directions_and_meaningful_improvement(self):
        q = np.linspace(-.4, .4, 300)
        q = np.r_[q, q[::-1]]
        v = np.repeat([.1, -.1], 300)
        ripple = .12 * np.cos(126 * q)
        fit = calibrate["_fit_joint_harmonic"]
        self.assertTrue(fit(q, v, ripple, [126], .5)["accepted"])
        self.assertFalse(fit(q, abs(v), ripple, [126], .5)["accepted"])
        self.assertFalse(fit(q, v, ripple * np.sign(v), [126], .5)["accepted"])
        weak = fit(q, v, ripple + .6 * np.sin(55 * q), [126], .5)
        self.assertFalse(weak["accepted"])
        self.assertIn("R²", weak["reason"])

    def test_save_partial_samples_on_interrupt(self):
        policy = Mock()

        def interrupt(*args, _on_feedback, **kwargs):
            _on_feedback(1.5, *(np.arange(6) + i for i in range(5)))
            raise RuntimeError("interrupted")

        policy.follow_joint_trajectory.side_effect = interrupt
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                calibrate["_run_and_record"](policy, Path(tmp), [], 2, .1, "reverse")
            with np.load(Path(tmp) / "J3_reverse.npz") as data:
                self.assertFalse(data["completed"])
                self.assertEqual(data["torque_nm"][0], 5.)
                self.assertEqual(data["gravity_nm"][0], 6.)

    def test_wrist_is_excluded_and_trials_respect_rounded_bounds(self):
        cfg = load_config(synthetic_profile(self))
        estimates = estimate_initial_mit(cfg).joints
        self.assertEqual([e.gain_feasible for e in estimates], [True] * 4 + [False] * 2)
        for i, e in enumerate(estimates):
            if not e.gain_feasible:
                self.assertEqual((e.kp, e.kd), (cfg.joints[i].kp, cfg.joints[i].kd))
                self.assertFalse(gain_allowed(e.kp, e.kd, e))
                continue
            self.assertTrue(gain_allowed(e.kp, e.kd, e))
            for side in plan_kp_candidates(e.kp, e.model, inertia_eff=e.inertia_eff):
                for kp in side:
                    kd = scale_kd_for_kp(e.kd, e.kp, kp, e.model, inertia_eff=e.inertia_eff)
                    self.assertTrue(gain_allowed(kp, kd, e))
                    for trials in plan_kd_candidates(kd, kp, e.inertia_eff, e.model):
                        for value in trials:
                            self.assertTrue(gain_allowed(kp, value, e))
        self.assertIsNone(scale_kd_for_kp(2., 40., 40., "rs-00", inertia_eff=.009))

    def test_no_gain_trials_or_offline_writes_when_selected_axes_blocked(self):
        profile = synthetic_profile(self)
        main = tune["_main"]
        with patch.dict(main.__globals__, RebotArm=Mock(), update_profile_yaml=Mock()):
            for flags in (["--skip-friction", "--from-current"], ["--offline-only", "--apply"]):
                with patch("sys.argv", ["14", "--config", profile, "--joints", "5", "6", *flags]):
                    with self.assertRaises(ValueError):
                        main()
            main.__globals__["RebotArm"].assert_not_called()
            main.__globals__["update_profile_yaml"].assert_not_called()

    def test_stage_2b_starts_inside_window_and_alarm_prevents_write(self):
        main = tune["_main"]
        policy = MagicMock()
        policy._policy.reference = np.zeros(6)
        policy._policy.tracking = policy._policy.urdf_ripple = None
        arm = SimpleNamespace(policy=policy)
        save = Mock()
        recorder = Mock(return_value=(False, None, None, None, None, None, "alarm"))
        profile = synthetic_profile(self)
        argv = ["14", "--config", profile, "--joints", "1", "5", "6", "--skip-friction"]
        with patch("sys.argv", argv), patch.dict(
            main.__globals__, RebotArm=Mock(return_value=arm), update_profile_yaml=save,
            _move_to_joint_pose=Mock(return_value=True), _verify_sweeps_offline=Mock(),
            print_device=Mock(), sleep=Mock(), _record_sweep=recorder,
            run_console_session=lambda arm, session: session(),
        ):
            with self.assertRaisesRegex(RuntimeError, "alarm"):
                main()
        save.assert_not_called()
        self.assertEqual(recorder.call_count, 1)
        policy.set_mit_gains.assert_called_once()
        kp, kd = policy.set_mit_gains.call_args.args
        cfg = load_config(profile)
        self.assertTrue(gain_allowed(kp[0], kd[0], estimate_initial_mit(cfg).joints[0]))
        for i in range(1, 6):
            self.assertEqual((kp[i], kd[i]), (cfg.joints[i].kp, cfg.joints[i].kd))

    def test_quarter_probe_normalization_and_missing_return_pass(self):
        q = np.linspace(-.4, .4, 500)
        q = np.r_[q, q[::-1]]
        t = np.arange(len(q)) * .008
        y = .001 * np.cos(126 * q)
        for n, valid in ((500, False), (1000, True)):
            fit = analyze_ripple_pair(t[:n], q[:n], (q - .7*y)[:n], t[:n], q[:n],
                                      (q - .45*y)[:n], [(126, .2, 0)], 0, probe_scale=.25)
            self.assertEqual(fit.valid, valid)
            self.assertAlmostEqual(fit.recommended_scale, .7 if valid else 0., delta=.05)

    def test_live_monitor_raises_during_sweep(self):
        policy = Mock()
        policy._policy.tracking = policy._policy.urdf_ripple = None

        def send(*args, _on_feedback, **kwargs):
            zero = np.zeros(6)
            _on_feedback(0., zero, zero, zero, zero, zero)
            _on_feedback(.01, zero, zero, zero, np.full(6, 5.), zero)
            self.fail("continued after excessive torque step")

        policy.follow_joint_trajectory.side_effect = send
        with self.assertRaisesRegex(RuntimeError, "力矩突变"):
            tune["_record_sweep"](policy, [], speed_rad_s=.1, j_idx=2, effort_limit=10.)

    def test_stage_2a_does_not_escalate_on_weak_response_or_continue_on_alarm(self):
        cfg = load_config(synthetic_profile(self))
        est = estimate_initial_mit(cfg)
        policy = Mock()
        policy._policy.tracking = None
        policy._policy.urdf_ripple.joint_harmonics.return_value = [(126., .2, 0.)]
        data = np.zeros(10)
        recorder = Mock(return_value=(True, data, data, data, data, data, ""))
        kwargs = dict(fscale_init=[.5]*6, rscale_init=[1.]*6, rlead_init=[.005]*6,
                      dynamics=SimpleNamespace(gravity=lambda q: q), record_sweep_fn=recorder,
                      settle_s=0., verbose=False)
        args = (policy, cfg, est, np.zeros(6), [0], tune["ARM_TUNE_PRESETS"]["rs"])
        _, scale, lead, *_ = tune["run_stage_2a"](*args, **kwargs)
        self.assertEqual((scale[0], lead[0]), (0., 0.))
        self.assertEqual(recorder.call_count, 3)
        recorder.reset_mock()
        recorder.return_value = (True, data, data, data, data, data, "alarm")
        with self.assertRaisesRegex(RuntimeError, "alarm"):
            tune["run_stage_2a"](*args, **kwargs)
        self.assertEqual(recorder.call_count, 1)
