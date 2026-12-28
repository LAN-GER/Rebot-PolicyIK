"""Unit tests for the two-stage automatic MIT gain & friction tuner."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from rebot_policyik_sdk.mit_autotune import (
    MOTOR_SPECS,
    analyze_friction_sweep,
    analyze_ripple_pair,
    check_trial_safety_sample,
    combine_trial_metrics,
    estimate_initial_mit,
    evaluate_trial_telemetry,
    plan_kd_candidates,
    plan_kp_candidates,
    scale_kd_for_kp,
    update_profile_yaml,
)


class MITAutoTuneTests(unittest.TestCase):
    def test_offline_estimate_rs_and_dm_within_bounds(self):
        for cfg_name, expected_rate in (("rebotarm_rs.yaml", 250), ("rebotarm_dm.yaml", 200)):
            cfg = load_config(cfg_name)
            est = estimate_initial_mit(cfg)
            self.assertEqual(est.recommended_rate, expected_rate)
            self.assertEqual(len(est.joints), 6)
            for j in est.joints:
                spec = MOTOR_SPECS[j.model]
                self.assertGreater(j.inertia_eff, 0.0)
                self.assertGreaterEqual(j.kp, spec.kp_min)
                self.assertLessEqual(j.kp, spec.kp_max)
                self.assertGreaterEqual(j.kd, spec.kd_min)
                self.assertLessEqual(j.kd, min(spec.kd_max, spec.wire_kd_max + spec.host_kd_extra_max))
                self.assertGreater(j.fn_hz, 1.0)
                self.assertGreater(j.zeta, 0.3)

    def test_analyze_friction_sweep_stribeck_and_overcomp_guard(self):
        t = np.linspace(0.0, 8.0, 800)
        # Slow (6 deg/s) and medium (20 deg/s) bidirectional velocity profile
        dq = np.concatenate([
            np.full(200, np.deg2rad(5.0)),
            np.full(200, np.deg2rad(-5.0)),
            np.full(200, np.deg2rad(20.0)),
            np.full(200, np.deg2rad(-20.0)),
        ])
        q = np.cumsum(dq) * 0.01
        grav = np.full_like(q, -5.0)

        # Case 1: J2 where URDF overestimates friction (0.81 Nm) vs real (0.56 Nm) -> must NOT overcompensate.
        tau_j2 = grav + 0.56 * np.sign(dq)
        fit_j2 = analyze_friction_sweep(t, q, dq, tau_j2, grav, fc_model=0.81, joint_index=1, effort_limit=27.0)
        self.assertTrue(fit_j2.valid)
        self.assertAlmostEqual(fit_j2.fc_mean, 0.56, delta=0.05)
        self.assertLessEqual(fit_j2.recommended_scale * 0.81, 0.56 * 0.85)

        # Case 2: J3 with Stribeck negative slope (1.59 Nm slow -> 1.41 Nm fast) and URDF 1.39 Nm.
        fc_inst = np.where(np.abs(dq) < np.deg2rad(10.0), 1.59, 1.41)
        tau_j3 = grav + 0.12 + fc_inst * np.sign(dq)
        fit_j3 = analyze_friction_sweep(t, q, dq, tau_j3, grav, fc_model=1.39, joint_index=2, effort_limit=27.0)
        self.assertTrue(fit_j3.valid)
        self.assertGreater(fit_j3.stribeck_drop_nm, 0.12)
        self.assertGreater(fit_j3.recommended_stribeck_boost, 0.05)
        self.assertTrue(any("Stribeck" in w for w in fit_j3.warnings))
        self.assertGreaterEqual(fit_j3.recommended_scale, 0.85)
        self.assertLessEqual(fit_j3.recommended_scale, 0.90)

    def test_evaluate_trial_telemetry_prefers_smooth_and_rejects_buzz(self):
        t = np.linspace(0.0, 4.0, 400)
        q_ref = np.deg2rad(15.0) * np.sin(2.0 * np.pi * 0.25 * t)
        dq_ref = np.gradient(q_ref, t[1] - t[0])

        # Clean baseline vs 3 Hz position wobble vs 25 Hz position buzz (even with noisy dq!)
        q_clean = q_ref - np.deg2rad(0.20) + np.deg2rad(0.015) * np.sin(2.0 * np.pi * 3.0 * t)
        tau_clean = -5.0 + 0.02 * np.sin(2.0 * np.pi * 3.0 * t)
        # Inject massive RS-like velocity sensor noise — position-based scorer must stay immune!
        dq_noisy = dq_ref + np.deg2rad(6.0) * np.sin(2.0 * np.pi * 29.0 * t)
        m_clean = evaluate_trial_telemetry(
            t, q_ref, q_clean, dq_noisy, tau_clean, 0.45, 2, "4340P", kp=280, kd=11.0
        )

        # Higher kp with smaller DC lag (0.10 deg) but 3 Hz ringing (0.08 deg) must score WORSE than clean!
        q_ring = q_ref - np.deg2rad(0.10) + np.deg2rad(0.08) * np.sin(2.0 * np.pi * 3.0 * t)
        m_ring = evaluate_trial_telemetry(
            t, q_ref, q_ring, dq_ref, tau_clean, 0.45, 2, "4340P",
            kp=350, kd=8.0, baseline=m_clean,
        )
        self.assertLess(m_clean.cost, m_ring.cost)

        # Severe 25 Hz buzz must fail the safety ceiling
        q_buzz = q_ref - np.deg2rad(0.20) + np.deg2rad(0.03) * np.sin(2.0 * np.pi * 25.0 * t)
        tau_buzz = -5.0 + 0.45 * np.sin(2.0 * np.pi * 25.0 * t)
        m_buzz = evaluate_trial_telemetry(
            t, q_ref, q_buzz, dq_ref, tau_buzz, 0.45, 2, "4340P",
            kp=350, kd=13.0, baseline=m_clean,
        )
        self.assertFalse(m_buzz.safe)
        self.assertTrue(len(m_buzz.safety_reason) > 0)

    def test_check_trial_safety_sample_and_candidate_planners(self):
        ok, _ = check_trial_safety_sample(0.3, 4.0, 3.8, 0.4, 27.0)
        self.assertTrue(ok)
        ok, why = check_trial_safety_sample(2.0, 4.0, 3.8, 0.4, 27.0)
        self.assertFalse(ok)
        self.assertIn("速度", why)
        ok, why = check_trial_safety_sample(0.3, 18.0, 4.0, 0.4, 27.0)
        self.assertFalse(ok)
        self.assertIn("突变", why)

        for model in MOTOR_SPECS:
            spec = MOTOR_SPECS[model]
            lows, highs = plan_kp_candidates(0.5 * (spec.kp_min + spec.kp_max), model)
            for v in lows + highs:
                self.assertGreaterEqual(v, spec.kp_min)
                self.assertLessEqual(v, spec.kp_max)
            d_lows, d_highs = plan_kd_candidates(0.5 * (spec.kd_min + spec.kd_max), 100.0, 0.1, model)
            kd_cap = min(spec.kd_max, spec.wire_kd_max + spec.host_kd_extra_max)
            for v in d_lows + d_highs:
                self.assertGreaterEqual(v, spec.kd_min)
                self.assertLessEqual(v, kd_cap)

        # Damping-ratio envelope guards: heavy DM J2 (I=0.49) stays within kp<=260 and min_zeta,
        # and light DM-4310 J5 (I=0.0185) cannot probe overdamped kd=3.5 that causes 16.7 Hz chatter.
        _, j2_highs = plan_kp_candidates(210.0, "4340P", inertia_eff=0.4937)
        self.assertTrue(all(kp_try <= 260.0 for kp_try in j2_highs))
        for kp_try in j2_highs:
            kd_max_safe = min(MOTOR_SPECS["4340P"].kd_max,
                              MOTOR_SPECS["4340P"].wire_kd_max + MOTOR_SPECS["4340P"].host_kd_extra_max)
            zeta_max = kd_max_safe / (2.0 * np.sqrt(kp_try * 0.4937))
            self.assertGreaterEqual(zeta_max, MOTOR_SPECS["4340P"].min_zeta - 0.02)
        _, j5_kd_highs = plan_kd_candidates(2.0, 65.0, 0.0185, "4310")
        for kd_try in j5_kd_highs:
            self.assertLessEqual(kd_try, 3.2)
        kd_scaled = scale_kd_for_kp(2.0, 65.0, 75.0, "4310", inertia_eff=0.0185)
        self.assertLessEqual(kd_scaled, 3.3)

    def test_dm_4310_velocity_buzz_guard_and_dual_speed_combine(self):
        t = np.linspace(0.0, 4.0, 400)
        q_ref = np.deg2rad(15.0) * np.sin(2.0 * np.pi * 0.25 * t)
        dq_ref = np.gradient(q_ref, t[1] - t[0])
        q_meas = q_ref - np.deg2rad(0.15)
        tau = np.full_like(t, 0.1)
        base = evaluate_trial_telemetry(t, q_ref, q_meas, dq_ref, tau, 0.18, 4, "4310", kp=75, kd=1.8)
        self.assertTrue(base.safe)
        # Inject 16.7 Hz overdamped 4310 velocity chatter (±8 deg/s): must fail safety on 4310.
        dq_chatter = dq_ref + np.deg2rad(8.0) * np.sin(2.0 * np.pi * 16.7 * t)
        bad = evaluate_trial_telemetry(t, q_ref, q_meas, dq_chatter, tau, 0.18, 4, "4310",
                                       kp=75, kd=3.5, baseline=base)
        self.assertFalse(bad.safe)
        self.assertIn("速度颤振", bad.safety_reason)
        # Same noisy dq on RS rs-06 must stay immune (position-only scoring).
        rs_base = evaluate_trial_telemetry(t, q_ref, q_meas, dq_ref, tau, 0.35, 0, "rs-06", kp=150, kd=14.0)
        rs_noisy = evaluate_trial_telemetry(t, q_ref, q_meas, dq_chatter, tau, 0.35, 0, "rs-06",
                                            kp=150, kd=14.0, baseline=rs_base)
        self.assertTrue(rs_noisy.safe)
        # Dual-speed combine merges costs by weight and propagates unsafe flag.
        merged_ok = combine_trial_metrics([base, rs_base], weights=[0.55, 0.45])
        self.assertTrue(merged_ok.safe)
        self.assertAlmostEqual(merged_ok.cost, 0.55 * base.cost + 0.45 * rs_base.cost, places=6)
        merged_bad = combine_trial_metrics([base, bad], weights=[0.55, 0.45])
        self.assertFalse(merged_bad.safe)

    def test_update_profile_yaml_preserves_comments_and_reloads(self):
        cfg_dir = DEFAULT_CONFIG.parent
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Symlink models and calibration directories so relative URDF/calibration paths resolve
            (tmp_dir / "models").symlink_to(cfg_dir.parent / "models")
            sub = tmp_dir / "config"
            sub.mkdir()
            (sub / "rs_calibration").symlink_to(cfg_dir / "rs_calibration")
            (sub / "dm_calibration").symlink_to(cfg_dir / "dm_calibration")

            # DM profile with 6-element friction_scale
            dm_copy = sub / "rebotarm_dm.yaml"
            copyfile(cfg_dir / "rebotarm_dm.yaml", dm_copy)
            update_profile_yaml(
                dm_copy,
                kp=[230, 290, 340, 62, 46, 36],
                kd=[10.0, 10.5, 11.0, 4.3, 2.7, 2.4],
                friction_scale=[0.65, 0.45, 0.80, 0.50, 0.55, 0.55],
                rate=200,
                backup=True,
            )
            self.assertTrue(dm_copy.with_suffix(".yaml.bak").is_file())
            self.assertIn("#", dm_copy.read_text(encoding="utf-8"))
            reloaded = load_config(dm_copy)
            self.assertEqual([j.kp for j in reloaded.joints], [230, 290, 340, 62, 46, 36])
            self.assertEqual([j.kd for j in reloaded.joints], [10.0, 10.5, 11.0, 4.3, 2.7, 2.4])
            self.assertEqual(reloaded.friction_scale, (0.65, 0.45, 0.80, 0.50, 0.55, 0.55))

            # RS profile with scalar friction_scale, per-harmonic ripple_scale, and ripple_lead_s
            rs_copy = sub / "rebotarm_rs.yaml"
            copyfile(cfg_dir / "rebotarm_rs.yaml", rs_copy)
            update_profile_yaml(
                rs_copy,
                kp=[125, 175, 185, 95, 85, 70],
                kd=[8.0, 15.5, 16.5, 6.5, 4.8, 2.6],
                friction_scale=0.30,
                ripple_scale=[0.70, 0.75, [0.55, 0.55], [1.00, 0.65], [0.90, 0.45], 0.80],
                ripple_lead_s=[0.003, 0.003, 0.0035, 0.0065, 0.007, 0.003],
                backup=True,
            )
            reloaded_rs = load_config(rs_copy)
            self.assertEqual([j.kp for j in reloaded_rs.joints], [125, 175, 185, 95, 85, 70])
            self.assertAlmostEqual(reloaded_rs.friction_scale, 0.30, places=6)
            # Identical harmonic entries [0.55, 0.55] collapse to scalar 0.55; distinct ones stay tuples.
            self.assertEqual(
                reloaded_rs.ripple_scale,
                (0.70, 0.75, 0.55, (1.00, 0.65), (0.90, 0.45), 0.80),
            )
            self.assertEqual(
                reloaded_rs.ripple_lead_s,
                (0.003, 0.003, 0.0035, 0.0065, 0.007, 0.003),
            )

    def test_live_set_mit_gains_and_friction_scale_on_controller(self):
        from time import sleep
        from unittest.mock import patch
        from uuid import uuid4
        from rebot_policyik.sdk_shadow_plant import Plant
        from rebot_policyik_sdk.controller import PolicyIK

        dm_cfg = load_config("rebotarm_dm.yaml")
        q0 = np.deg2rad(dm_cfg.home_deg)
        plant = Plant(q0, np.zeros(6), dm_cfg.rate, dm_cfg)
        j3 = plant.handles[2]
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver, patch.object(
            j3, "send_mit", wraps=j3.send_mit
        ) as send_j3:
            driver.from_dm_serial.return_value.add_damiao_motor.side_effect = lambda i, *_: plant.handles[i - 1]
            arm = PolicyIK(config_path="rebotarm_dm.yaml")
            arm._bus.channel = "dm-autotune-" + uuid4().hex
            try:
                arm.start()
                new_kp = [200.0, 260.0, 310.0, 60.0, 44.0, 34.0]
                new_kd = [9.5, 10.0, 10.5, 4.0, 2.6, 2.2]
                arm.set_mit_gains(new_kp, new_kd)
                arm.set_friction_scale([0.6, 0.4, 0.8, 0.5, 0.5, 0.5])
                arm.set_ripple_scale([0.7, 0.75, 0.55, [0.95, 0.6], 1.0, 0.8])
                arm.set_ripple_lead_s([0.002, 0.002, 0.003, 0.006, 0.007, 0.002])
                sleep(0.05)
                self.assertEqual([j.kp for j in arm.hardware_config.joints], new_kp)
                self.assertEqual([j.kd for j in arm._bus.joints], new_kd)
                self.assertEqual(arm.hardware_config.friction_scale, (0.6, 0.4, 0.8, 0.5, 0.5, 0.5))
                self.assertEqual(arm.hardware_config.ripple_scale, (0.7, 0.75, 0.55, (0.95, 0.6), 1.0, 0.8))
                self.assertEqual(arm.hardware_config.ripple_lead_s, (0.002, 0.002, 0.003, 0.006, 0.007, 0.002))
                # Confirm the latest wire MIT packet on J3 actually carries the updated kp/kd.
                last_args = send_j3.call_args_list[-1].args
                self.assertEqual(last_args[2], 310.0)
                self.assertEqual(last_args[3], 10.5)
                with self.assertRaises(ValueError):
                    arm.set_mit_gains([-1.0] * 6, new_kd)
                with self.assertRaises(ValueError):
                    arm.set_friction_scale(1.5)
                with self.assertRaises(ValueError):
                    arm.set_ripple_scale([0.5, -0.1, 0.5, 0.5, 0.5, 0.5])
                with self.assertRaises(ValueError):
                    arm.set_ripple_scale([0.5, 0.5, 0.5, [1.2, 0.5], 0.5, 0.5])
                with self.assertRaises(ValueError):
                    arm.set_ripple_lead_s(0.05)
            finally:
                arm.end(home=False)

    def test_analyze_ripple_pair_recovers_multiharmonic_scale_and_phase_lead(self):
        def sim_closed_loop(r_scales, true_scales, harmonics, kp=125.0, kd=6.0, i_eff=0.03,
                            delay_steps=2, static_phase_rad=0.0, seed=0):
            rng = np.random.default_rng(seed)
            dt = 0.004
            v = np.deg2rad(15.0)
            amp = np.deg2rad(22.0)

            def seg(q0, q1):
                n = int(abs(q1 - q0) / v * 1.25 / dt)
                s = np.linspace(0.0, 1.0, n, endpoint=False)
                p = 10 * s**3 - 15 * s**4 + 6 * s**5
                return q0 + (q1 - q0) * p

            qr = np.concatenate([seg(0.0, amp), seg(amp, -amp), seg(-amp, 0.0)])
            t = np.arange(len(qr)) * dt
            vr = np.gradient(qr, dt)
            ff_buf = [0.0] * delay_steps
            q, dq = 0.0, 0.0
            qm = np.zeros_like(qr)
            for i in range(len(qr)):
                ff_now = sum(
                    rs * (c * np.cos(k * q) + s * np.sin(k * q))
                    for rs, (k, c, s) in zip(r_scales, harmonics)
                )
                if delay_steps > 0:
                    ff_buf.append(ff_now)
                    ff_del = ff_buf.pop(0)
                else:
                    ff_del = ff_now
                tau_cog = sum(
                    ts * (c * np.cos(k * q + static_phase_rad) + s * np.sin(k * q + static_phase_rad))
                    for ts, (k, c, s) in zip(true_scales, harmonics)
                )
                tau_motor = ff_del + kp * (qr[i] - q) + kd * (vr[i] - dq)
                dq += ((tau_motor - tau_cog - 0.10 * np.tanh(dq / 0.04)) / i_eff) * dt
                q += dq * dt
                qm[i] = q + np.deg2rad(0.002) * rng.standard_normal()
            return t, qr, qm

        # 1. J4/J5-like two harmonics (k=140 at 0.55x, k=240 at 0.95x) with 8 ms (2-tick) bus lag.
        harms_2 = [(140.0, 0.075, 0.0), (240.0, 0.125, 0.0)]
        s0 = sim_closed_loop([0.0, 0.0], [0.55, 0.95], harms_2, delay_steps=2, seed=1)
        s1 = sim_closed_loop([1.0, 1.0], [0.55, 0.95], harms_2, delay_steps=2, seed=2)
        fit = analyze_ripple_pair(*s0, *s1, harms_2, joint_index=4, max_lead_s=0.012)
        self.assertTrue(fit.valid)
        self.assertIsInstance(fit.recommended_scale, tuple)
        self.assertAlmostEqual(fit.harmonic_scales[0], 0.55, delta=0.10)
        self.assertAlmostEqual(fit.harmonic_scales[1], 0.95, delta=0.10)
        self.assertGreaterEqual(fit.recommended_lead_s, 0.004)
        self.assertLessEqual(fit.recommended_lead_s, 0.011)
        self.assertLess(fit.err_opt_deg, 0.30 * fit.err0_deg)
        self.assertEqual(fit.warnings, ())
        # Default max_lead_s=0.005 caps phase lead to true physical bus transport delay (<= 5 ms).
        fit_capped = analyze_ripple_pair(*s0, *s1, harms_2, joint_index=4)
        self.assertLessEqual(fit_capped.recommended_lead_s, 0.005)

        # 2. Equal scales collapse to a clean scalar float; static phase error with 0 delay does NOT invent lead.
        s0_eq = sim_closed_loop([0.0, 0.0], [0.75, 0.75], harms_2, delay_steps=0,
                                static_phase_rad=np.deg2rad(20.0), seed=3)
        s1_eq = sim_closed_loop([1.0, 1.0], [0.75, 0.75], harms_2, delay_steps=0,
                                static_phase_rad=np.deg2rad(20.0), seed=4)
        fit_eq = analyze_ripple_pair(*s0_eq, *s1_eq, harms_2, joint_index=3)
        self.assertTrue(fit_eq.valid)
        self.assertIsInstance(fit_eq.recommended_scale, float)
        self.assertLessEqual(fit_eq.recommended_lead_s, 0.0025)

        # 3. Mixed healthy primary + anti-phase secondary harmonic mutes ONLY the bad harmonic.
        m0 = sim_closed_loop([0.0, 0.0], [-0.70, 0.90], harms_2, delay_steps=1, seed=5)
        m1 = sim_closed_loop([1.0, 1.0], [-0.70, 0.90], harms_2, delay_steps=1, seed=6)
        fit_mix = analyze_ripple_pair(*m0, *m1, harms_2, joint_index=4)
        self.assertTrue(fit_mix.valid)
        self.assertEqual(fit_mix.harmonic_scales[0], 0.0)
        self.assertGreater(fit_mix.harmonic_scales[1], 0.75)
        self.assertTrue(any("k=140" in w for w in fit_mix.warnings))

        # 4. Fully anti-phase joint mutes to scalar 0.0 with re-calibration warning.
        harms_1 = [(126.0, 0.80, 0.0)]
        a0 = sim_closed_loop([0.0], [-0.75], harms_1, kp=220.0, kd=22.0, i_eff=0.35, delay_steps=1, seed=7)
        a1 = sim_closed_loop([1.0], [-0.75], harms_1, kp=220.0, kd=22.0, i_eff=0.35, delay_steps=1, seed=8)
        bad = analyze_ripple_pair(*a0, *a1, harms_1, joint_index=0)
        self.assertTrue(bad.valid)
        self.assertEqual(bad.recommended_scale, 0.0)
        self.assertEqual(bad.recommended_lead_s, 0.0)
        self.assertTrue(any("13_ripple_calibrate" in w for w in bad.warnings))

        # 5. Zero modeled ripple returns valid=False.
        empty = analyze_ripple_pair(*a0, *a1, [], joint_index=1)
        self.assertFalse(empty.valid)

    def test_stage_2a_end_to_end_workflow_on_shadow_plant(self):
        import importlib.util
        from unittest.mock import patch
        from uuid import uuid4
        import pinocchio as pin
        from rebot_policyik.sdk_shadow_plant import Plant
        from rebot_policyik_sdk.controller import PolicyIK
        from rebot_policyik_sdk.rs_tracking import load_urdf_ripple

        spec = importlib.util.spec_from_file_location(
            "ex14_mit_autotune",
            Path(__file__).resolve().parents[1] / "examples/14_mit_autotune.py",
        )
        ex14 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex14)

        rs_cfg = load_config("rebotarm_rs.yaml")
        est = estimate_initial_mit(rs_cfg)
        q_base = np.deg2rad([0.0, 45.0, 60.0, 0.0, 0.0, 0.0])
        plant = Plant(q_base, np.zeros(6), rs_cfg.rate, rs_cfg)
        # Scale the plant's physical cogging on J3 (joint index 2) to 0.65x of static URDF fit.
        true_rip = load_urdf_ripple(rs_cfg.gravity_urdf, ripple_scale=[1.0, 1.0, 0.65, 1.0, 1.0, 1.0])
        plant.ripple = true_rip.torque

        dyn_model = pin.buildModelFromUrdf(str(rs_cfg.gravity_urdf))
        dyn_data = dyn_model.createData()
        preset = dict(
            base_pose_deg=[0.0, 45.0, 60.0, 0.0, 0.0, 0.0],
            friction_amp_deg=[12.0, 12.0, 14.0, 12.0, 12.0, 12.0],
            gain_amp_deg=[10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        )

        scale_history = []
        with patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            driver.return_value.add_robstride_motor.side_effect = lambda i, *_: plant.handles[i - 1]
            arm = PolicyIK(config_path="rebotarm_rs.yaml", max_joint_speed=np.deg2rad(45.0))
            arm._bus.channel = "rs-stage2a-" + uuid4().hex
            orig_set_rscale = arm.set_ripple_scale

            def spy_set_rscale(val):
                if isinstance(val, (list, tuple)):
                    scale_history.append(val[2])
                else:
                    scale_history.append(val)
                return orig_set_rscale(val)

            arm.set_ripple_scale = spy_set_rscale
            try:
                arm.start()
                fscales, rscales, rleads, f_res, r_res, _ = ex14.run_stage_2a(
                    arm, rs_cfg, est, q_base, [2], preset,
                    fscale_init=[0.4, 0.5, 0.9, 0.8, 0.65, 0.4],
                    rscale_init=[0.8, 0.65, 1.0, 1.0, 0.85, 1.0],
                    rlead_init=[0.0] * 6,
                    dyn_model=dyn_model, dyn_data=dyn_data,
                    settle_s=0.0, verbose=False,
                )
                # Verify exact Stage 2A order: r=0 -> r=1 -> apply fitted rscale -> slow friction -> final apply.
                self.assertGreaterEqual(len(scale_history), 3)
                self.assertEqual(scale_history[0], 0.0)
                self.assertEqual(scale_history[1], 1.0)
                self.assertIn(2, r_res)
                self.assertTrue(r_res[2].valid)
                self.assertAlmostEqual(float(rscales[2]), 0.65, delta=0.10)
                self.assertEqual(scale_history[2], rscales[2])
                self.assertIn(2, f_res)
                self.assertTrue(f_res[2].valid)
                self.assertGreater(fscales[2], 0.0)
            finally:
                arm.end(home=False)

    def test_tracking_lag_guard_and_imu_stream_parsers(self):
        import struct
        import importlib.util
        from pathlib import Path

        # 1. Verify evaluate_trial_telemetry rejects over-softened wrist candidates with degraded tracking lag.
        t = np.linspace(0.0, 2.0, 201)
        q_ref = 0.25 * np.sin(2.0 * np.pi * 0.5 * t)
        dq = np.gradient(q_ref, t)
        tau = 0.2 * np.sign(dq)
        base = evaluate_trial_telemetry(t, q_ref, q_ref - np.deg2rad(0.14), dq, tau, 0.20, 4, "rs-00", kp=120.0, kd=5.3)
        self.assertTrue(base.safe)
        soft = evaluate_trial_telemetry(
            t, q_ref, q_ref - np.deg2rad(0.26), dq, tau, 0.20, 4, "rs-00", kp=75.0, kd=4.0, baseline=base
        )
        self.assertFalse(soft.safe)
        self.assertIn("跟踪滞后", soft.safety_reason)

        # 2. Verify tools/imu_vibration_diag.py parses both Yesense (0x59 0x53) and HiPNUC/N300PRO (0x5A 0xA5).
        tool_path = Path(__file__).resolve().parent.parent / "tools" / "imu_vibration_diag.py"
        spec = importlib.util.spec_from_file_location("imu_vibration_diag", tool_path)
        imu_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(imu_mod)

        # Build a valid Yesense frame
        pay_y = (
            struct.pack("<BBiii", 0x10, 12, 0, 0, 9806650)
            + struct.pack("<BBiii", 0x20, 12, 1000000, -500000, 250000)
        )
        body_y = struct.pack("<HB", 42, len(pay_y)) + pay_y
        ck1 = ck2 = 0
        for b in body_y:
            ck1 = (ck1 + b) & 0xFF
            ck2 = (ck2 + ck1) & 0xFF
        buf_y = bytearray(b"\x59\x53" + body_y + bytes([ck1, ck2]))
        fy = imu_mod.parse_yesense_stream(buf_y)
        self.assertEqual(len(fy), 1)
        self.assertAlmostEqual(fy[0]["az"], 9.80665, places=4)
        self.assertAlmostEqual(fy[0]["gx"], 1.0, places=4)

        # Build a valid HiPNUC 0x91 frame
        pay_h = bytearray(76)
        pay_h[0] = 0x91
        struct.pack_into("<I", pay_h, 8, 1234)
        struct.pack_into("<3f", pay_h, 12, 0.0, 0.0, 1.0)
        struct.pack_into("<3f", pay_h, 24, 2.5, -1.5, 0.5)
        struct.pack_into("<3f", pay_h, 48, 1.0, -2.0, 3.0)
        hdr_h = struct.pack("<2BH", 0x5A, 0xA5, len(pay_h))
        crc_h = imu_mod._crc16_hipnuc(hdr_h + bytes(pay_h))
        buf_h = bytearray(hdr_h + struct.pack("<H", crc_h) + bytes(pay_h))
        fh = imu_mod.parse_hipnuc_stream(buf_h)
        self.assertEqual(len(fh), 1)
        self.assertAlmostEqual(fh[0]["az"], 9.80665, places=4)
        self.assertAlmostEqual(fh[0]["gx"], 2.5, places=4)


if __name__ == "__main__":
    unittest.main()
