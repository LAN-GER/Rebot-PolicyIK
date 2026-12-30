"""B601-RS / B601-DM 两阶段辨识参数 MIT 自动调参工具。

阶段 1（纯离线物理初值，`--offline-only` 可独立运行）：
  根据单辨识 URDF 与电机型号规格，自动计算等效惯量 I_eff、末端雅可比力臂、
  库仑摩擦抗扰下界与临界阻尼比（含 Stribeck 阻尼裕度与阻尼比上下界保护），
  生成零风险初始 kp / kd、friction_scale 与锁相频率。

阶段 2（真机安全闭环寻优，默认连机执行）：
  2A. 分轴双向多速摩擦校验：实测每轴真实库仑/Stribeck 摩擦与重力偏置，
      自动计算安全且贴近上限的 friction_scale，并检测走线拉扯、Stribeck 负斜率或负载偏差；
  2B. 分轴解耦双速闭环寻优：在无碰撞安全姿态下逐轴运行低速（防 Stribeck 黏滑/齿槽）+
      中速（动态刚度与共振）双速 C2 样条激励，在物理阻尼比 [min_zeta, max_zeta] 窗口内对称寻优，
      按多频段末端抖动（1.5–6 / 6–15 / 15–40 Hz）+ 小惯量高频速度颤振护栏综合打分，
      寻优完成后自动备份并写回对应配置文件。
"""

from math import radians, sqrt
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np
import pinocchio as pin

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device, run_console_session
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, JOINTS, config_path as resolve_config_path, load_config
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
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


ARM_TUNE_PRESETS = {
    "rs": dict(
        base_pose_deg=[0.0, 45.0, 60.0, 0.0, 0.0, 0.0],
        friction_amp_deg=[24.0, 16.0, 16.0, 24.0, 24.0, 24.0],
        gain_amp_deg=[18.0, 12.0, 12.0, 18.0, 18.0, 18.0],
    ),
    "dm": dict(
        base_pose_deg=[0.0, -45.0, -60.0, 0.0, 0.0, 0.0],
        friction_amp_deg=[24.0, 16.0, 16.0, 24.0, 24.0, 24.0],
        gain_amp_deg=[18.0, 12.0, 12.0, 18.0, 18.0, 18.0],
    ),
}
HOME_SPEED_DEG_S = 45.0


def _resolve_target_yaml(cfg_arg):
    """Resolve the underlying hardware YAML (following hardware_yaml selector if needed)."""
    import yaml

    path = resolve_config_path(cfg_arg)
    visited = set()
    while True:
        if path in visited:
            raise ValueError(f"Circular hardware_yaml reference at {path}")
        visited.add(path)
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "hardware_yaml" not in raw:
            return path
        path = (path.parent / raw["hardware_yaml"]).resolve()


def _make_single_axis_sweep(q_base, j_idx, amp_rad, *, cycles=1, points_per_cycle=60):
    """Build a dense C-infinity sinusoidal single-axis sweep strictly within ±amp_rad."""
    s = np.linspace(0.0, float(cycles), int(cycles * points_per_cycle) + 1)
    pts = np.tile(np.asarray(q_base, dtype=float), (len(s), 1))
    pts[:, j_idx] += amp_rad * np.sin(2.0 * np.pi * s)
    return pts


def _verify_sweeps_offline(policy, q_base, preset, joints):
    """Verify base pose and every single-axis friction/gain sweep are collision-free."""
    planner = policy._geometry.planner
    planner.sync()
    if not planner.valid(q_base):
        raise RuntimeError("自动调参基准姿态碰撞或超限 / Autotune base pose invalid or in collision")
    for j_idx in joints:
        for amp_deg in (preset["friction_amp_deg"][j_idx], preset["gain_amp_deg"][j_idx]):
            amp = radians(amp_deg)
            q_lo = q_base.copy(); q_lo[j_idx] -= amp
            q_hi = q_base.copy(); q_hi[j_idx] += amp
            if not (planner.valid(q_lo) and planner.valid(q_hi)
                    and planner.edge_valid(q_base, q_lo)
                    and planner.edge_valid(q_lo, q_hi)
                    and planner.edge_valid(q_hi, q_base)):
                raise RuntimeError(
                    f"Offline collision/limit check failed on {JOINTS[j_idx]} (±{amp_deg:.0f}°)"
                )


def _move_to_joint_pose(policy, q_target, *, speed_deg_s=25.0):
    """Move cleanly in joint space via collision-checked planner without PolicyIK fine region."""
    q_start = policy._policy.reference.copy()
    if float(np.max(np.abs(q_start - q_target))) < radians(1.0):
        return True
    with policy._geometry.plan_lock:
        planner = policy._geometry.planner
        planner.sync()
        if planner.edge_valid(q_start, q_target):
            waypoints = [q_start, q_target]
        else:
            waypoints = planner.path_to(q_start, [q_target])
    if not waypoints:
        raise RuntimeError("No collision-free joint path to autotune base posture")
    segs = [np.linspace(a, b, 25, endpoint=False) for a, b in zip(waypoints, waypoints[1:])]
    segs.append(np.asarray(waypoints[-1], dtype=float)[None, :])
    return policy.follow_joint_trajectory(
        np.vstack(segs), speed=radians(speed_deg_s), timeout=30.0,
    )


def _record_sweep(policy, waypoints, *, speed_rad_s, j_idx, effort_limit, monitor_safety=True):
    """Execute one C2 spline sweep while recording telemetry at ~200 Hz with live safety guard."""
    ts, q_refs, q_meass, dqs, taus = [], [], [], [], []
    stop_evt = Event()
    abort_reason = []

    def _sampler():
        t0 = monotonic()
        prev_tau = None
        while not stop_evt.is_set():
            try:
                q_m, dq_m, tau_m = policy.get_joint_state()
                with policy._changed:
                    q_r = policy._policy.reference.copy()
                now = monotonic() - t0
                ts.append(now)
                q_refs.append(float(q_r[j_idx]))
                q_meass.append(float(q_m[j_idx]))
                dqs.append(float(dq_m[j_idx]))
                taus.append(float(tau_m[j_idx]))
                if monitor_safety and not abort_reason:
                    ok, why = check_trial_safety_sample(
                        float(dq_m[j_idx]), float(tau_m[j_idx]), prev_tau, speed_rad_s, effort_limit
                    )
                    if not ok:
                        abort_reason.append(why)
                prev_tau = float(tau_m[j_idx])
            except Exception:
                pass
            sleep(0.005)

    t_thread = Thread(target=_sampler, daemon=True)
    t_thread.start()
    try:
        ok = policy.follow_joint_trajectory(
            waypoints, speed=speed_rad_s, timeout=40.0,
        )
    finally:
        stop_evt.set()
        t_thread.join(timeout=1.0)
    return (
        ok,
        np.asarray(ts, dtype=float),
        np.asarray(q_refs, dtype=float),
        np.asarray(q_meass, dtype=float),
        np.asarray(dqs, dtype=float),
        np.asarray(taus, dtype=float),
        abort_reason[0] if abort_reason else "",
    )


def _effective_ripple_scale(item):
    if isinstance(item, (list, tuple, np.ndarray)):
        return float(np.mean([float(v) for v in item])) if len(item) else 0.0
    return float(item)


def _fmt_rscale_item(item):
    if isinstance(item, (list, tuple, np.ndarray)):
        return "[" + ", ".join(f"{float(v):.2f}" for v in item) + "]"
    return f"{float(item):.2f}"


def run_stage_2a(policy, cfg, est, q_anchor, selected, preset, *,
                 fscale_init, rscale_init, rlead_init, dyn_model, dyn_data,
                 record_sweep_fn=_record_sweep, settle_s=0.08, verbose=True):
    """Execute Stage 2A per-axis two-point cogging lock-in + phase-lead + Coulomb friction check."""
    rip_obj = (
        policy._policy.tracking.urdf_ripple
        if policy._policy.tracking is not None and policy._policy.tracking.urdf_ripple is not None
        else policy._policy.urdf_ripple
    )
    has_ripple = rip_obj is not None
    axis_scales = list(fscale_init)
    ripple_scales = [list(v) if isinstance(v, (list, tuple)) else float(v) for v in rscale_init]
    ripple_leads = [float(v) for v in rlead_init]
    friction_results = {}
    ripple_results = {}
    warnings = []

    if verbose:
        print("\n=== 阶段 2A：真机分轴摩擦与运行态齿槽比例校验 / Stage 2A Live Friction & Ripple Scale Check ===")

    for j_idx in selected:
        amp_rad = radians(preset["friction_amp_deg"][j_idx])
        spec = MOTOR_SPECS[cfg.joints[j_idx].model]
        pts = _make_single_axis_sweep(q_anchor, j_idx, amp_rad, cycles=1)
        harms = rip_obj.joint_harmonics(j_idx) if has_ripple else []
        joint_ripple = bool(harms) and sqrt(0.5 * sum(c * c + s * s for _, c, s in harms)) >= 0.03
        t_all, q_all, dq_all, tau_all, g_all = [], [], [], [], []
        r_msg = ""

        def _gravity_vec(qm_arr):
            out = []
            for qi in qm_arr:
                q_vec = q_anchor.copy()
                q_vec[j_idx] = qi
                out.append(float(pin.computeGeneralizedGravity(dyn_model, dyn_data, q_vec)[j_idx]))
            return out

        if joint_ripple:
            # Zero both scale and phase lead on j_idx during r=0 and r=1 sweeps for idempotent lock-in.
            lead_zero = list(ripple_leads)
            lead_zero[j_idx] = 0.0
            policy.set_ripple_lead_s(lead_zero)

            r_zero = list(ripple_scales)
            r_zero[j_idx] = 0.0
            policy.set_ripple_scale(r_zero)
            if settle_s > 0.0:
                sleep(settle_s)
            _, ts0, qr0, qm0, dq0, tau0, abort0 = record_sweep_fn(
                policy, pts, speed_rad_s=radians(15.0), j_idx=j_idx,
                effort_limit=spec.effort_limit, monitor_safety=True,
            )
            if abort0:
                warnings.append(f"{JOINTS[j_idx]} 摩擦扫动触发安全告警: {abort0}")

            r_one = list(ripple_scales)
            r_one[j_idx] = 1.0
            policy.set_ripple_scale(r_one)
            if settle_s > 0.0:
                sleep(settle_s)
            _, ts1, qr1, qm1, dq1, tau1, abort1 = record_sweep_fn(
                policy, pts, speed_rad_s=radians(15.0), j_idx=j_idx,
                effort_limit=spec.effort_limit, monitor_safety=True,
            )
            if abort1:
                warnings.append(f"{JOINTS[j_idx]} 齿槽校验扫动触发安全告警: {abort1}")

            rfit = analyze_ripple_pair(ts0, qr0, qm0, ts1, qr1, qm1, harms, j_idx)
            ripple_results[j_idx] = rfit
            warnings.extend(rfit.warnings)
            if rfit.valid:
                ripple_scales[j_idx] = (
                    list(rfit.recommended_scale)
                    if isinstance(rfit.recommended_scale, tuple)
                    else rfit.recommended_scale
                )
                ripple_leads[j_idx] = rfit.recommended_lead_s
                lead_tag = f" lead={rfit.recommended_lead_s * 1000.0:.1f}ms" if rfit.recommended_lead_s > 0.0 else ""
                r_msg = (
                    f" · ripple r*={rfit.alpha:+.2f} cos={rfit.corr:+.2f} "
                    f"({rfit.err0_deg:.3f}°→{rfit.err_opt_deg:.3f}°) -> rscale={_fmt_rscale_item(rfit.recommended_scale)}{lead_tag}"
                )
            policy.set_ripple_scale(ripple_scales)
            policy.set_ripple_lead_s(ripple_leads)
            if settle_s > 0.0:
                sleep(settle_s)

            # Reuse cleaner 15 deg/s sweep for fast friction, then run 6 deg/s with fitted ripple active.
            if _effective_ripple_scale(ripple_scales[j_idx]) >= 0.5:
                ts_f, qm_f, dq_f, tau_f = ts1, qm1, dq1, tau1
            else:
                ts_f, qm_f, dq_f, tau_f = ts0, qm0, dq0, tau0
            _, ts_s, _, qm_s, dq_s, tau_s, abort_s = record_sweep_fn(
                policy, pts, speed_rad_s=radians(6.0), j_idx=j_idx,
                effort_limit=spec.effort_limit, monitor_safety=True,
            )
            if abort_s:
                warnings.append(f"{JOINTS[j_idx]} 摩擦扫动触发安全告警: {abort_s}")
            for ts_i, qm_i, dq_i, tau_i in ((ts_s, qm_s, dq_s, tau_s), (ts_f, qm_f, dq_f, tau_f)):
                g_all.extend(_gravity_vec(qm_i))
                t_all.extend(ts_i.tolist())
                q_all.extend(qm_i.tolist())
                dq_all.extend(dq_i.tolist())
                tau_all.extend(tau_i.tolist())
        else:
            for spd in (6.0, 20.0):
                _, ts, _, qm, dq, tau, abort = record_sweep_fn(
                    policy, pts, speed_rad_s=radians(spd), j_idx=j_idx,
                    effort_limit=spec.effort_limit, monitor_safety=True,
                )
                if abort:
                    warnings.append(f"{JOINTS[j_idx]} 摩擦扫动触发安全告警: {abort}")
                g_all.extend(_gravity_vec(qm))
                t_all.extend(ts.tolist())
                q_all.extend(qm.tolist())
                dq_all.extend(dq.tolist())
                tau_all.extend(tau.tolist())

        fit = analyze_friction_sweep(
            t_all, q_all, dq_all, tau_all, g_all,
            est.joints[j_idx].fc_model, j_idx, spec.effort_limit,
        )
        friction_results[j_idx] = fit
        warnings.extend(fit.warnings)
        if fit.valid:
            axis_scales[j_idx] = fit.recommended_scale
            if verbose:
                print(
                    f"  J{j_idx + 1}: Fc_meas={fit.fc_mean:.3f} Nm (slow={fit.fc_slow:.2f}, fast={fit.fc_fast:.2f}) "
                    f"bias={fit.bias_nm:+.2f} Nm · URDF_Fc={est.joints[j_idx].fc_model:.3f} -> fscale={fit.recommended_scale:.2f}{r_msg}"
                )
        elif verbose:
            print(f"  J{j_idx + 1}: 摩擦回归无效，保持原比例{r_msg}")

    policy.set_friction_scale(axis_scales)
    if verbose:
        print(f"已应用新摩擦前馈比例 / Active friction_scale: {axis_scales}")
    if has_ripple:
        policy.set_ripple_scale(ripple_scales)
        policy.set_ripple_lead_s(ripple_leads)
        if verbose:
            print(f"已应用新运行态齿槽比例 / Active ripple_scale: {ripple_scales}")
            if any(v > 0.0 for v in ripple_leads):
                print(f"已应用齿槽相位提前量 / Active ripple_lead_s: {[round(v, 4) for v in ripple_leads]}")
    return axis_scales, ripple_scales, ripple_leads, friction_results, ripple_results, warnings


def _print_offline_table(cfg, est):
    print(f"\n=== 阶段 1：离线物理估算 / Stage 1 Offline Physics Estimate ({est.arm.upper()}) ===")
    print(f"推荐控制频率 / Recommended rate: {est.recommended_rate} Hz (当前 / current: {int(round(cfg.rate))} Hz)")
    print(f"初始摩擦比例 / Initial friction_scale: {est.friction_scale}")
    print(f"  {'Joint':<7} {'Model':<6} {'I_eff':>7} {'Lever':>6} {'Fc':>6} | {'Cur kp':>6} {'Est kp':>6} | {'Cur kd':>6} {'Est kd':>6} | {'fn':>5} {'ζ':>4}")
    for cur, j in zip(cfg.joints, est.joints):
        print(
            f"  {j.name:<7} {j.model:<6} {j.inertia_eff:7.4f} {j.lever_m:5.3f}m {j.fc_model:5.2f} | "
            f"{cur.kp:6.1f} {j.kp:6.1f} | {cur.kd:6.1f} {j.kd:6.1f} | {j.fn_hz:4.1f}Hz {j.zeta:4.2f}"
        )
    for w in est.warnings:
        print(f"  [注意/Warn] {w}")


def _parse_args():
    p = CommandParser(
        description="B601-RS / B601-DM 两阶段辨识参数 MIT 自动调参工具 / Two-stage calibrated MIT auto-tuner"
    )
    p.add_argument("--config", default=DEFAULT_CONFIG, help="硬件配置 YAML（默认 config/rebotarm.yaml）")
    p.add_argument("--joints", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6],
                   choices=[1, 2, 3, 4, 5, 6], help="要自动调参的关节编号 (1-6，默认全部)")
    p.add_argument("--offline-only", action="store_true",
                   help="仅执行阶段 1 离线物理估算（不连接真机）；配合 --apply 可直接写回配置")
    p.add_argument("--check-only", action="store_true",
                   help="离线估算并校验全部扫动轨迹无碰撞后退出（不连接真机）")
    p.add_argument("--from-current", action="store_true",
                   help="阶段 2B 以当前 YAML 增益为起点寻优（默认以阶段 1 物理初值为起点）")
    p.add_argument("--skip-friction", action="store_true", help="跳过阶段 2A 真机摩擦校验")
    p.add_argument("--skip-gains", action="store_true", help="跳过阶段 2B 真机 kp/kd 闭环寻优")
    p.add_argument("--speed-deg-s", type=float, default=None,
                   help="阶段 2B 中速激励扫动速度 °/s（默认 RS=15°/s, DM=22°/s，范围 10–45）")
    p.add_argument("--single-speed", action="store_true",
                   help="阶段 2B 仅用单速激励（默认对 J1–J3 同时叠加低速 Stribeck/齿槽激励）")
    p.add_argument("--dry-run", action="store_true", help="仅运行并打印结果，不写回 YAML 文件")
    p.add_argument("--apply", action="store_true",
                   help="配合 --offline-only 时将离线估算结果写回 YAML（真机模式默认写回，除非 --dry-run）")
    p.add_argument("--no-backup", action="store_true", help="写回时不创建 .bak 备份")
    add_zero_tolerance_arguments(p)
    args = p.parse_args()
    if args.speed_deg_s is not None and not 10.0 <= args.speed_deg_s <= 45.0:
        p.error("--speed-deg-s must be within 10–45 deg/s")
    return args


def _main():
    args = _parse_args()
    cfg = load_config(args.config)
    if args.speed_deg_s is None:
        args.speed_deg_s = 15.0 if cfg.arm == "rs" else 22.0
    target_yaml = _resolve_target_yaml(args.config)
    est = estimate_initial_mit(cfg)
    _print_offline_table(cfg, est)

    if args.offline_only:
        if args.apply and not args.dry_run:
            update_profile_yaml(
                target_yaml, kp=est.kp, kd=est.kd,
                friction_scale=est.friction_scale, rate=est.recommended_rate,
                backup=not args.no_backup,
            )
            print(f"\n已将离线估算 MIT 参数写入 / Written offline estimate to: {target_yaml}")
        return

    preset = ARM_TUNE_PRESETS[cfg.arm]
    q_base = np.deg2rad(preset["base_pose_deg"])
    selected = sorted(set(j - 1 for j in args.joints))

    quiet_planner()
    arm = RebotArm(
        args.config,
        max_joint_speed=radians(max(45.0, args.speed_deg_s)),
        max_fine_speed=radians(15.0),
        max_home_speed=radians(HOME_SPEED_DEG_S),
        j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
        j3_zero_tolerance_deg=args.j3_zero_tolerance_deg,
    )
    policy = arm.policy
    _verify_sweeps_offline(policy, q_base, preset, selected)

    print_device(policy)
    print(f"目标配置文件 / Target YAML: {target_yaml}")
    print(f"基准安全姿态 / Base pose: {preset['base_pose_deg']}° · 关节 / Joints: {[j + 1 for j in selected]}")
    if args.check_only:
        print("离线校验通过 / Offline autotune sweeps verified (collision-free)")
        return

    # Initialize working parameters
    kp_cur = [float(j.kp) for j in cfg.joints]
    kd_cur = [float(j.kd) for j in cfg.joints]
    kp_work = [kp_cur[i] if (args.from_current or args.skip_gains or i not in selected) else est.kp[i] for i in range(6)]
    kd_work = [kd_cur[i] if (args.from_current or args.skip_gains or i not in selected) else est.kd[i] for i in range(6)]
    if isinstance(cfg.friction_scale, tuple):
        fscale_work = list(cfg.friction_scale)
    else:
        fscale_work = [float(cfg.friction_scale)] * 6
    if isinstance(cfg.ripple_scale, tuple):
        rscale_work = [list(v) if isinstance(v, tuple) else float(v) for v in cfg.ripple_scale]
    else:
        rscale_work = [float(cfg.ripple_scale)] * 6
    if isinstance(cfg.ripple_lead_s, tuple):
        rlead_work = [float(v) for v in cfg.ripple_lead_s]
    else:
        rlead_work = [float(cfg.ripple_lead_s)] * 6
    has_ripple = (
        (policy._policy.tracking is not None and policy._policy.tracking.urdf_ripple is not None)
        or (policy._policy.urdf_ripple is not None)
    )

    dyn_model = pin.buildModelFromUrdf(str(cfg.gravity_urdf))
    dyn_data = dyn_model.createData()
    all_warnings = list(est.warnings)
    friction_results = {}
    ripple_results = {}
    gain_results = {}

    def _run():
        with policy:
            _run_body()

    def _run_body():
        print("\n移动到安全调参姿态 / Moving to safe autotune posture...")
        if not _move_to_joint_pose(policy, q_base, speed_deg_s=25.0):
            raise RuntimeError("未能到达安全调参姿态 / Failed to reach base pose")
        sleep(0.25)
        q_anchor = policy._policy.reference.copy()

        # ---- Stage 2A: Live Friction & Operating-Speed Ripple Scale Verification ----
        nonlocal fscale_work, rscale_work, rlead_work
        if not args.skip_friction:
            fscale_work, rscale_work, rlead_work, f_res, r_res, w_2a = run_stage_2a(
                policy, cfg, est, q_anchor, selected, preset,
                fscale_init=fscale_work, rscale_init=rscale_work, rlead_init=rlead_work,
                dyn_model=dyn_model, dyn_data=dyn_data,
            )
            friction_results.update(f_res)
            ripple_results.update(r_res)
            all_warnings.extend(w_2a)

        # ---- Stage 2B: Per-Axis Closed-Loop Safe Gain Search ----
        if not args.skip_gains:
            slow_deg_s = 8.0 if cfg.arm == "rs" else 6.0
            mode_tag = (
                f"{args.speed_deg_s:.0f}°/s"
                if args.single_speed
                else f"J1–J3 双速 {slow_deg_s:.0f}+{args.speed_deg_s:.0f}°/s / J5 双速 12+28°/s / J4,J6 {args.speed_deg_s:.0f}°/s"
            )
            print(f"\n=== 阶段 2B：真机闭环 MIT 增益自动寻优 / Stage 2B Closed-Loop MIT Search ({mode_tag}) ===")
            policy.set_mit_gains(kp_work, kd_work)
            sleep(0.15)
            for j_idx in selected:
                joint = cfg.joints[j_idx]
                spec = MOTOR_SPECS[joint.model]
                jest = est.joints[j_idx]
                amp_rad = radians(preset["gain_amp_deg"][j_idx])
                pts_med = _make_single_axis_sweep(q_anchor, j_idx, amp_rad, cycles=1)
                spd_med = radians(args.speed_deg_s)
                use_dual = (not args.single_speed) and (j_idx < 3 or j_idx == 4)
                if use_dual:
                    if j_idx == 4:
                        # J5 counter-rotates J1 at up to 40 deg/s on linear Y sweeps; test 12 + 28 deg/s
                        # so Stage 2B never over-softens J5 into yaw-tracking lag.
                        pts_slow = _make_single_axis_sweep(q_anchor, j_idx, radians(min(12.0, preset["gain_amp_deg"][j_idx])), cycles=1)
                        spd_slow = radians(12.0)
                        spd_med = radians(28.0)
                    else:
                        pts_slow = _make_single_axis_sweep(q_anchor, j_idx, radians(min(6.0, preset["gain_amp_deg"][j_idx])), cycles=1)
                        spd_slow = radians(slow_deg_s)

                def _zeta(kp_v, kd_v):
                    return kd_v / (2.0 * sqrt(max(kp_v * jest.inertia_eff, 1e-6)))

                def _eval_pair(kp_try, kd_try, baseline=None):
                    kp_trial = list(kp_work)
                    kd_trial = list(kd_work)
                    kp_trial[j_idx] = float(kp_try)
                    kd_trial[j_idx] = float(kd_try)
                    policy.set_mit_gains(kp_trial, kd_trial)
                    sleep(0.10)
                    runs = [(pts_slow, spd_slow), (pts_med, spd_med)] if use_dual else [(pts_med, spd_med)]
                    sub_metrics = []
                    for pts_i, spd_i in runs:
                        ok, ts, qr, qm, dq, tau, abort = _record_sweep(
                            policy, pts_i, speed_rad_s=spd_i, j_idx=j_idx,
                            effort_limit=spec.effort_limit, monitor_safety=True,
                        )
                        if abort or not ok:
                            policy.set_mit_gains(kp_work, kd_work)
                            reason = abort or "轨迹未完成"
                            return evaluate_trial_telemetry(
                                [], [], [], [], [], jest.lever_m, j_idx, joint.model,
                                kp=kp_try, kd=kd_try, baseline=baseline,
                            ), False, reason
                        m_i = evaluate_trial_telemetry(
                            ts, qr, qm, dq, tau, jest.lever_m, j_idx, joint.model,
                            kp=kp_try, kd=kd_try, baseline=baseline,
                        )
                        sub_metrics.append(m_i)
                        if not m_i.safe:
                            policy.set_mit_gains(kp_work, kd_work)
                            return m_i, False, m_i.safety_reason
                    m = combine_trial_metrics(sub_metrics, weights=[0.55, 0.45]) if len(sub_metrics) == 2 else sub_metrics[0]
                    return m, m.safe, m.safety_reason

                print(f"\n[J{j_idx + 1}/6 · {joint.model}] 评估当前参数 kp={kp_cur[j_idx]:.1f}, kd={kd_cur[j_idx]:.1f} (ζ={_zeta(kp_cur[j_idx], kd_cur[j_idx]):.2f}) 与起点 kp={kp_work[j_idx]:.1f}, kd={kd_work[j_idx]:.1f} (ζ={_zeta(kp_work[j_idx], kd_work[j_idx]):.2f})...")
                cur_m, cur_ok, cur_why = _eval_pair(kp_cur[j_idx], kd_cur[j_idx], baseline=None)
                if cur_ok:
                    print(f"  cur   kp={cur_m.kp:5.1f} kd={cur_m.kd:4.1f} ζ={_zeta(cur_m.kp, cur_m.kd):.2f} | tcp={cur_m.tcp_total_mm:.3f}mm (lo={cur_m.tcp_lo_mm:.3f} mid={cur_m.tcp_mid_mm:.3f} hi={cur_m.tcp_hi_mm:.3f}) err={cur_m.track_rms_deg:.2f}° cost={cur_m.cost:.3f}")
                if abs(kp_work[j_idx] - kp_cur[j_idx]) < 1e-3 and abs(kd_work[j_idx] - kd_cur[j_idx]) < 1e-3:
                    base_m, base_ok, base_why = cur_m, cur_ok, cur_why
                else:
                    base_m, base_ok, base_why = _eval_pair(kp_work[j_idx], kd_work[j_idx], baseline=cur_m if cur_ok else None)
                    if base_ok:
                        print(f"  est   kp={base_m.kp:5.1f} kd={base_m.kd:4.1f} ζ={_zeta(base_m.kp, base_m.kd):.2f} | tcp={base_m.tcp_total_mm:.3f}mm (lo={base_m.tcp_lo_mm:.3f} mid={base_m.tcp_mid_mm:.3f} hi={base_m.tcp_hi_mm:.3f}) err={base_m.track_rms_deg:.2f}° cost={base_m.cost:.3f}")
                if not base_ok and not cur_ok:
                    print(f"  [跳过/Skip] 基线试探失败: {base_why}")
                    all_warnings.append(f"{joint.name}: 基线试探失败 ({base_why})，保留原增益")
                    kp_work[j_idx], kd_work[j_idx] = kp_cur[j_idx], kd_cur[j_idx]
                    policy.set_mit_gains(kp_work, kd_work)
                    continue

                ref_m = cur_m if (cur_ok and (not base_ok or cur_m.cost <= base_m.cost)) else base_m
                best_m = ref_m

                # Phase 1: symmetric coupled (kp, kd) search respecting [min_zeta, max_zeta]
                kp_lows, kp_highs = plan_kp_candidates(best_m.kp, joint.model, inertia_eff=jest.inertia_eff)
                for kp_try in kp_lows:
                    kd_try = scale_kd_for_kp(best_m.kd, best_m.kp, kp_try, joint.model, inertia_eff=jest.inertia_eff)
                    m, ok, why = _eval_pair(kp_try, kd_try, baseline=ref_m)
                    tag = "✓" if (ok and m.cost < best_m.cost) else ("!" if not ok else "·")
                    print(f"  kp-   kp={kp_try:5.1f} kd={kd_try:4.1f} ζ={_zeta(kp_try, kd_try):.2f} | tcp={m.tcp_total_mm:.3f}mm (lo={m.tcp_lo_mm:.3f} mid={m.tcp_mid_mm:.3f} hi={m.tcp_hi_mm:.3f}) err={m.track_rms_deg:.2f}° cost={m.cost:.3f} {tag} {why}")
                    if ok and m.cost < best_m.cost:
                        best_m = m
                    elif not ok:
                        break
                for kp_try in kp_highs:
                    kd_try = scale_kd_for_kp(best_m.kd, best_m.kp, kp_try, joint.model, inertia_eff=jest.inertia_eff)
                    m, ok, why = _eval_pair(kp_try, kd_try, baseline=ref_m)
                    tag = "✓" if (ok and m.cost < best_m.cost) else ("!" if not ok else "·")
                    print(f"  kp+   kp={kp_try:5.1f} kd={kd_try:4.1f} ζ={_zeta(kp_try, kd_try):.2f} | tcp={m.tcp_total_mm:.3f}mm (lo={m.tcp_lo_mm:.3f} mid={m.tcp_mid_mm:.3f} hi={m.tcp_hi_mm:.3f}) err={m.track_rms_deg:.2f}° cost={m.cost:.3f} {tag} {why}")
                    if not ok:
                        break  # Hit stability ceiling — do not probe higher kp
                    if m.cost < best_m.cost:
                        best_m = m
                    else:
                        break

                kp_work[j_idx] = best_m.kp
                # Phase 2: pure kd coordinate search inside [min_zeta, max_zeta]
                kd_lows, kd_highs = plan_kd_candidates(best_m.kd, best_m.kp, jest.inertia_eff, joint.model)
                for kd_try in kd_lows:
                    m, ok, why = _eval_pair(best_m.kp, kd_try, baseline=ref_m)
                    tag = "✓" if (ok and m.cost < best_m.cost) else ("!" if not ok else "·")
                    print(f"  kd-   kp={best_m.kp:5.1f} kd={kd_try:4.1f} ζ={_zeta(best_m.kp, kd_try):.2f} | tcp={m.tcp_total_mm:.3f}mm (lo={m.tcp_lo_mm:.3f} mid={m.tcp_mid_mm:.3f} hi={m.tcp_hi_mm:.3f}) err={m.track_rms_deg:.2f}° cost={m.cost:.3f} {tag} {why}")
                    if ok and m.cost < best_m.cost:
                        best_m = m
                for kd_try in kd_highs:
                    m, ok, why = _eval_pair(best_m.kp, kd_try, baseline=ref_m)
                    tag = "✓" if (ok and m.cost < best_m.cost) else ("!" if not ok else "·")
                    print(f"  kd+   kp={best_m.kp:5.1f} kd={kd_try:4.1f} ζ={_zeta(best_m.kp, kd_try):.2f} | tcp={m.tcp_total_mm:.3f}mm (lo={m.tcp_lo_mm:.3f} mid={m.tcp_mid_mm:.3f} hi={m.tcp_hi_mm:.3f}) err={m.track_rms_deg:.2f}° cost={m.cost:.3f} {tag} {why}")
                    if not ok:
                        break  # Hit high-freq chatter ceiling — stop probing higher kd
                    if m.cost < best_m.cost:
                        best_m = m
                    else:
                        break

                # Regression gate: keep current YAML unless new gains improve cost by >= 5%.
                if cur_ok and best_m.cost >= 0.95 * cur_m.cost:
                    best_m = cur_m
                    kp_work[j_idx], kd_work[j_idx] = kp_cur[j_idx], kd_cur[j_idx]
                    policy.set_mit_gains(kp_work, kd_work)
                    gain_results[j_idx] = (cur_m, best_m)
                    print(f"  ==> J{j_idx + 1} 保留原参数 / Kept current: kp={best_m.kp:.1f}, kd={best_m.kd:.1f} (已接近最优)")
                else:
                    kp_work[j_idx], kd_work[j_idx] = best_m.kp, best_m.kd
                    policy.set_mit_gains(kp_work, kd_work)
                    gain_results[j_idx] = (ref_m, best_m)
                    base_cost = cur_m.cost if cur_ok else ref_m.cost
                    delta_pct = (1.0 - best_m.cost / max(base_cost, 1e-6)) * 100.0
                    print(f"  ==> J{j_idx + 1} 最优: kp={best_m.kp:.1f}, kd={best_m.kd:.1f} (抖动代价降 {delta_pct:+.1f}%, tcp {ref_m.tcp_total_mm:.3f}→{best_m.tcp_total_mm:.3f} mm)")

        # ---- Final Summary & Write-Back ----
        print("\n=== 自动调参结果汇总 / MIT Auto-Tune Summary ===")
        print(f"  kp: {[round(v, 1) for v in kp_cur]}  ->  {[round(v, 1) for v in kp_work]}")
        print(f"  kd: {[round(v, 1) for v in kd_cur]}  ->  {[round(v, 1) for v in kd_work]}")
        print(f"  friction_scale: {cfg.friction_scale}  ->  {fscale_work}")
        if has_ripple and not args.skip_friction:
            print(f"  ripple_scale: {cfg.ripple_scale}  ->  {rscale_work}")
            if any(v > 0.0 for v in rlead_work) or (
                isinstance(cfg.ripple_lead_s, tuple) and any(v > 0.0 for v in cfg.ripple_lead_s)
            ) or (isinstance(cfg.ripple_lead_s, (int, float)) and cfg.ripple_lead_s > 0.0):
                print(f"  ripple_lead_s: {cfg.ripple_lead_s}  ->  {[round(v, 4) for v in rlead_work]}")
        if all_warnings:
            print("  诊断提示 / Diagnostics:")
            for w in all_warnings:
                print(f"    - {w}")

        if args.dry_run:
            print("\n[--dry-run] 未修改配置文件 / Config file left unchanged.")
        else:
            update_profile_yaml(
                target_yaml,
                kp=kp_work,
                kd=kd_work,
                friction_scale=fscale_work,
                ripple_scale=(rscale_work if has_ripple and not args.skip_friction else None),
                ripple_lead_s=(rlead_work if has_ripple and not args.skip_friction else None),
                backup=not args.no_backup,
            )
            print(f"\n已写入最优 MIT 参数 / Saved tuned MIT config to: {target_yaml}")
            if not args.no_backup:
                print(f"已保留备份 / Backup preserved at: {target_yaml.with_suffix(target_yaml.suffix + '.bak')}")
        print("\n调参完成，正在安全回零 / Auto-tune finished, homing...")

    return run_console_session(policy, _run)


if __name__ == "__main__":
    raise SystemExit(run_cli(_main))
