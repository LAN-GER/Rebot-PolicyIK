"""B601-RS / B601-DM 两阶段辨识参数 MIT 自动调参工具。

阶段 1（纯离线物理初值，`--offline-only` 可独立运行）：
  根据单辨识 URDF 与电机型号规格，自动计算等效惯量 I_eff、末端雅可比力臂、
  库仑摩擦抗扰下界与临界阻尼比（含 Stribeck 阻尼裕度与阻尼比上下界保护），
  生成候选初始 kp / kd、friction_scale 与锁相频率。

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
from time import sleep

import numpy as np

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device, run_console_session
from rebot_policyik_sdk.dynamics import CalibratedDynamics
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, JOINTS, config_path as resolve_config_path, load_config
from rebot_policyik_sdk.mit_autotune import (
    MOTOR_SPECS,
    analyze_friction_sweep,
    analyze_ripple_pair,
    check_trial_safety_sample,
    combine_trial_metrics,
    estimate_initial_mit,
    evaluate_trial_telemetry,
    gain_allowed,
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
    """Record fresh feedback and interrupt the current motion on a guard violation."""
    samples = []
    tracking = policy._policy.tracking
    source = tracking if tracking is not None and tracking.urdf_ripple is not None else policy._policy.urdf_ripple
    guard = getattr(source, "ripple_guard", None)

    def sample(stamp, ref, q, vel, tau, gravity):
        v, torque = float(vel[j_idx]), float(tau[j_idx])
        if monitor_safety:
            ok, why = check_trial_safety_sample(
                v, torque, samples[-1][-1] if samples else None, speed_rad_s, effort_limit,
            )
            if not ok:
                raise RuntimeError(f"{JOINTS[j_idx]} 扫动中止 · {why}")
            if guard is not None and guard.muted.any():
                raise RuntimeError("检测到齿槽补偿错相，停止调参")
        samples.append((stamp, ref[j_idx], q[j_idx], v, torque))

    ok = policy.follow_joint_trajectory(
        waypoints, speed=speed_rad_s, timeout=40.0, _on_feedback=sample,
    )
    if not ok or not samples:
        raise RuntimeError(f"{JOINTS[j_idx]} 轨迹未完成或无反馈")
    t, qr, qm, dq, tau = np.asarray(samples, dtype=float).T
    return ok, t - t[0], qr, qm, dq, tau, ""


def _fmt_rscale_item(item):
    if isinstance(item, (list, tuple, np.ndarray)):
        return "[" + ", ".join(f"{float(v):.2f}" for v in item) + "]"
    return f"{float(item):.2f}"


def run_stage_2a(policy, cfg, est, q_anchor, selected, preset, *,
                 fscale_init, rscale_init, rlead_init, dynamics,
                 record_sweep_fn=_record_sweep, settle_s=0.08, verbose=True):
    """Execute Stage 2A per-axis progressive cogging lock-in + phase-lead + Coulomb friction check."""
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
                out.append(float(dynamics.gravity(q_vec)[j_idx]))
            return out

        def sweep(speed_deg_s):
            if settle_s > 0.0:
                sleep(settle_s)
            ok, ts, qr, qm, dq, tau, abort = record_sweep_fn(
                policy, pts, speed_rad_s=radians(speed_deg_s), j_idx=j_idx,
                effort_limit=spec.effort_limit, monitor_safety=True,
            )
            if abort or not ok:
                raise RuntimeError(f"{JOINTS[j_idx]} 扫动中止 · {abort or '轨迹未完成'}")
            return ts, qr, qm, dq, tau

        if joint_ripple:
            ripple_leads[j_idx] = ripple_scales[j_idx] = 0.0
            policy.set_ripple_scale(ripple_scales)
            policy.set_ripple_lead_s(ripple_leads)
            baseline = fast = sweep(15.0)
            for level in (0.25, 0.50, 0.75, 1.00):
                probe = list(ripple_scales)
                probe[j_idx] = level
                if verbose:
                    print(f"  J{j_idx + 1} 齿槽试探 r={level:.2f}", flush=True)
                policy.set_ripple_scale(probe)
                trial = sweep(15.0)
                rfit = analyze_ripple_pair(
                    *baseline[:3], *trial[:3], harms, j_idx, probe_scale=level,
                )
                ripple_results[j_idx] = rfit
                warnings.extend(rfit.warnings)
                if not rfit.valid or rfit.corr < 0.25 or rfit.err_opt_deg >= rfit.err0_deg:
                    warnings.append(f"{JOINTS[j_idx]} 双向响应不足或错相，关闭该轴齿槽补偿")
                    break
                scales = rfit.harmonic_scales
                # A scalar probe excites every slot. Never increase it if any slot is muted.
                if min(scales) > 0 and max(scales) > level and level < 1.0:
                    continue
                bounded = [min(level, value) for value in scales]
                ripple_scales[j_idx] = bounded[0] if len(set(bounded)) == 1 else bounded
                ripple_leads[j_idx] = rfit.recommended_lead_s
                if np.mean(bounded) >= level / 2:
                    fast = trial
                break
            policy.set_ripple_scale(ripple_scales)
            policy.set_ripple_lead_s(ripple_leads)
            r_msg = f" · rscale={_fmt_rscale_item(ripple_scales[j_idx])} lead={ripple_leads[j_idx] * 1000:.1f}ms"
            sweeps = (sweep(6.0), fast)
        else:
            sweeps = (sweep(6.0), sweep(20.0))
        for ts, _, qm, dq, tau in sweeps:
            g_all.extend(_gravity_vec(qm))
            t_all.extend(ts)
            q_all.extend(qm)
            dq_all.extend(dq)
            tau_all.extend(tau)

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

    selected = sorted(set(j - 1 for j in args.joints))
    gain_axes = []
    if not args.skip_gains:
        for i in selected:
            joint, estimate = cfg.joints[i], est.joints[i]
            cur_ok = gain_allowed(joint.kp, joint.kd, estimate)
            if not estimate.gain_feasible or (args.from_current and not cur_ok):
                print(f"  J{i + 1} 跳过 2B，保留原增益，未验证其安全性")
                continue
            if not cur_ok:
                print(f"  J{i + 1} 当前增益超出窗口，跳过当前基线，仅从离线估算起步")
            gain_axes.append(i)
    print(f"阶段 2B 增益寻优关节 / Gain search: {[i + 1 for i in gain_axes]}")

    if args.offline_only:
        if args.apply and not args.dry_run and not args.check_only:
            if len(gain_axes) != len(selected):
                raise ValueError("所选关节中有增益未通过检查，未写入离线估算")

            update_profile_yaml(
                target_yaml,
                kp=[est.kp[i] if i in gain_axes else j.kp for i, j in enumerate(cfg.joints)],
                kd=[est.kd[i] if i in gain_axes else j.kd for i, j in enumerate(cfg.joints)],
                friction_scale=est.friction_scale, rate=est.recommended_rate,
                backup=not args.no_backup,
            )
            print(f"\n已将离线估算 MIT 参数写入 / Written offline estimate to: {target_yaml}")
        return

    preset = ARM_TUNE_PRESETS[cfg.arm]
    q_base = np.deg2rad(preset["base_pose_deg"])
    if not args.check_only and args.skip_friction and not gain_axes:
        raise ValueError("没有可执行的调参步骤，未连接机械臂")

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
        print("模型内扫动轨迹碰撞检查通过，不代表增益或实机验证通过")
        return

    # Initialize working parameters
    kp_cur = [float(j.kp) for j in cfg.joints]
    kd_cur = [float(j.kd) for j in cfg.joints]
    kp_work, kd_work = kp_cur.copy(), kd_cur.copy()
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

    # Keep the regression workspace separate from the live servo thread.
    dynamics = CalibratedDynamics(cfg.gravity_urdf)
    all_warnings = list(est.warnings)
    friction_results = {}
    ripple_results = {}
    gain_results = {}

    def _run():
        with policy:
            _run_body()

    def _run_body():
        nonlocal fscale_work, rscale_work, rlead_work
        if has_ripple and not args.skip_friction:
            for i in selected:
                rscale_work[i] = rlead_work[i] = 0.0
            policy.set_ripple_scale(rscale_work)
            policy.set_ripple_lead_s(rlead_work)
        print("\n移动到安全调参姿态 / Moving to safe autotune posture...")
        if not _move_to_joint_pose(policy, q_base, speed_deg_s=25.0):
            raise RuntimeError("未能到达安全调参姿态 / Failed to reach base pose")
        sleep(0.25)
        q_anchor = policy._policy.reference.copy()

        # ---- Stage 2A: Live Friction & Operating-Speed Ripple Scale Verification ----
        if not args.skip_friction:
            fscale_work, rscale_work, rlead_work, f_res, r_res, w_2a = run_stage_2a(
                policy, cfg, est, q_anchor, selected, preset,
                fscale_init=fscale_work, rscale_init=rscale_work, rlead_init=rlead_work,
                dynamics=dynamics,
            )
            friction_results.update(f_res)
            ripple_results.update(r_res)
            all_warnings.extend(w_2a)

        # ---- Stage 2B: Per-Axis Closed-Loop Safe Gain Search ----
        if gain_axes:
            slow_deg_s = 8.0 if cfg.arm == "rs" else 6.0
            mode_tag = (
                f"{args.speed_deg_s:.0f}°/s"
                if args.single_speed
                else f"中速 {args.speed_deg_s:.0f}°/s，按轴选择速度"
            )
            print(f"\n=== 阶段 2B：真机闭环 MIT 增益自动寻优 / Stage 2B Closed-Loop MIT Search ({mode_tag}) ===")
            for j_idx in gain_axes:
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
                    if not gain_allowed(kp_try, kd_try, jest):
                        raise ValueError(f"{joint.name} 增益超出允许窗口 ({kp_try}, {kd_try})")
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
                            raise RuntimeError(f"{joint.name} 扫动中止 · {abort or '轨迹未完成'}")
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

                start = (kp_cur[j_idx], kd_cur[j_idx]) if args.from_current else (jest.kp, jest.kd)
                print(f"\n[J{j_idx + 1}/6 · {joint.model}] 起点 kp={start[0]:.1f}, kd={start[1]:.1f} (ζ={_zeta(*start):.2f})...")
                cur_m, cur_ok, cur_why = None, False, "当前增益超出允许窗口"
                if gain_allowed(kp_cur[j_idx], kd_cur[j_idx], jest):
                    cur_m, cur_ok, cur_why = _eval_pair(kp_cur[j_idx], kd_cur[j_idx])
                if cur_ok:
                    print(f"  cur   kp={cur_m.kp:5.1f} kd={cur_m.kd:4.1f} ζ={_zeta(cur_m.kp, cur_m.kd):.2f} | tcp={cur_m.tcp_total_mm:.3f}mm (lo={cur_m.tcp_lo_mm:.3f} mid={cur_m.tcp_mid_mm:.3f} hi={cur_m.tcp_hi_mm:.3f}) err={cur_m.track_rms_deg:.2f}° cost={cur_m.cost:.3f}")
                if start == (kp_cur[j_idx], kd_cur[j_idx]):
                    base_m, base_ok, base_why = cur_m, cur_ok, cur_why
                else:
                    base_m, base_ok, base_why = _eval_pair(*start, baseline=cur_m if cur_ok else None)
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

                # Restore this valid baseline on rejection, even if the YAML pair was out of bounds.
                kp_work[j_idx], kd_work[j_idx] = ref_m.kp, ref_m.kd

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

                kp_work[j_idx], kd_work[j_idx] = best_m.kp, best_m.kd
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
