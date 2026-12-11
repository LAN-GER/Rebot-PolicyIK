"""B601-RS 单机磁齿槽谐波力矩标定脚本（开启 full_dynamic_ripple 前馈补偿）。

在无碰撞安全姿态下，逐轴慢速正反双向扫动 J1–J6（默认 6°/s），消除摩擦与动态相位滞后，
拟合每轴锁定在转角上的周期性磁齿槽谐波 `cos_nm * cos(k*q) + sin_nm * sin(k*q)`，
并自动备份后写入 `config/rs_calibration/joint_dynamics.yaml`，使 `rs_tracking: auto` 自动启用
`full_dynamic_ripple` 谐波前馈补偿，显著降低 15~25°/s 低速齿槽抖动。
"""

from math import isfinite, radians
from pathlib import Path
from shutil import copyfile
from threading import Event, Thread
from time import monotonic

import numpy as np
import pinocchio as pin
import yaml

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device, run_console_session
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/rebotarm_rs_dynamics.yaml"
BASE_POSE_DEG = [0.0, 45.0, 60.0, 0.0, 0.0, 0.0]
SWEEP_AMP_DEG = [30.0, 20.0, 20.0, 30.0, 30.0, 30.0]
CANDIDATE_ORDERS = [
    (126.0, 252.0),  # J1 RS-06
    (126.0, 252.0),  # J2 RS-06
    (126.0, 252.0),  # J3 RS-06
    (140.0, 240.0, 280.0),  # J4 RS-00
    (140.0, 240.0, 280.0),  # J5 RS-00
    (140.0, 240.0, 280.0),  # J6 RS-00
]
MAX_RIPPLE_AMP_NM = [0.8, 0.8, 0.8, 0.35, 0.35, 0.35]
HOME_SPEED_DEG_S = 45.


def _wrap_deg(angle_deg):
    return (angle_deg + 180.0) % 360.0 - 180.0


def _fit_joint_harmonic(q, dq, res, orders, max_amp):
    """Fit bidirectional zero-phase harmonic ripple on moving samples."""
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    res = np.asarray(res, dtype=float)
    # Keep steady moving samples (above 40% median speed) so start/stop transients don't bias fit.
    speed_thresh = max(np.deg2rad(1.5), 0.4 * float(np.median(np.abs(dq))))
    mv = np.abs(dq) >= speed_thresh
    if mv.sum() < 40:
        return dict(order=orders[0], cos_nm=0.0, sin_nm=0.0, amp=0.0, r2=0.0,
                    ph_fwd=0.0, ph_bwd=0.0, ph_diff=180.0, accepted=False, reason="有效采样不足")
    qm, dqm, rm = q[mv], dq[mv], res[mv]
    sdir = np.sign(dqm)
    q0 = float(np.mean(qm))
    # Baseline without harmonic: offset + local gravity slope + directional friction
    A0 = np.column_stack([np.ones(len(qm)), qm - q0, sdir])
    c0, *_ = np.linalg.lstsq(A0, rm, rcond=None)
    r_base = rm - A0 @ c0
    ss_tot = float(np.sum(r_base**2))

    fwd = dqm > 0
    bwd = dqm < 0
    best = None
    for k in orders:
        A = np.column_stack([A0, np.cos(k * qm), np.sin(k * qm)])
        c, *_ = np.linalg.lstsq(A, rm, rcond=None)
        cos_nm, sin_nm = float(c[3]), float(c[4])
        amp = float(np.hypot(cos_nm, sin_nm))
        r_after = rm - A @ c
        r2 = 1.0 - float(np.sum(r_after**2)) / max(ss_tot, 1e-12)
        # Forward-only and backward-only phase consistency check
        ph_fwd = ph_bwd = 0.0
        ph_diff = 0.0
        if fwd.sum() >= 20 and bwd.sum() >= 20:
            Af = np.column_stack([np.ones(fwd.sum()), qm[fwd] - q0, np.cos(k * qm[fwd]), np.sin(k * qm[fwd])])
            Ab = np.column_stack([np.ones(bwd.sum()), qm[bwd] - q0, np.cos(k * qm[bwd]), np.sin(k * qm[bwd])])
            cf, *_ = np.linalg.lstsq(Af, rm[fwd], rcond=None)
            cb, *_ = np.linalg.lstsq(Ab, rm[bwd], rcond=None)
            ph_fwd = float(np.rad2deg(np.arctan2(cf[3], cf[2])))
            ph_bwd = float(np.rad2deg(np.arctan2(cb[3], cb[2])))
            ph_diff = abs(_wrap_deg(ph_fwd - ph_bwd))
        cand = dict(order=float(k), cos_nm=cos_nm, sin_nm=sin_nm, amp=amp, r2=r2,
                    ph_fwd=ph_fwd, ph_bwd=ph_bwd, ph_diff=ph_diff,
                    rmse_before=float(np.sqrt(np.mean(r_base**2))),
                    rmse_after=float(np.sqrt(np.mean(r_after**2))))
        if best is None or cand["r2"] > best["r2"]:
            best = cand

    accepted = best["amp"] >= 0.03 and best["r2"] >= 0.15 and best["ph_diff"] <= 55.0
    if accepted and best["amp"] > max_amp:
        scale = max_amp / best["amp"]
        best["cos_nm"] *= scale
        best["sin_nm"] *= scale
        best["amp"] = max_amp
    if not accepted:
        reason = "幅值过小" if best["amp"] < 0.03 else ("信噪比低" if best["r2"] < 0.15 else "正反向相位不一致")
        best.update(cos_nm=0.0, sin_nm=0.0, amp=0.0, accepted=False, reason=reason)
    else:
        best.update(accepted=True, reason="ok")
    return best


def _write_ripple_yaml(dynamics_yaml: Path, results):
    backup = dynamics_yaml.with_suffix(dynamics_yaml.suffix + ".bak")
    if not backup.exists():
        copyfile(dynamics_yaml, backup)
        print(f"已备份原文件 / Backed up original YAML: {backup}", flush=True)
    raw = yaml.safe_load(dynamics_yaml.read_text())
    for row, res in zip(raw["joints"], results):
        row["torque_offset_nm"] = 0.0
        row["torque_ripple"] = {
            "harmonic_order": float(res["order"]),
            "cos_nm": round(float(res["cos_nm"]), 6),
            "sin_nm": round(float(res["sin_nm"]), 6),
        }
    dynamics_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    print(f"已写入单机谐波齿槽参数 / Saved torque_ripple to: {dynamics_yaml}", flush=True)


def _check_offline(arm, q_base, amps_rad):
    planner = arm.policy._geometry.planner
    planner.sync()
    if not planner.valid(q_base):
        raise RuntimeError("标定基准姿态碰撞或超限")
    for j, amp in enumerate(amps_rad):
        q_lo = q_base.copy(); q_lo[j] -= amp
        q_hi = q_base.copy(); q_hi[j] += amp
        if not (planner.valid(q_lo) and planner.valid(q_hi)
                and planner.edge_valid(q_base, q_lo)
                and planner.edge_valid(q_lo, q_hi)
                and planner.edge_valid(q_hi, q_base)):
            raise RuntimeError(f"J{j + 1} 标定扫动区间碰撞或超限")
    print("离线校验通过 / Offline calibration sweeps verified (J1–J6 collision-free)", flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="RS 动力学配置 / RS dynamics YAML (default: rebotarm_rs_dynamics.yaml)")
    parser.add_argument("--speed-deg-s", type=float, default=6.0, metavar="DEG/S",
                        help="标定慢速扫动速度（建议 5~8°/s，避开共振） / Slow sweep speed (default: 6)")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅标定并打印结果，不修改 joint_dynamics.yaml")
    parser.add_argument("--check-only", action="store_true",
                        help="仅离线检查 6 轴标定扫动路径是否无碰撞")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()

    if not isfinite(args.speed_deg_s) or not 2.0 <= args.speed_deg_s <= 15.0:
        parser.error("--speed-deg-s 有效范围：2 ~ 15 °/s（推荐 5 ~ 8 °/s）")

    arm = RebotArm(args.config, max_joint_speed=radians(30.0), max_fine_speed=radians(10.0),
                   max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    cfg = arm.policy.hardware_config
    if cfg.arm != "rs" or cfg.dynamics_yaml is None:
        parser.error("此脚本仅用于带动力学辨识配置的 B601-RS（如 rebotarm_rs_dynamics.yaml）")

    print_device(arm.policy)
    print(f"标定目标文件 / Target YAML: {cfg.dynamics_yaml}", flush=True)
    print(f"标定速度 / Sweep speed: {args.speed_deg_s:g}°/s · 基准姿态 / Base pose: {BASE_POSE_DEG}°", flush=True)

    q_base = np.deg2rad(BASE_POSE_DEG)
    amps_rad = np.deg2rad(SWEEP_AMP_DEG)
    if args.check_only:
        _check_offline(arm, q_base, amps_rad)
        return 0

    policy = arm.policy
    sweep_speed = radians(args.speed_deg_s)
    move_speed = radians(30.0)

    def _run_and_record(knots, joint_idx, speed):
        stop = Event()
        qs, dqs, taus, gravs = [], [], [], []

        def sample():
            while not stop.is_set():
                try:
                    with policy._changed:
                        if policy._ready:
                            q = policy._previous_q.copy()
                            vel = (policy._velocity if policy._motor_velocity is None
                                   else policy._motor_velocity).copy()
                            tau = policy._bus.torques.copy()
                            g = policy._policy.gravity(q)
                            qs.append(q[joint_idx])
                            dqs.append(vel[joint_idx])
                            taus.append(tau[joint_idx])
                            gravs.append(g[joint_idx])
                except Exception:
                    pass
                stop.wait(0.01)

        thread = Thread(target=sample, name="ripple-cal-logger", daemon=True)
        thread.start()
        try:
            ok = policy.follow_joint_trajectory(knots, speed=speed)
        finally:
            stop.set()
            thread.join(timeout=1.0)
        return ok, np.asarray(qs), np.asarray(dqs), np.asarray(taus), np.asarray(gravs)

    def session():
        with policy:
            # Disable any existing ripple feedforward, friction FF, and outer integral during measurement
            # so we observe the raw physical cogging disturbance cleanly.
            if policy._policy.tracking is not None:
                policy._policy.tracking.ripple_scale = 0.0
                policy._policy.tracking.ki[:] = 0.0
                policy._policy.tracking.integral[:] = 0.0
            if policy._policy.feedforward is not None:
                policy._policy.feedforward.friction_scale = 0.0

            print("\n移动到安全标定姿态 / Moving to safe calibration posture...", flush=True)
            xyz, rot, _ = policy._policy.fk(q_base)
            rpy = pin.rpy.matrixToRpy(rot)
            if not policy.move_to_pose(*xyz, *rpy, tolerance=0.005, timeout=20.0):
                print("移动到标定基准姿态失败 / Failed to reach calibration base pose", flush=True)
                return 1
            q_anchor = policy._policy.reference.copy()

            results = []
            for j in range(6):
                amp = amps_rad[j]
                q_lo = q_anchor.copy(); q_lo[j] -= amp
                q_hi = q_anchor.copy(); q_hi[j] += amp
                print(f"\n[J{j + 1}/6] 双向慢速扫动 ±{SWEEP_AMP_DEG[j]:g}° ({args.speed_deg_s:g}°/s)...", flush=True)
                # Move quickly to start edge q_lo
                if not policy.follow_joint_trajectory(np.linspace(q_anchor, q_lo, 20), speed=move_speed):
                    return 1
                # Forward slow sweep q_lo -> q_hi
                ok1, q1, dq1, t1, g1 = _run_and_record(np.linspace(q_lo, q_hi, 40), j, sweep_speed)
                if not ok1:
                    return 1
                # Backward slow sweep q_hi -> q_lo
                ok2, q2, dq2, t2, g2 = _run_and_record(np.linspace(q_hi, q_lo, 40), j, sweep_speed)
                if not ok2:
                    return 1
                # Return quickly to anchor
                if not policy.follow_joint_trajectory(np.linspace(q_lo, q_anchor, 20), speed=move_speed):
                    return 1

                q_all = np.concatenate([q1, q2])
                dq_all = np.concatenate([dq1, dq2])
                res_all = np.concatenate([t1 - g1, t2 - g2])
                fit = _fit_joint_harmonic(q_all, dq_all, res_all, CANDIDATE_ORDERS[j], MAX_RIPPLE_AMP_NM[j])
                results.append(fit)
                tag = "生效/OK" if fit["accepted"] else f"置零/Skip ({fit['reason']})"
                print(f"  J{j + 1}: k={fit['order']:5.1f} · amp={fit['amp']:.3f} Nm "
                      f"(cos={fit['cos_nm']:+.4f}, sin={fit['sin_nm']:+.4f}) · "
                      f"R²={fit['r2']:.2f} · rmse {fit.get('rmse_before', 0.):.3f}→{fit.get('rmse_after', 0.):.3f} Nm · "
                      f"ph(fwd={fit['ph_fwd']:+.0f}°, bwd={fit['ph_bwd']:+.0f}°, Δ={fit['ph_diff']:.0f}°) · {tag}",
                      flush=True)

            print("\n=== 标定结果汇总 / Calibration Summary ===", flush=True)
            for j, fit in enumerate(results, 1):
                print(f"  joint{j}: order={fit['order']:5.1f}  cos_nm={fit['cos_nm']:+.6f}  sin_nm={fit['sin_nm']:+.6f}  "
                      f"(amp={fit['amp']:.3f} Nm, R²={fit['r2']:.2f})", flush=True)

            if args.dry_run:
                print("\n(--dry-run 模式：未修改 YAML 文件)", flush=True)
            else:
                _write_ripple_yaml(cfg.dynamics_yaml, results)
                print("下次运行 rebotarm_rs_dynamics.yaml 将自动启用 full_dynamic_ripple 谐波前馈！", flush=True)

            print("\n标定完成，正在安全回零 / Calibration finished, homing...", flush=True)
            return 0

    return run_console_session(policy, session)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
