"""B601-RS / B601-DM 单机磁齿槽谐波力矩标定脚本。

在无碰撞安全姿态下，逐轴慢速正反双向扫动 J1–J6（默认 6°/s），消除摩擦与动态相位滞后，
拟合每轴锁定在转角上的周期性磁齿槽谐波 `cos_nm * cos(k*q) + sin_nm * sin(k*q)`：
- **B601-RS**：自动备份并写入 `config/rs_calibration/joint_dynamics.yaml`（开启多谐波 `full_dynamic_ripple` 前馈）；
- **B601-DM**：自动备份并将 `<torque_ripple>` 直接写入 `config/dm_calibration/*.urdf` 对应 `<joint>` 标签下，
  运行时由 SDK 自动读取并在 MIT 控制中做转子角锁相前馈补偿。
"""

from math import isfinite, radians
from pathlib import Path
from shutil import copyfile
from threading import Event, Thread
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import yaml

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device, run_console_session
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, JOINTS
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


ARM_PRESETS = {
    "rs": dict(
        base_pose_deg=[0.0, 45.0, 60.0, 0.0, 0.0, 0.0],
        sweep_amp_deg=[30.0, 20.0, 20.0, 30.0, 30.0, 30.0],
        candidate_orders=[
            (126.0, 252.0),         # J1 RS-06 (9:1 × 14pp)
            (126.0, 252.0),         # J2 RS-06
            (126.0, 252.0),         # J3 RS-06
            (140.0, 240.0, 280.0),  # J4 RS-00 (10:1 × 14pp / 24slot)
            (140.0, 240.0, 280.0),  # J5 RS-00
            (140.0, 240.0, 280.0),  # J6 RS-00
        ],
        max_ripple_amp_nm=[1.2, 1.2, 1.2, 0.45, 0.45, 0.45],
    ),
    "dm": dict(
        base_pose_deg=[0.0, -45.0, -60.0, 0.0, 0.0, 0.0],
        sweep_amp_deg=[30.0, 20.0, 20.0, 30.0, 30.0, 30.0],
        candidate_orders=[
            (40.0, 80.0, 120.0, 280.0, 480.0, 560.0),  # J1 DM-4340P (40:1 × 14pp)
            (40.0, 80.0, 120.0, 280.0, 480.0, 560.0),  # J2 DM-4340P
            (40.0, 80.0, 120.0, 280.0, 480.0, 560.0),  # J3 DM-4340P
            (120.0, 140.0, 240.0, 280.0),              # J4 DM-4310 (10:1 × 14pp / 24slot)
            (120.0, 140.0, 240.0, 280.0),              # J5 DM-4310
            (120.0, 140.0, 240.0, 280.0),              # J6 DM-4310
        ],
        max_ripple_amp_nm=[1.5, 1.5, 1.5, 0.45, 0.45, 0.45],
    ),
}
HOME_SPEED_DEG_S = 45.


def _wrap_deg(angle_deg):
    return (angle_deg + 180.0) % 360.0 - 180.0


def _fit_joint_harmonic(q, dq, res, orders, max_amp):
    """Simultaneously fit multiple bidirectional zero-phase harmonics on moving samples."""
    q = np.asarray(q, dtype=float)
    dq = np.asarray(dq, dtype=float)
    res = np.asarray(res, dtype=float)
    finite = np.isfinite(q) & np.isfinite(dq) & np.isfinite(res)
    q, dq, res = q[finite], dq[finite], res[finite]
    if len(q) < 40:
        return dict(order=orders[0], cos_nm=0.0, sin_nm=0.0, amp=0.0, r2=0.0,
                    ph_fwd=0.0, ph_bwd=0.0, ph_diff=180.0, extra=[], accepted=False, reason="有效采样不足")
    speed_thresh = max(np.deg2rad(1.5), 0.4 * float(np.median(np.abs(dq))))
    mv = np.abs(dq) >= speed_thresh
    if mv.sum() < 40:
        return dict(order=orders[0], cos_nm=0.0, sin_nm=0.0, amp=0.0, r2=0.0,
                    ph_fwd=0.0, ph_bwd=0.0, ph_diff=180.0, extra=[], accepted=False, reason="有效采样不足")
    qm, dqm, rm = q[mv], dq[mv], res[mv]
    sdir = np.sign(dqm)
    q0 = float(np.mean(qm))
    A0 = np.column_stack([np.ones(len(qm)), qm - q0, sdir])
    c0, *_ = np.linalg.lstsq(A0, rm, rcond=None)
    r_base = rm - A0 @ c0
    ss_tot = float(np.sum(r_base**2))

    # Jointly fit all candidate harmonic orders at once (orthogonal over many cycles).
    cols = [A0]
    for k in orders:
        cols.extend([np.cos(k * qm), np.sin(k * qm)])
    A_all = np.column_stack(cols)
    c_all, *_ = np.linalg.lstsq(A_all, rm, rcond=None)

    fwd = dqm > 0
    bwd = dqm < 0
    accepted_terms = []
    all_terms = []
    for idx, k in enumerate(orders):
        cos_nm = float(c_all[3 + 2 * idx])
        sin_nm = float(c_all[4 + 2 * idx])
        amp = float(np.hypot(cos_nm, sin_nm))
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
        term = dict(order=float(k), cos_nm=cos_nm, sin_nm=sin_nm, amp=amp,
                    ph_fwd=ph_fwd, ph_bwd=ph_bwd, ph_diff=ph_diff)
        all_terms.append(term)
        if amp >= 0.025 and ph_diff <= 55.0:
            if amp > max_amp:
                scale = max_amp / amp
                term["cos_nm"] *= scale
                term["sin_nm"] *= scale
                term["amp"] = max_amp
            accepted_terms.append(term)

    accepted_terms.sort(key=lambda t: t["amp"], reverse=True)
    if not accepted_terms:
        top = max(all_terms, key=lambda t: t["amp"])
        reason = "幅值过小" if top["amp"] < 0.025 else "正反向相位不一致"
        return dict(order=top["order"], cos_nm=0.0, sin_nm=0.0, amp=0.0, r2=0.0,
                    ph_fwd=top["ph_fwd"], ph_bwd=top["ph_bwd"], ph_diff=top["ph_diff"],
                    rmse_before=float(np.sqrt(np.mean(r_base**2))),
                    rmse_after=float(np.sqrt(np.mean(r_base**2))),
                    extra=[], accepted=False, reason=reason)

    pred = np.zeros_like(rm)
    for t in accepted_terms:
        pred += t["cos_nm"] * np.cos(t["order"] * qm) + t["sin_nm"] * np.sin(t["order"] * qm)
    r_after = r_base - pred
    r2 = 1.0 - float(np.sum(r_after**2)) / max(ss_tot, 1e-12)
    primary = accepted_terms[0]
    extras = [
        {"harmonic_order": float(t["order"]), "cos_nm": round(t["cos_nm"], 6), "sin_nm": round(t["sin_nm"], 6)}
        for t in accepted_terms[1:]
    ]
    return dict(
        order=primary["order"], cos_nm=primary["cos_nm"], sin_nm=primary["sin_nm"], amp=primary["amp"],
        ph_fwd=primary["ph_fwd"], ph_bwd=primary["ph_bwd"], ph_diff=primary["ph_diff"],
        r2=r2, rmse_before=float(np.sqrt(np.mean(r_base**2))), rmse_after=float(np.sqrt(np.mean(r_after**2))),
        extra=extras, accepted=True, reason="ok",
    )


def _write_ripple_yaml(dynamics_yaml: Path, results_by_joint):
    backup = dynamics_yaml.with_suffix(dynamics_yaml.suffix + ".bak")
    if not backup.exists():
        copyfile(dynamics_yaml, backup)
        print(f"已备份原文件 / Backed up original YAML: {backup}", flush=True)
    raw = yaml.safe_load(dynamics_yaml.read_text())
    for j, row in enumerate(raw["joints"]):
        if j not in results_by_joint:
            continue
        res = results_by_joint[j]
        row["torque_offset_nm"] = 0.0
        entry = {
            "harmonic_order": float(res["order"]),
            "cos_nm": round(float(res["cos_nm"]), 6),
            "sin_nm": round(float(res["sin_nm"]), 6),
        }
        if res.get("extra"):
            entry["extra"] = res["extra"]
        row["torque_ripple"] = entry
    dynamics_yaml.write_text(yaml.safe_dump(raw, sort_keys=False))
    print(f"已写入单机多谐波齿槽参数 / Saved torque_ripple to: {dynamics_yaml}", flush=True)


def _write_ripple_urdf(urdf_path: Path, results_by_joint):
    backup = urdf_path.with_suffix(urdf_path.suffix + ".bak")
    if not backup.exists():
        copyfile(urdf_path, backup)
        print(f"已备份原文件 / Backed up original URDF: {backup}", flush=True)
    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    by_name = {joint.attrib.get("name"): joint for joint in root.findall("joint")}
    for j, res in sorted(results_by_joint.items()):
        name = JOINTS[j]
        joint = by_name.get(name)
        if joint is None:
            raise ValueError(f"Joint {name} not found in {urdf_path}")
        for old in list(joint.findall("torque_ripple")):
            joint.remove(old)
        node = ET.SubElement(joint, "torque_ripple", offset_nm="0.0")
        ET.SubElement(
            node, "harmonic",
            order=f"{float(res['order']):g}",
            cos_nm=f"{round(float(res['cos_nm']), 6):.6f}",
            sin_nm=f"{round(float(res['sin_nm']), 6):.6f}",
        )
        for extra in res.get("extra", ()):
            ET.SubElement(
                node, "harmonic",
                order=f"{float(extra['harmonic_order']):g}",
                cos_nm=f"{round(float(extra['cos_nm']), 6):.6f}",
                sin_nm=f"{round(float(extra['sin_nm']), 6):.6f}",
            )
    ET.indent(root, space="  ")
    urdf_path.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n",
                         encoding="utf-8")
    print(f"已写入单机多谐波齿槽参数到 URDF / Saved <torque_ripple> to: {urdf_path}", flush=True)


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
                        help="机械臂配置 / Arm profile YAML (rebotarm_rs.yaml or rebotarm_dm.yaml)")
    parser.add_argument("--speed-deg-s", type=float, default=6.0, metavar="DEG/S",
                        help="标定慢速扫动速度（建议 5~8°/s，避开共振） / Slow sweep speed (default: 6)")
    parser.add_argument("--joints", nargs="+", type=int, choices=[1, 2, 3, 4, 5, 6], default=[1, 2, 3, 4, 5, 6],
                        help="要标定的关节编号，例如 --joints 3 4（默认全部 1 2 3 4 5 6）")
    parser.add_argument("--dry-run", action="store_true",
                        help="仅标定并打印结果，不修改标定文件")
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
    if cfg.arm not in ARM_PRESETS:
        parser.error(f"不支持的机型 / Unsupported arm: {cfg.arm}")
    preset = ARM_PRESETS[cfg.arm]
    base_pose_deg = preset["base_pose_deg"]
    sweep_amp_deg = preset["sweep_amp_deg"]
    candidate_orders = preset["candidate_orders"]
    max_ripple_amp_nm = preset["max_ripple_amp_nm"]

    target_file = cfg.dynamics_yaml if cfg.arm == "rs" else cfg.gravity_urdf
    target_kind = "YAML" if cfg.arm == "rs" else "URDF"
    print_device(arm.policy)
    print(f"标定目标文件 / Target {target_kind}: {target_file}", flush=True)
    print(f"标定速度 / Sweep speed: {args.speed_deg_s:g}°/s · 基准姿态 / Base pose: {base_pose_deg}°", flush=True)

    q_base = np.deg2rad(base_pose_deg)
    amps_rad = np.deg2rad(sweep_amp_deg)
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
            if policy._policy.urdf_ripple is not None:
                policy._policy.urdf_ripple.ripple_scale = 0.0
            if policy._policy.feedforward is not None and hasattr(policy._policy.feedforward, "friction_scale"):
                policy._policy.feedforward.friction_scale = 0.0

            print("\n移动到安全标定姿态 / Moving to safe calibration posture...", flush=True)
            q_start = policy._policy.reference.copy()
            with policy._geometry.plan_lock:
                planner = policy._geometry.planner
                planner.sync()
                if planner.edge_valid(q_start, q_base):
                    waypoints = [q_start, q_base]
                else:
                    waypoints = planner.path_to(q_start, [q_base])
            if not waypoints:
                print("规划到标定基准姿态失败 / Failed to plan path to calibration base pose", flush=True)
                return 1
            segs = [np.linspace(a, b, 25, endpoint=False) for a, b in zip(waypoints, waypoints[1:])]
            segs.append(np.asarray(waypoints[-1], dtype=float)[None, :])
            if not policy.follow_joint_trajectory(np.vstack(segs), speed=move_speed):
                print("移动到标定基准姿态失败 / Failed to reach calibration base pose", flush=True)
                return 1
            q_anchor = policy._policy.reference.copy()

            results_by_joint = {}
            for j_num in args.joints:
                j = j_num - 1
                amp = amps_rad[j]
                q_lo = q_anchor.copy(); q_lo[j] -= amp
                q_hi = q_anchor.copy(); q_hi[j] += amp
                print(f"\n[J{j_num}/6] 双向慢速扫动 ±{sweep_amp_deg[j]:g}° ({args.speed_deg_s:g}°/s)...", flush=True)
                if not policy.follow_joint_trajectory(np.linspace(q_anchor, q_lo, 20), speed=move_speed):
                    return 1
                ok1, q1, dq1, t1, g1 = _run_and_record(np.linspace(q_lo, q_hi, 40), j, sweep_speed)
                if not ok1:
                    return 1
                ok2, q2, dq2, t2, g2 = _run_and_record(np.linspace(q_hi, q_lo, 40), j, sweep_speed)
                if not ok2:
                    return 1
                if not policy.follow_joint_trajectory(np.linspace(q_lo, q_anchor, 20), speed=move_speed):
                    return 1

                q_all = np.concatenate([q1, q2])
                dq_all = np.concatenate([dq1, dq2])
                res_all = np.concatenate([t1 - g1, t2 - g2])
                fit = _fit_joint_harmonic(q_all, dq_all, res_all, candidate_orders[j], max_ripple_amp_nm[j])
                results_by_joint[j] = fit
                tag = "生效/OK" if fit["accepted"] else f"置零/Skip ({fit['reason']})"
                extra_s = ""
                if fit.get("extra"):
                    extra_s = " + " + ", ".join(
                        f"k={e['harmonic_order']:g}({np.hypot(e['cos_nm'], e['sin_nm']):.3f}Nm)"
                        for e in fit["extra"]
                    )
                print(f"  J{j_num}: k={fit['order']:5.1f} · amp={fit['amp']:.3f} Nm "
                      f"(cos={fit['cos_nm']:+.4f}, sin={fit['sin_nm']:+.4f}){extra_s} · "
                      f"R²={fit['r2']:.2f} · rmse {fit.get('rmse_before', 0.):.3f}→{fit.get('rmse_after', 0.):.3f} Nm · "
                      f"ph(fwd={fit['ph_fwd']:+.0f}°, bwd={fit['ph_bwd']:+.0f}°, Δ={fit['ph_diff']:.0f}°) · {tag}",
                      flush=True)

            print("\n=== 标定结果汇总 / Calibration Summary ===", flush=True)
            for j in sorted(results_by_joint):
                fit = results_by_joint[j]
                ex = f" + {len(fit['extra'])} extra" if fit.get("extra") else ""
                print(f"  joint{j + 1}: order={fit['order']:5.1f}  cos_nm={fit['cos_nm']:+.6f}  sin_nm={fit['sin_nm']:+.6f}  "
                      f"(amp={fit['amp']:.3f} Nm{ex}, R²={fit['r2']:.2f})", flush=True)

            if args.dry_run:
                print(f"\n(--dry-run 模式：未修改 {target_kind} 文件)", flush=True)
            elif cfg.arm == "rs":
                _write_ripple_yaml(cfg.dynamics_yaml, results_by_joint)
                print("下次运行 rebotarm_rs.yaml 将自动启用多谐波 full_dynamic_ripple 前馈！", flush=True)
            else:
                _write_ripple_urdf(cfg.gravity_urdf, results_by_joint)
                print("下次运行 rebotarm_dm.yaml 将自动从 URDF 加载多谐波齿槽前馈！", flush=True)

            print("\n标定完成，正在安全回零 / Calibration finished, homing...", flush=True)
            return 0

    return run_console_session(policy, session)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
