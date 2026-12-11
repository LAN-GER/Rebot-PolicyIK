"""围绕指定 TCP 中心做 X/Y/Z/Roll/Pitch/Yaw 六轴大行程平滑往复运动，用于观察跟踪与稳定效果。
Smoothly sweep TCP back and forth along X, Y, Z, Roll, Pitch, Yaw around (0.3, 0, 0.5).
"""

import csv
from math import isfinite, radians
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np
import pinocchio as pin

from rebot_policyik_sdk import MotionRejected
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.console import print_device, print_motion_report, run_console_session
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/rebotarm_rs_dynamics.yaml"
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 90.
FINE_SPEED_DEG_S = 15.
HOME_SPEED_DEG_S = 45.


def _build_steps(center_xyz, center_rpy, pos_amp, rot_amps, axes, repeats=2):
    cx, cy, cz = center_xyz
    cr, cp, cyaw = center_rpy
    center = (cx, cy, cz, cr, cp, cyaw)
    amps = {
        "x": pos_amp, "y": pos_amp, "z": pos_amp,
        "roll": rot_amps[0], "pitch": rot_amps[1], "yaw": rot_amps[2],
    }
    axis_index = {name: i for i, name in enumerate(AXES)}
    steps = []
    for axis in axes:
        idx = axis_index[axis]
        amp = amps[axis]
        pos_pose = list(center)
        neg_pose = list(center)
        pos_pose[idx] += amp
        neg_pose[idx] -= amp
        label = axis.upper()
        for rep in range(1, repeats + 1):
            suffix = f"#{rep}" if repeats > 1 else ""
            steps.append((f"+{label}{suffix}", tuple(pos_pose)))
            steps.append((f"-{label}{suffix}", tuple(neg_pose)))
        steps.append((f"center({label})", center))
    return center, steps


def _run_step(policy, label, pose, *, tolerance, timeout, hold_s, details, stats):
    report = {}
    error = None
    try:
        reached = policy.move_to_pose(*pose, tolerance=tolerance, timeout=timeout, diagnostics=report)
    except MotionRejected as exc:
        reached = False
        error = str(exc)
    else:
        if not reached:
            error = "目标超时"
    status = "ok" if reached else f"failed ({short_reason(error or 'unknown')})"
    pos_err = report.get("position_error_mm")
    rot_err = report.get("rotation_error_deg")
    elapsed = report.get("elapsed_s")
    track = report.get("tracking_error_deg")
    parts = [f"  {label:12s} {status}"]
    if elapsed is not None:
        parts.append(f"{elapsed:.2f} s")
    if pos_err is not None:
        parts.append(f"pos_err {pos_err:.2f} mm")
    if rot_err is not None:
        parts.append(f"rot_err {rot_err:.2f}°")
    if track:
        worst = max(range(len(track)), key=lambda i: abs(track[i]))
        parts.append(f"track J{worst + 1} {track[worst]:+.2f}°")
    fine_evals = report.get("policy_evaluations") or 0
    if fine_evals:
        parts.append(f"fine={fine_evals}")
    paced = report.get("tracking_limited_frames") or 0
    if paced:
        parts.append(f"pace={paced}")
    gap_ms = report.get("max_path_send_gap_ms") or 0.
    gap_warn_ms = max(4.0, 1500.0 / policy.hardware_config.rate)
    if gap_ms > gap_warn_ms:
        parts.append(f"gap={gap_ms:.1f}ms")
    print(" · ".join(parts), flush=True)
    if details or not reached:
        print_motion_report(report, details=details)
    stats["total"] += 1
    if reached:
        stats["reached"] += 1
        if pos_err is not None:
            stats["max_pos_mm"] = max(stats["max_pos_mm"], pos_err)
        if rot_err is not None:
            stats["max_rot_deg"] = max(stats["max_rot_deg"], rot_err)
        if track:
            stats["max_track_deg"] = max(stats["max_track_deg"], max(abs(v) for v in track))
    if hold_s > 0:
        sleep(hold_s)
    return reached


def _check_offline(arm, center, steps, tolerance):
    geometry = arm.policy._geometry
    start = np.deg2rad([0, 80, 75, 0, 0, 0] if arm.policy.hardware_config.arm == "rs" else [0, -80, -75, 0, 0, 0])
    _, q_center = geometry.plan(start, np.asarray(center[:3]), tolerance, None, pin.rpy.rpyToMatrix(*center[3:]))
    q_cur = q_center
    for _, pose in steps:
        _, q_cur = geometry.plan(q_cur, np.asarray(pose[:3]), tolerance, None, pin.rpy.rpyToMatrix(*pose[3:]))
    print(f"离线规划通过 / Offline planning passed · 中心/Center {center[:3]} · 路点/Steps {len(steps) + 1}", flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="硬件/动力学配置 / Hardware or dynamics YAML (default: rebotarm_rs_dynamics.yaml)")
    parser.add_argument("--center", nargs=3, type=float, default=[0.3, 0.0, 0.5], metavar=("X", "Y", "Z"),
                        help="TCP 中心坐标 (m) / Center XYZ in metres (default: 0.3 0 0.5)")
    parser.add_argument("--center-rpy-deg", nargs=3, type=float, default=[0.0, -15.0, 0.0], metavar=("R", "P", "Y"),
                        help="中心姿态 (度) / Center RPY in degrees (default: 0 -15 0)")
    parser.add_argument("--pos-amp", type=float, default=0.10, metavar="M",
                        help="X/Y/Z 单边行程 (m) / Translation amplitude per axis (default: 0.10)")
    parser.add_argument("--roll-amp-deg", type=float, default=50.0, metavar="DEG",
                        help="Roll 单边摆幅 (度) / Roll amplitude (default: 50)")
    parser.add_argument("--pitch-amp-deg", type=float, default=35.0, metavar="DEG",
                        help="Pitch 单边摆幅 (度) / Pitch amplitude (default: 35)")
    parser.add_argument("--yaw-amp-deg", type=float, default=40.0, metavar="DEG",
                        help="Yaw 单边摆幅 (度) / Yaw amplitude (default: 40)")
    parser.add_argument("--axes", nargs="+", choices=AXES, default=list(AXES),
                        help="测试轴顺序 / Axes to sweep (default: x y z roll pitch yaw)")
    parser.add_argument("--repeats-per-axis", type=int, default=2,
                        help="每轴连续往复次数 / Back-and-forth sweeps per axis (default: 2)")
    parser.add_argument("--cycles", type=int, default=1,
                        help="往复轮数（0 为循环直到 Ctrl+C）/ Sweep cycles, 0 to loop until Ctrl+C (default: 1)")
    parser.add_argument("--hold-s", type=float, default=0.0,
                        help="每个端点额外停顿秒数 / Extra pause at each endpoint in seconds (default: 0)")
    parser.add_argument("--tolerance", type=float, default=0.002, metavar="M",
                        help="到位位置容差 (m) / Arrival position tolerance in metres (default: 0.002)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=DEFAULT_SPEED_DEG_S, metavar="DEG/S",
                        help="每轴路径速度上限 / Joint speed limit (°/s, default: %(default)g)")
    parser.add_argument("--timeout", type=float, default=20.0, help="单段目标时限 / Timeout per move (s)")
    parser.add_argument("--details", action="store_true", help="显示逐轴运动诊断 / Show detailed motion diagnostics")
    parser.add_argument("--log-csv", type=Path, default=None, metavar="PATH",
                        help="按 100 Hz 记录参考/实测角度、速度与力矩 CSV 用于抖动频谱分析")
    parser.add_argument("--check-only", action="store_true", help="仅离线检查路径规划 / Plan all waypoints offline")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()

    numerics = (*args.center, *args.center_rpy_deg, args.pos_amp, args.roll_amp_deg,
                args.pitch_amp_deg, args.yaw_amp_deg, args.hold_s, args.tolerance, args.timeout)
    if not all(map(isfinite, numerics)):
        parser.error("所有数值参数必须为有限数 / All numeric arguments must be finite")
    if (args.pos_amp <= 0 or args.roll_amp_deg <= 0 or args.pitch_amp_deg <= 0 or args.yaw_amp_deg <= 0
            or args.hold_s < 0 or args.tolerance <= 0 or args.timeout <= 0 or args.cycles < 0
            or args.repeats_per_axis < 1):
        parser.error("幅值、容差、时限与每轴往复次数须为正数，停顿与轮数须非负")
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")

    center_rpy = tuple(radians(v) for v in args.center_rpy_deg)
    rot_amps = (radians(args.roll_amp_deg), radians(args.pitch_amp_deg), radians(args.yaw_amp_deg))
    center, steps = _build_steps(tuple(args.center), center_rpy, args.pos_amp, rot_amps, args.axes,
                                 repeats=args.repeats_per_axis)
    fine_deg_s = min(args.max_joint_speed_deg_s, FINE_SPEED_DEG_S)

    arm = RebotArm(args.config, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_deg_s), max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    config = arm.policy.hardware_config
    print_device(arm.policy)
    if config.arm_control_mode == "posvel":
        print(f"DM · POS_VEL 位速控制 / Position–velocity control · {config.rate:g} Hz")
    elif config.rs_tracking:
        print(f"RS · {config.rs_tracking} · {config.rate:g} Hz · kp={[j.kp for j in config.joints]} kd={[j.kd for j in config.joints]}")
    print(f"中心/Center XYZ={args.center} m  RPY={args.center_rpy_deg}° · "
          f"幅值/Amp XYZ ±{args.pos_amp*1000:.0f} mm · R/P/Y ±{args.roll_amp_deg:g}°/±{args.pitch_amp_deg:g}°/±{args.yaw_amp_deg:g}° · "
          f"速度/Speed {args.max_joint_speed_deg_s:g}°/s", flush=True)

    if args.check_only:
        _check_offline(arm, center, steps, args.tolerance)
        return 0

    policy = arm.policy
    stats = dict(total=0, reached=0, max_pos_mm=0., max_rot_deg=0., max_track_deg=0.)
    active_step = ["INIT"]

    def _start_logger(log_path):
        stop = Event()
        rows = []
        t0 = monotonic()

        def sample():
            while not stop.is_set():
                try:
                    with policy._changed:
                        if policy._ready:
                            t = monotonic() - t0
                            q_ref = policy._policy.reference.copy()
                            q_meas = policy._previous_q.copy()
                            vel = (policy._velocity if policy._motor_velocity is None
                                   else policy._motor_velocity).copy()
                            tau = policy._bus.torques.copy()
                            rows.append((t, active_step[0], *q_ref, *q_meas, *vel, *tau))
                except Exception:
                    pass
                stop.wait(0.01)

        thread = Thread(target=sample, name="sweep-csv-logger", daemon=True)
        thread.start()

        def finish():
            stop.set()
            thread.join(timeout=1.0)
            header = (["t_s", "step"]
                      + [f"q_ref_{i}" for i in range(1, 7)]
                      + [f"q_meas_{i}" for i in range(1, 7)]
                      + [f"dq_{i}" for i in range(1, 7)]
                      + [f"tau_{i}" for i in range(1, 7)])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(rows)
            print(f"已写入日志 / Saved telemetry CSV: {log_path} ({len(rows)} samples)", flush=True)

        return finish

    def session():
        finish_log = None
        with policy:
            if args.log_csv is not None:
                finish_log = _start_logger(args.log_csv)
            try:
                print("\n移动到中心点 / Moving to center...", flush=True)
                active_step[0] = "CENTER"
                if not _run_step(policy, "CENTER", center, tolerance=args.tolerance, timeout=args.timeout,
                                 hold_s=args.hold_s, details=args.details, stats=stats):
                    return 1
                cycle = 0
                while args.cycles == 0 or cycle < args.cycles:
                    cycle += 1
                    tag = f"{cycle}/{args.cycles}" if args.cycles else f"{cycle}/∞"
                    print(f"\n--- 第 {tag} 轮 / Cycle {tag} (Ctrl+C 回零退出 / Ctrl+C to home and exit) ---", flush=True)
                    for label, pose in steps:
                        active_step[0] = label
                        _run_step(policy, label, pose, tolerance=args.tolerance, timeout=args.timeout,
                                  hold_s=args.hold_s, details=args.details, stats=stats)
                active_step[0] = "HOME"
                print("\n测试完成，正在回零 / Sweep finished, homing...", flush=True)
                return 0
            finally:
                if finish_log is not None:
                    finish_log()

    try:
        return run_console_session(policy, session)
    finally:
        if stats["total"]:
            print(f"汇总/Summary · 到位 {stats['reached']}/{stats['total']} · "
                  f"最大位置误差 {stats['max_pos_mm']:.2f} mm · 最大姿态误差 {stats['max_rot_deg']:.2f}° · "
                  f"最大跟踪误差 {stats['max_track_deg']:.2f}°", flush=True)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
