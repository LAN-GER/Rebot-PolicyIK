"""围绕指定 TCP 中心做 X/Y/Z/Roll/Pitch/Yaw 六轴往复运动，用于观察跟踪与稳定效果。
Sweep TCP back and forth along X, Y, Z, Roll, Pitch, Yaw around a center pose (default 0.3 0 0.5).
"""

from math import isfinite, radians
from pathlib import Path
from time import sleep

import numpy as np
import pinocchio as pin

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.console import print_device, print_motion_report, run_console_session
from rebot_policyik_sdk.controllers import RebotArmEndPose
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/rebotarm_rs_dynamics.yaml"
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 60.
FINE_SPEED_DEG_S = 15.
HOME_SPEED_DEG_S = 45.


def _build_steps(center_xyz, center_rpy, pos_amp, rot_amp, axes):
    cx, cy, cz = center_xyz
    cr, cp, cyaw = center_rpy
    center = (cx, cy, cz, cr, cp, cyaw)
    axis_index = {name: i for i, name in enumerate(AXES)}
    steps = []
    for axis in axes:
        idx = axis_index[axis]
        amp = pos_amp if idx < 3 else rot_amp
        pos_pose = list(center)
        neg_pose = list(center)
        pos_pose[idx] += amp
        neg_pose[idx] -= amp
        label = axis.upper()
        steps.append((f"+{label}", tuple(pos_pose)))
        steps.append((f"-{label}", tuple(neg_pose)))
        steps.append((f"center({label})", center))
    return center, steps


def _run_step(ctrl, label, pose, *, hold_s, details, stats):
    report = {}
    reached = ctrl.move_to_ik(*pose, diagnostics=report)
    status = "ok" if reached else f"failed ({short_reason(ctrl.last_error or 'unknown')})"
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


def _check_offline(arm, center, steps):
    geometry = arm.policy._geometry
    start = np.deg2rad([0, 80, 75, 0, 0, 0] if arm.policy.hardware_config.arm == "rs" else [0, -80, -75, 0, 0, 0])
    _, q_center = geometry.plan(start, np.asarray(center[:3]), 0.001, None, pin.rpy.rpyToMatrix(*center[3:]))
    q_cur = q_center
    for label, pose in steps:
        _, q_cur = geometry.plan(q_cur, np.asarray(pose[:3]), 0.001, None, pin.rpy.rpyToMatrix(*pose[3:]))
    print(f"离线规划通过 / Offline planning passed · 中心/Center {center[:3]} · 路点/Steps {len(steps) + 1}", flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="硬件/动力学配置 / Hardware or dynamics YAML (default: rebotarm_rs_dynamics.yaml)")
    parser.add_argument("--center", nargs=3, type=float, default=[0.3, 0.0, 0.5], metavar=("X", "Y", "Z"),
                        help="TCP 中心坐标 (m) / Center XYZ in metres (default: 0.3 0 0.5)")
    parser.add_argument("--center-rpy-deg", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("R", "P", "Y"),
                        help="中心姿态 (度) / Center RPY in degrees (default: 0 0 0)")
    parser.add_argument("--pos-amp", type=float, default=0.05, metavar="M",
                        help="X/Y/Z 单边行程 (m) / Translation amplitude per axis (default: 0.05)")
    parser.add_argument("--rot-amp-deg", type=float, default=20.0, metavar="DEG",
                        help="Roll/Pitch/Yaw 单边摆幅 (度) / Rotation amplitude per axis (default: 20)")
    parser.add_argument("--axes", nargs="+", choices=AXES, default=list(AXES),
                        help="测试轴顺序 / Axes to sweep (default: x y z roll pitch yaw)")
    parser.add_argument("--cycles", type=int, default=1,
                        help="往复轮数（0 为循环直到 Ctrl+C）/ Sweep cycles, 0 to loop until Ctrl+C (default: 1)")
    parser.add_argument("--hold-s", type=float, default=0.5,
                        help="每个端点停顿观察秒数 / Pause at each endpoint in seconds (default: 0.5)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=DEFAULT_SPEED_DEG_S, metavar="DEG/S",
                        help="每轴路径速度上限 / Joint speed limit (°/s, default: %(default)g)")
    parser.add_argument("--timeout", type=float, default=20.0, help="单段目标时限 / Timeout per move (s)")
    parser.add_argument("--details", action="store_true", help="显示逐轴运动诊断 / Show detailed motion diagnostics")
    parser.add_argument("--check-only", action="store_true", help="仅离线检查路径规划 / Plan all waypoints offline")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()

    if not all(map(isfinite, (*args.center, *args.center_rpy_deg, args.pos_amp, args.rot_amp_deg, args.hold_s, args.timeout))):
        parser.error("所有数值参数必须为有限数 / All numeric arguments must be finite")
    if args.pos_amp <= 0 or args.rot_amp_deg <= 0 or args.hold_s < 0 or args.timeout <= 0 or args.cycles < 0:
        parser.error("幅值与时限须为正数，停顿与轮数须非负 / Use positive amplitudes/timeout and nonnegative hold/cycles")
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")

    center_rpy = tuple(radians(v) for v in args.center_rpy_deg)
    center, steps = _build_steps(tuple(args.center), center_rpy, args.pos_amp, radians(args.rot_amp_deg), args.axes)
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
        print(f"RS · {config.rs_tracking} · kp={[j.kp for j in config.joints]} kd={[j.kd for j in config.joints]}")
    print(f"中心/Center XYZ={args.center} m  RPY={args.center_rpy_deg}° · "
          f"幅值/Amp ±{args.pos_amp*1000:.0f} mm / ±{args.rot_amp_deg:g}° · 轴/Axes {' '.join(args.axes)}",
          flush=True)

    if args.check_only:
        _check_offline(arm, center, steps)
        return 0

    ctrl = RebotArmEndPose(arm, timeout=args.timeout)
    stats = dict(total=0, reached=0, max_pos_mm=0., max_rot_deg=0., max_track_deg=0.)

    def session():
        with ctrl:
            ctrl.start()
            print("\n移动到中心点 / Moving to center...", flush=True)
            if not _run_step(ctrl, "CENTER", center, hold_s=args.hold_s, details=args.details, stats=stats):
                return 1
            cycle = 0
            while args.cycles == 0 or cycle < args.cycles:
                cycle += 1
                tag = f"{cycle}/{args.cycles}" if args.cycles else f"{cycle}/∞"
                print(f"\n--- 第 {tag} 轮 / Cycle {tag} (Ctrl+C 回零退出 / Ctrl+C to home and exit) ---", flush=True)
                for label, pose in steps:
                    _run_step(ctrl, label, pose, hold_s=args.hold_s, details=args.details, stats=stats)
            print("\n测试完成，正在回零 / Sweep finished, homing...", flush=True)
            return 0

    try:
        return run_console_session(arm.policy, session)
    finally:
        if stats["total"]:
            print(f"汇总/Summary · 到位 {stats['reached']}/{stats['total']} · "
                  f"最大位置误差 {stats['max_pos_mm']:.2f} mm · 最大姿态误差 {stats['max_rot_deg']:.2f}° · "
                  f"最大跟踪误差 {stats['max_track_deg']:.2f}°", flush=True)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
