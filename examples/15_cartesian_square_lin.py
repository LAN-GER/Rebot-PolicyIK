"""B601 笛卡尔直线（lin）正面（YZ）与基座面（XY）画正方形示例 / Draw front (YZ) and base (XY) squares with Cartesian lin."""

import csv
from bisect import bisect_right
from contextlib import contextmanager, nullcontext
from math import isfinite, radians
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import numpy as np
import pinocchio as pin

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device, run_console_session, short_reason
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, MAX_RIPPLE_LEAD_S, load_config
from rebot_policyik_sdk.servo_io import FINE_SPEED_DEG_S, add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 40.
HOME_SPEED_DEG_S = 45.
COMMAND_FIELDS = ("tau_cmd", "tau_ripple", "tau_ripple_140", "tau_ripple_240", "ripple_guard", "tau_limited")


def _configure_wrist_240(policy, mode, overrides=None):
    """Apply per-order settings only to this arm instance before enabling any joint."""
    if mode is None and not overrides:
        return
    overrides = overrides or {}
    tracking = policy._policy.tracking
    ripple = tracking.urdf_ripple if tracking is not None else policy._policy.urdf_ripple
    requested = (4, 5) if mode is not None else overrides.keys()
    for j in requested:
        if ripple is None or not ripple.harmonic_scale(j, 240):
            raise ValueError(f"需要 J{j+1} 已配置有效的 240 阶补偿 / "
                             f"J{j+1} needs an active 240th harmonic in the profile")
    leads = np.broadcast_to(policy.hardware_config.ripple_lead_s, (6,))
    summary = []
    for j in (4, 5):
        scale, lead_ms = overrides.get(j, (None, None))
        axis_lead = float(leads[j])
        if mode == "off":
            ripple.mute_harmonic(j, 240)
        elif j in overrides:
            ripple.override_harmonic(j, 240, scale=scale, axis_lead_s=axis_lead,
                                     lead_s=None if lead_ms is None else lead_ms / 1000.)
        lead_ms = axis_lead * 1000. if lead_ms is None else lead_ms
        summary.append(f"J{j+1} [140={ripple.harmonic_scale(j, 140) or 0.:g}/{axis_lead*1000:g}ms, "
                       f"240={ripple.harmonic_scale(j, 240) or 0.:g}/{lead_ms:g}ms]")
    state = "custom" if overrides else mode
    print(f"腕部波纹比例/提前量 · Wrist ripple scale/lead · 240={state} · " + " · ".join(summary), flush=True)


def _reference_at(history, stamp, origin):
    """Last successful command at feedback time. Interpolate only the angle."""
    right = bisect_right(history, (stamp, np.inf))
    if not right:
        return (np.nan,) * (3 + len(COMMAND_FIELDS))
    sent, position, *command = history[right - 1]
    if stamp == sent:
        interpolated = position
    elif right == len(history):
        interpolated = np.nan  # No later command yet. Never extrapolate.
    else:
        after, target = history[right][:2]
        interpolated = position + (target - position) * ((stamp - sent) / (after - sent))
    return sent - origin, position, interpolated, *command


@contextmanager
def _record_csv(policy, stream, history):
    """Record fresh feedback snapshots. Keep the original 56 columns first."""
    if stream is None:
        yield lambda label: None
        return

    writer = csv.writer(stream)
    fields = ("q_ref", "q_meas", "dq", "tau", "t_feedback_s", "feedback_seq",
              "t_ref_s", "q_ref_sync", "q_ref_interp", *COMMAND_FIELDS)
    writer.writerow(["t_s", "step", *(f"{field}_{i}" for field in fields for i in range(1, 7))])
    stop = Event()
    step = None
    count = 0
    bus = policy._bus
    with policy._changed:
        start = monotonic()
        initial = bus.sequences.copy() if bus.sequences is not None else None

    def set_step(label):
        nonlocal step
        with policy._changed:
            step = label

    def sample():
        nonlocal count
        previous = initial
        pending = None

        def fresh():
            return (step is not None and policy._ready and bus.sequences is not None
                    and bus.sequences != previous)

        try:
            finished = False
            while not finished or pending is not None:
                with policy._changed:
                    policy._changed.wait_for(lambda: stop.is_set() or fresh())
                    # Delay writing by one feedback tick so a later send can bracket the sample.
                    row, pending = pending, None
                    if row is not None:
                        stamp, label, ref, measured, velocity, torque, times, seq = row
                        aligned = [_reference_at(axis, ts, start) for axis, ts in zip(history, times)]
                    if not finished and fresh():
                        previous = bus.sequences.copy()
                        speed = policy._velocity if policy._motor_velocity is None else policy._motor_velocity
                        pending = (monotonic() - start, step, policy._policy.reference.copy(),
                                   policy._previous_q.copy(), speed.copy(), bus.torques.copy(),
                                   policy._axis_stamps.copy(), previous)
                    finished = stop.is_set()
                if row is not None:
                    writer.writerow((stamp, label, *ref, *measured, *velocity, *torque,
                                     *(times - start), *seq, *(value for col in zip(*aligned) for value in col)))
                    count += 1
                    if count % 100 == 0:
                        stream.flush()
        except Exception as exc:
            print(f"日志采集中断 / CSV logging stopped · {short_reason(exc)}", flush=True)

    thread = Thread(target=sample, name="square-csv-logger", daemon=True)
    thread.start()
    try:
        yield set_step
    finally:
        with policy._changed:
            stop.set()
            policy._changed.notify_all()
        thread.join(timeout=1.)  # A slow disk must not indefinitely delay policy.__exit__.
        print(f"遥测日志 / Telemetry CSV: {stream.name} ({count} samples)", flush=True)


def _square_vertices(plane: str, center: tuple[float, float, float], side: float) -> list[tuple[float, float, float]]:
    cx, cy, cz = center
    h = 0.5 * side
    if plane == "front":
        # 正面：竖直 YZ 平面（固定 X）
        return [
            (cx, cy + h, cz + h),
            (cx, cy - h, cz + h),
            (cx, cy - h, cz - h),
            (cx, cy + h, cz - h),
            (cx, cy + h, cz + h),
        ]
    if plane == "base":
        # 基座面：水平 XY 平面（固定 Z）
        return [
            (cx + h, cy + h, cz),
            (cx + h, cy - h, cz),
            (cx - h, cy - h, cz),
            (cx - h, cy + h, cz),
            (cx + h, cy + h, cz),
        ]
    raise ValueError(f"Unsupported plane: {plane}")


def _check_offline(arm, planes, front_center, base_center, side, front_rpy_rad, base_rpy_rad, tolerance):
    geom = arm.policy._geometry
    # DM's all-zero folded pose is not its configured parking pose.
    q_cur = geom.home.copy()
    for plane in planes:
        center = front_center if plane == "front" else base_center
        rpy_rad = front_rpy_rad if plane == "front" else base_rpy_rad
        rot = pin.rpy.rpyToMatrix(*rpy_rad)
        verts = _square_vertices(plane, center, side)
        _, q_cur = geom.plan(q_cur, np.asarray(verts[0], dtype=float), tolerance, rotation=rot)
        label = "正面 YZ" if plane == "front" else "基座面 XY"
        for i in range(len(verts) - 1):
            a, b = verts[i], verts[i + 1]
            knots, q_end, _ = geom.plan_linear(
                q_cur, np.asarray(b, dtype=float), tolerance, rot, reference=q_cur, parameterization="chord",
            )
            q_cur = q_end.copy()
            print(f"  [{label} 边 {i + 1}/4] {tuple(round(v, 3) for v in a)} -> {tuple(round(v, 3) for v in b)} · knots={len(knots)} ok")
    print(f"离线校验通过 / Offline linear square planning passed · 平面/Planes {planes} · 边长/Side {side*1000:.0f} mm")


def _print_edge(label, reached, error, report):
    status = "ok" if reached else f"failed ({short_reason(error or 'unknown')})"
    parts = [f"  {label:14s} {status}"]
    if report.get("elapsed_s") is not None:
        parts.append(f"{report['elapsed_s']:.2f} s")
    if report.get("position_error_mm") is not None:
        parts.append(f"pos_err {report['position_error_mm']:.2f} mm")
    if report.get("rotation_error_deg") is not None:
        parts.append(f"rot_err {report['rotation_error_deg']:.2f}°")
    track = report.get("tracking_error_deg")
    if track:
        worst = max(range(len(track)), key=lambda i: abs(track[i]))
        parts.append(f"track J{worst + 1} {track[worst]:+.2f}°")
    print(" · ".join(parts), flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="机械臂配置 / Arm profile YAML (default: rebotarm_rs.yaml)")
    parser.add_argument("--planes", nargs="+", choices=("front", "base"), default=["front", "base"],
                        help="绘制平面：front 正面(YZ) / base 基座面(XY) (default: front base)")
    parser.add_argument("--side", type=float, default=0.16, metavar="M",
                        help="正方形边长 (m) / Square side length in metres (default: 0.16)")
    parser.add_argument("--front-center", nargs=3, type=float, default=[0.30, 0.00, 0.36], metavar=("X", "Y", "Z"),
                        help="正面正方形中心 (m) / Front YZ square center (default: 0.30 0.00 0.36)")
    parser.add_argument("--base-center", nargs=3, type=float, default=[0.28, 0.00, 0.08], metavar=("X", "Y", "Z"),
                        help="基座面正方形中心 (m) / Base XY square center (default: 0.28 0.00 0.08)")
    parser.add_argument("--front-rpy-deg", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("R", "P", "Y"),
                        help="正面绘制末端姿态 RPY (度，默认垂直朝前) / Front plane TCP RPY (default: 0 0 0)")
    parser.add_argument("--base-rpy-deg", nargs=3, type=float, default=[0.0, 90.0, 0.0], metavar=("R", "P", "Y"),
                        help="基座面绘制末端姿态 RPY (度，默认垂直朝下指向基座面) / Base plane TCP RPY (default: 0 90 0)")
    parser.add_argument("--cycles", type=int, default=1,
                        help="循环轮数（0 为一直画直到 Ctrl+C 安全回零）/ Loops (0 to loop until Ctrl+C, default: 1)")
    parser.add_argument("--tolerance", type=float, default=0.002, metavar="M",
                        help="顶点到位容差 (m) / Vertex arrival tolerance in metres (default: 0.002)")
    parser.add_argument("--no-refine", action="store_true",
                        help="直线段末端跳过 PPO 精修以获得更连贯的转角过渡 / Skip terminal PPO refinement on lin edges")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=None, metavar="DEG/S",
                        help=f"每轴路径速度上限 / Joint speed limit (°/s, default: YAML or {DEFAULT_SPEED_DEG_S:g})")
    parser.add_argument("--timeout", type=float, default=25.0, help="单段超时时间 (s) / Per-segment timeout (s)")
    parser.add_argument("--check-only", action="store_true", help="仅离线校验直线轨迹与碰撞 / Verify offline")
    parser.add_argument("--wrist-240", choices=("on", "off"),
                        help="仅切换 J5/J6 的 240 阶波纹，on 可单独调参，off 置零，140 阶不变 / "
                             "Use profile gains or mute only J5/J6 order 240 for this run")
    for joint in (5, 6):
        parser.add_argument(f"--j{joint}-240-scale", type=float, metavar="GAIN",
                            help=f"J{joint} 240 阶绝对幅值比例 0–1，默认沿用配置 / Absolute URDF gain before roll-off")
        parser.add_argument(f"--j{joint}-240-lead-ms", type=float, metavar="MS",
                            help=f"J{joint} 240 阶绝对提前量 0–{MAX_RIPPLE_LEAD_S*1000:g} ms，默认沿用配置 / "
                                 "Replace the profile lead for this order only")
    parser.add_argument("--log-csv", type=Path, metavar="PATH",
                        help="按反馈帧记录六轴同步遥测、下发力矩及波纹分量 / Log aligned feedback, MIT torque and ripple")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    overrides = {}
    for joint in (5, 6):
        scale = getattr(args, f"j{joint}_240_scale")
        lead_ms = getattr(args, f"j{joint}_240_lead_ms")
        if scale is not None and not 0. <= scale <= 1.:
            parser.error(f"--j{joint}-240-scale 有效范围 / Range: 0–1")
        if lead_ms is not None and not 0. <= lead_ms <= MAX_RIPPLE_LEAD_S * 1000.:
            parser.error(f"--j{joint}-240-lead-ms 有效范围 / Range: 0–{MAX_RIPPLE_LEAD_S*1000:g} ms")
        if scale is not None or lead_ms is not None:
            overrides[joint - 1] = (scale, lead_ms)
    if overrides and args.wrist_240 == "off":
        parser.error("--wrist-240 off 不能同时设置单轴 240 阶参数 / Cannot tune disabled wrist harmonics")
    quiet_planner()

    numerics = (args.side, *args.front_center, *args.base_center,
                *args.front_rpy_deg, *args.base_rpy_deg, args.tolerance, args.timeout)
    if not all(map(isfinite, numerics)) or args.side <= 0 or args.tolerance <= 0 or args.timeout <= 0 or args.cycles < 0:
        parser.error("边长、容差、超时必须为正有限数，循环轮数须 ≥ 0（0 表示一直画）")
    if args.max_joint_speed_deg_s is None:
        cfg_default = load_config(args.config).default_max_joint_speed_deg_s
        args.max_joint_speed_deg_s = DEFAULT_SPEED_DEG_S if cfg_default is None else cfg_default
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")

    front_rpy_rad = tuple(radians(v) for v in args.front_rpy_deg)
    base_rpy_rad = tuple(radians(v) for v in args.base_rpy_deg)
    fine_deg_s = min(args.max_joint_speed_deg_s, FINE_SPEED_DEG_S)
    arm = RebotArm(args.config, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_deg_s), max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    print_device(arm.policy)
    _configure_wrist_240(arm.policy, args.wrist_240, overrides)
    print(f"平面/Planes={args.planes} · 边长/Side={args.side*1000:.0f} mm · "
          f"正面RPY={args.front_rpy_deg}° · 基座面RPY={args.base_rpy_deg}° · "
          f"速度/Speed={args.max_joint_speed_deg_s:g}°/s · refine={not args.no_refine}", flush=True)

    if args.check_only:
        _check_offline(arm, args.planes, tuple(args.front_center), tuple(args.base_center),
                       args.side, front_rpy_rad, base_rpy_rad, args.tolerance)
        return

    policy = arm.policy

    def run():
        # Open the output before starting the arm, and stop sampling before the return home.
        output = nullcontext()
        trace = nullcontext()
        if args.log_csv is not None:
            trace = policy._bus.record_sent_references(include_torque=True)
            args.log_csv.parent.mkdir(parents=True, exist_ok=True)
            output = args.log_csv.open("w", newline="", encoding="utf-8")
        with output as stream, trace as history, policy, _record_csv(policy, stream, history) as set_step:
            round_idx = 0
            while args.cycles == 0 or round_idx < args.cycles:
                round_idx += 1
                if args.cycles == 0:
                    print(f"\n--- 第 {round_idx} 轮 / Cycle {round_idx} (Ctrl+C 安全回零退出 / Ctrl+C to home and exit) ---", flush=True)
                for plane in args.planes:
                    center = tuple(args.front_center) if plane == "front" else tuple(args.base_center)
                    rpy_rad = front_rpy_rad if plane == "front" else base_rpy_rad
                    rpy_deg = args.front_rpy_deg if plane == "front" else args.base_rpy_deg
                    verts = _square_vertices(plane, center, args.side)
                    title = "正面竖直 YZ 平面" if plane == "front" else "基座水平 XY 平面（末端垂直朝下）"
                    print(f"\n=== {title} / {plane.upper()} square (center={list(center)}, side={args.side*1000:.0f} mm, rpy={rpy_deg}°) ===", flush=True)

                    # 单平面连画从第 2 轮起已在闭合起点上，直接续画；首轮或切换平面时先 move_to_pose 到首顶点
                    if round_idx == 1 or len(args.planes) > 1:
                        set_step(f"{plane.upper()}_START (c{round_idx})")
                        diag = {}
                        err = None
                        try:
                            ok = policy.move_to_pose(*verts[0], *rpy_rad, tolerance=args.tolerance,
                                                     timeout=args.timeout, diagnostics=diag)
                        except Exception as exc:
                            ok, err = False, str(exc)
                        _print_edge(f"{plane.upper()}_START", ok, err, diag)
                        if not ok:
                            raise RuntimeError(f"{plane} 起点移动失败: {err or 'timeout'}")

                    for idx, target in enumerate(verts[1:], start=1):
                        label = f"{plane.upper()}_E{idx} (c{round_idx})"
                        set_step(label)
                        diag = {}
                        err = None
                        try:
                            ok = policy.move_linear_pose(
                                *target, *rpy_rad,
                                tolerance=args.tolerance,
                                timeout=args.timeout,
                                refine=not args.no_refine,
                                diagnostics=diag,
                            )
                        except Exception as exc:
                            ok, err = False, str(exc)
                        _print_edge(label, ok, err, diag)
                        if not ok:
                            raise RuntimeError(f"{plane} 边 {idx} 失败: {err or 'timeout'}")
            print("\n正方形绘制完成，正在回零 / Square demo finished, homing...", flush=True)

    return run_console_session(policy, run)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
