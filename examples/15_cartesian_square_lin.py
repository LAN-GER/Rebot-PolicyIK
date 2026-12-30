"""B601 笛卡尔直线（lin）正面（YZ）与基座面（XY）画正方形示例 / Draw front (YZ) and base (XY) squares with Cartesian lin."""

from math import isfinite, radians
import numpy as np
import pinocchio as pin

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device, run_console_session, short_reason
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from rebot_policyik_sdk.servo_io import FINE_SPEED_DEG_S, add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 40.
HOME_SPEED_DEG_S = 45.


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
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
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
    print(f"平面/Planes={args.planes} · 边长/Side={args.side*1000:.0f} mm · "
          f"正面RPY={args.front_rpy_deg}° · 基座面RPY={args.base_rpy_deg}° · "
          f"速度/Speed={args.max_joint_speed_deg_s:g}°/s · refine={not args.no_refine}", flush=True)

    if args.check_only:
        _check_offline(arm, args.planes, tuple(args.front_center), tuple(args.base_center),
                       args.side, front_rpy_rad, base_rpy_rad, args.tolerance)
        return

    policy = arm.policy

    def run():
        with policy:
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
                        _print_edge(f"{plane.upper()}_E{idx} (c{round_idx})", ok, err, diag)
                        if not ok:
                            raise RuntimeError(f"{plane} 边 {idx} 失败: {err or 'timeout'}")
            print("\n正方形绘制完成，正在回零 / Square demo finished, homing...", flush=True)

    return run_console_session(policy, run)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
