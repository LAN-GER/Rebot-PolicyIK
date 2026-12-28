"""围绕固定 TCP 目标点 (0.3, 0, 0.3) 连续平滑运动示例：
采用连续 C2 样条轨迹（follow_joint_trajectory），全程在 250/500 Hz 伺服环内不间断插值，
彻底消除逐点停顿与重新规划带来的卡顿，同时全程通过 MuJoCo 碰撞与限位校验。

默认 --mode pivot（定尖绕点）：TCP 尖端全程钉在 (0.3, 0, 0.3)（偏差 < 0.2 mm），
机械臂平滑螺旋展开后连续绕 360° 圆锥 2 圈，再平滑完成俯仰/偏航/自转摆动；
也可使用 --mode circle（绕点连续画 YZ / XY 圆）或 --mode both。
"""

import csv
from math import cos, isfinite, pi, radians, sin
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import numpy as np
import pinocchio as pin

from rebot_policyik_sdk import MotionRejected
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.console import print_device, print_motion_report, run_console_session
from rebot_policyik_sdk.motion import ContinuousTrajectoryMotion
from rebot_policyik_sdk.servo_io import FINE_SPEED_DEG_S, add_zero_tolerance_arguments


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/rebotarm_rs.yaml"
MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 45.
HOME_SPEED_DEG_S = 45.


def _solve_pose_ik(policy, q_seed, xyz, rpy, low, high, *, max_iter=80):
    """Damped least-squares continuous IK seeded from q_seed to avoid branch flips."""
    model = policy.model
    data = model.createData()
    frame_id = model.getFrameId(policy.frame)
    R_des = pin.rpy.rpyToMatrix(*rpy)
    q = np.clip(np.asarray(q_seed, dtype=float).copy(), low, high)
    for _ in range(max_iter):
        q_full = policy.model_q(q)
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)
        oMf = data.oMf[frame_id]
        ep = xyz - oMf.translation
        er = pin.log3(R_des @ oMf.rotation.T)
        if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
            return q
        J = pin.computeFrameJacobian(model, data, q_full, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, :6]
        err = np.r_[ep, er]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
        step_norm = np.max(np.abs(dq))
        if step_norm > 0.2:
            dq *= 0.2 / step_norm
        q = np.clip(q + dq, low, high)
    q_full = policy.model_q(q)
    pin.framesForwardKinematics(model, data, q_full)
    oMf = data.oMf[frame_id]
    pos_err = float(np.linalg.norm(xyz - oMf.translation))
    rot_err = float(np.linalg.norm(pin.log3(R_des @ oMf.rotation.T)))
    if pos_err > 1e-3 or rot_err > np.deg2rad(0.5):
        raise MotionRejected(f"连续轨迹 IK 无法收敛 (pos={pos_err*1000:.2f} mm, rot={np.rad2deg(rot_err):.2f}°)")
    return q


def _solve_pose_sequence(policy, geometry, q_start, poses):
    low, high = geometry.ik_low, geometry.ik_high
    q_cur = q_start.copy()
    knots = [q_cur.copy()]
    for xyz, rpy in poses:
        q_cur = _solve_pose_ik(policy, q_cur, np.asarray(xyz, dtype=float), rpy, low, high)
        knots.append(q_cur.copy())
    knots[-1] = q_start.copy()
    return np.asarray(knots, dtype=float)


def _spiral_cone_poses(point_xyz, base_rpy, tilt_rad, loops, samples_per_loop):
    px, py, pz = point_xyz
    br, bp, by = base_rpy
    poses = []
    # Smooth half-turn spiral out from center -> full loops -> smooth half-turn spiral in
    n_ramp = max(12, samples_per_loop // 2)
    for k in range(1, n_ramp + 1):
        u = k / n_ramp
        r = tilt_rad * (0.5 - 0.5 * cos(pi * u))
        az = pi * u
        poses.append(((px, py, pz), (br, bp + r * cos(az), by + r * sin(az))))
    n_main = loops * samples_per_loop
    for k in range(1, n_main + 1):
        az = pi + 2.0 * pi * k / samples_per_loop
        poses.append(((px, py, pz), (br, bp + tilt_rad * cos(az), by + tilt_rad * sin(az))))
    for k in range(1, n_ramp + 1):
        u = k / n_ramp
        r = tilt_rad * (0.5 + 0.5 * cos(pi * u))
        az = pi + 2.0 * pi * loops + pi * u
        poses.append(((px, py, pz), (br, bp + r * cos(az), by + r * sin(az))))
    return poses


def _single_axis_pivot_poses(point_xyz, base_rpy, axis, amp, repeats=2, samples_per_repeat=36):
    px, py, pz = point_xyz
    br, bp, by = base_rpy
    poses = []
    total = repeats * samples_per_repeat
    for k in range(1, total + 1):
        ang = amp * sin(2.0 * pi * k / samples_per_repeat)
        rpy = [br, bp, by]
        rpy[axis] += ang
        poses.append(((px, py, pz), tuple(rpy)))
    return poses


def _spiral_circle_poses(point_xyz, base_rpy, plane, radius, loops, samples_per_loop):
    px, py, pz = point_xyz
    poses = []
    n_ramp = max(12, samples_per_loop // 2)

    def offset(r, ang):
        if plane == "YZ":
            return (px, py + r * cos(ang), pz + r * sin(ang))
        return (px + r * cos(ang), py + r * sin(ang), pz)

    for k in range(1, n_ramp + 1):
        u = k / n_ramp
        r = radius * (0.5 - 0.5 * cos(pi * u))
        poses.append((offset(r, pi * u), base_rpy))
    n_main = loops * samples_per_loop
    for k in range(1, n_main + 1):
        poses.append((offset(radius, pi + 2.0 * pi * k / samples_per_loop), base_rpy))
    for k in range(1, n_ramp + 1):
        u = k / n_ramp
        r = radius * (0.5 + 0.5 * cos(pi * u))
        poses.append((offset(r, pi + 2.0 * pi * loops + pi * u), base_rpy))
    return poses


def _build_trajectories(policy, geometry, q_center, point_xyz, base_rpy, *,
                        mode, tilt_rad, roll_rad, radius, samples_per_loop, loops):
    trajs = []
    if mode in ("pivot", "both"):
        cone_poses = _spiral_cone_poses(point_xyz, base_rpy, tilt_rad, loops, samples_per_loop)
        trajs.append((f"CONE×{loops}", _solve_pose_sequence(policy, geometry, q_center, cone_poses)))
        for label, axis, amp in ((f"PITCH×{loops}", 1, tilt_rad), (f"YAW×{loops}", 2, tilt_rad), (f"ROLL×{loops}", 0, roll_rad)):
            axis_poses = _single_axis_pivot_poses(point_xyz, base_rpy, axis, amp, repeats=loops)
            trajs.append((label, _solve_pose_sequence(policy, geometry, q_center, axis_poses)))
    if mode in ("circle", "both"):
        yz_poses = _spiral_circle_poses(point_xyz, base_rpy, "YZ", radius, loops, samples_per_loop)
        trajs.append((f"CIRCLE-YZ×{loops}", _solve_pose_sequence(policy, geometry, q_center, yz_poses)))
        xy_poses = _spiral_circle_poses(point_xyz, base_rpy, "XY", radius, loops, samples_per_loop)
        trajs.append((f"CIRCLE-XY×{loops}", _solve_pose_sequence(policy, geometry, q_center, xy_poses)))
    return trajs


def _check_offline(arm, point_xyz, base_rpy, *, mode, tilt_rad, roll_rad, radius, samples_per_loop, loops, speed_rad):
    policy = arm.policy._policy
    geometry = arm.policy._geometry
    start = np.deg2rad([0, 80, 75, 0, 0, 0] if arm.policy.hardware_config.arm == "rs" else [0, -80, -75, 0, 0, 0])
    _, q_center = geometry.plan(start, np.asarray(point_xyz), 0.002, None, pin.rpy.rpyToMatrix(*base_rpy))
    trajs = _build_trajectories(
        policy, geometry, q_center, point_xyz, base_rpy,
        mode=mode, tilt_rad=tilt_rad, roll_rad=roll_rad, radius=radius,
        samples_per_loop=samples_per_loop, loops=loops,
    )
    planner = geometry.planner
    planner.sync()
    for name, knots in trajs:
        for a, b in zip(knots, knots[1:]):
            if not planner.edge_valid(a, b):
                raise MotionRejected(f"{name} 轨迹碰撞或超限")
        goal, rot, _ = policy.fk(knots[-1])
        motion = ContinuousTrajectoryMotion(geometry, policy, knots, speed_rad, goal, rot)
        max_tcp_mm = 0.0
        for u in np.linspace(0., 1., max(80, len(knots) * 2)):
            qu = np.asarray(motion.segment.spline(u), dtype=float)
            if not planner.valid(qu):
                raise MotionRejected(f"{name} 样条中段碰撞或超限")
            if name.startswith(("CONE", "PITCH", "YAW", "ROLL")):
                max_tcp_mm = max(max_tcp_mm, float(np.linalg.norm(policy.fk(qu)[0] - point_xyz) * 1000.0))
        extra = f" · 最大定点偏移 {max_tcp_mm:.2f} mm" if name.startswith(("CONE", "PITCH", "YAW", "ROLL")) else ""
        print(f"  [{name:14s}] knots={len(knots):3d} · dur={motion.segment.duration:.2f} s{extra}", flush=True)
    print(f"离线连续轨迹规划通过 / Offline continuous planning passed · 目标点/Point {point_xyz}", flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="机械臂配置 / Arm profile YAML (default: rebotarm_rs.yaml)")
    parser.add_argument("--point", nargs=3, type=float, default=[0.3, 0.0, 0.3], metavar=("X", "Y", "Z"),
                        help="TCP 固定目标点 (m) / Target TCP point XYZ in metres (default: 0.3 0 0.3)")
    parser.add_argument("--center-rpy-deg", nargs=3, type=float, default=[0.0, 25.0, 0.0], metavar=("R", "P", "Y"),
                        help="基准姿态 (度) / Base RPY in degrees (default: 0 25 0)")
    parser.add_argument("--mode", choices=("pivot", "circle", "both"), default="pivot",
                        help="运动模式：pivot 定尖绕点 / circle 绕点画圆 / both 两者连跑 (default: pivot)")
    parser.add_argument("--tilt-deg", type=float, default=25.0, metavar="DEG",
                        help="pivot 模式圆锥与俯仰/偏航倾角 (度) / Pivot tilt (default: 25)")
    parser.add_argument("--roll-deg", type=float, default=50.0, metavar="DEG",
                        help="pivot 模式自转角度 (度) / Roll spin amplitude (default: 50)")
    parser.add_argument("--radius", type=float, default=0.06, metavar="M",
                        help="circle 模式画圆半径 (m) / Circle radius in metres (default: 0.06)")
    parser.add_argument("--samples-per-loop", type=int, default=48,
                        help="每圈连续 IK 采样点数 / IK knots per full loop (default: 48)")
    parser.add_argument("--loops", type=int, default=2,
                        help="圆锥/圆周连续圈数 / Continuous loops (default: 2)")
    parser.add_argument("--cycles", type=int, default=1,
                        help="总轮数（0 为循环直到 Ctrl+C）/ Cycles, 0 to loop until Ctrl+C (default: 1)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=None, metavar="DEG/S",
                        help=f"每轴路径速度上限 / Joint speed limit (°/s, default: YAML or {DEFAULT_SPEED_DEG_S:g})")
    parser.add_argument("--details", action="store_true", help="显示逐段运动诊断 / Show detailed motion diagnostics")
    parser.add_argument("--log-csv", type=Path, default=None, metavar="PATH",
                        help="按 100 Hz 记录参考/实测角度、速度与力矩 CSV")
    parser.add_argument("--check-only", action="store_true", help="仅离线检查连续轨迹规划 / Verify splines offline")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()

    numerics = (*args.point, *args.center_rpy_deg, args.tilt_deg, args.roll_deg, args.radius)
    if not all(map(isfinite, numerics)):
        parser.error("所有数值参数必须为有限数 / All numeric arguments must be finite")
    if (args.tilt_deg <= 0 or args.roll_deg <= 0 or args.radius <= 0
            or args.samples_per_loop < 16 or args.loops < 1 or args.cycles < 0):
        parser.error("倾角/半径/圈数须为正数，每圈采样点至少 16，轮数须非负")
    if args.max_joint_speed_deg_s is None:
        from rebot_policyik_sdk.hardware_config import load_config
        cfg_default = load_config(args.config).default_max_joint_speed_deg_s
        args.max_joint_speed_deg_s = DEFAULT_SPEED_DEG_S if cfg_default is None else cfg_default
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")

    point_xyz = tuple(args.point)
    base_rpy = tuple(radians(v) for v in args.center_rpy_deg)
    speed_rad = radians(args.max_joint_speed_deg_s)
    fine_deg_s = min(args.max_joint_speed_deg_s, FINE_SPEED_DEG_S)

    arm = RebotArm(args.config, max_joint_speed=speed_rad,
                   max_fine_speed=radians(fine_deg_s), max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    config = arm.policy.hardware_config
    print_device(arm.policy)
    if config.rs_tracking:
        print(f"RS · {config.rs_tracking} · {config.rate:g} Hz · kp={[j.kp for j in config.joints]} kd={[j.kd for j in config.joints]}")
    else:
        print(f"{config.arm.upper()} · MIT · {config.rate:g} Hz · kp={[j.kp for j in config.joints]} kd={[j.kd for j in config.joints]}")
    print(f"目标点/Point XYZ={args.point} m  基准姿态/Base RPY={args.center_rpy_deg}° · 模式/Mode {args.mode} (连续 C2 样条) · "
          f"倾角/Tilt ±{args.tilt_deg:g}° · 自转/Roll ±{args.roll_deg:g}° · 半径/Radius {args.radius*1000:.0f} mm · "
          f"速度/Speed {args.max_joint_speed_deg_s:g}°/s", flush=True)

    if args.check_only:
        _check_offline(
            arm, point_xyz, base_rpy, mode=args.mode,
            tilt_rad=radians(args.tilt_deg), roll_rad=radians(args.roll_deg),
            radius=args.radius, samples_per_loop=args.samples_per_loop,
            loops=args.loops, speed_rad=speed_rad,
        )
        return 0

    policy = arm.policy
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

        thread = Thread(target=sample, name="orbit-csv-logger", daemon=True)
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
                print("\n移动到 TCP 目标点 / Moving to target TCP point...", flush=True)
                active_step[0] = "CENTER"
                report = {}
                if not policy.move_to_pose(*point_xyz, *base_rpy, tolerance=0.002, timeout=20.0, diagnostics=report):
                    print_motion_report(report, details=True)
                    return 1
                print(f"  CENTER         ok · {report.get('elapsed_s', 0.):.2f} s · "
                      f"pos_err {report.get('position_error_mm', 0.):.2f} mm · "
                      f"rot_err {report.get('rotation_error_deg', 0.):.2f}°", flush=True)

                if args.details:
                    print_motion_report(report, details=True)

                # Build continuous trajectories anchored at FK(q_center) to avoid a boundary step.
                q_center = policy._policy.reference.copy()
                ref_xyz, ref_rot, _ = policy._policy.fk(q_center)
                ref_rpy = tuple(float(v) for v in pin.rpy.matrixToRpy(ref_rot))
                trajs = _build_trajectories(
                    policy._policy, policy._geometry, q_center, tuple(float(v) for v in ref_xyz), ref_rpy,
                    mode=args.mode, tilt_rad=radians(args.tilt_deg), roll_rad=radians(args.roll_deg),
                    radius=args.radius, samples_per_loop=args.samples_per_loop, loops=args.loops,
                )

                cycle = 0
                while args.cycles == 0 or cycle < args.cycles:
                    cycle += 1
                    tag = f"{cycle}/{args.cycles}" if args.cycles else f"{cycle}/∞"
                    print(f"\n--- 第 {tag} 轮 / Cycle {tag} (Ctrl+C 回零退出 / Ctrl+C to home and exit) ---", flush=True)
                    for name, knots in trajs:
                        active_step[0] = name
                        rep = {}
                        ok = policy.follow_joint_trajectory(knots, speed=speed_rad, diagnostics=rep)
                        status = "ok" if ok else "failed"
                        paced = rep.get("tracking_limited_frames") or 0
                        extra = f" · pace={paced}" if paced else ""
                        print(f"  {name:14s} {status} · {rep.get('elapsed_s', 0.):.2f} s · "
                              f"pos_err {rep.get('position_error_mm', 0.):.2f} mm · "
                              f"rot_err {rep.get('rotation_error_deg', 0.):.2f}°{extra}", flush=True)
                        if args.details or not ok:
                            print_motion_report(rep, details=args.details)
                active_step[0] = "HOME"
                print("\n测试完成，正在回零 / Demo finished, homing...", flush=True)
                return 0
            finally:
                if finish_log is not None:
                    finish_log()

    return run_console_session(policy, session)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
