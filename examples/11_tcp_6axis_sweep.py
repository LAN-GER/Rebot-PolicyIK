"""围绕指定 TCP 中心做 X/Y/Z/Roll/Pitch/Yaw 六轴连续平滑往复运动（C2 样条流式执行），用于观察跟踪与稳定效果。
Continuously sweep TCP back and forth along X, Y, Z, Roll, Pitch, Yaw around (0.3, 0, 0.4) using C2 splines.
"""

import csv
from math import isfinite, pi, radians, sin
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np
import pinocchio as pin

from rebot_policyik_sdk import MotionRejected
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.console import print_device, print_motion_report, run_console_session
from rebot_policyik_sdk.motion import ContinuousTrajectoryMotion
from rebot_policyik_sdk.servo_io import FINE_SPEED_DEG_S, add_zero_tolerance_arguments


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config/rebotarm_rs.yaml"
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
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


def _build_axis_trajectories(policy, geometry, q_center, center_xyz, center_rpy,
                             pos_amp, rot_amps, axes, repeats=2, samples_per_repeat=36):
    amps = {
        "x": pos_amp, "y": pos_amp, "z": pos_amp,
        "roll": rot_amps[0], "pitch": rot_amps[1], "yaw": rot_amps[2],
    }
    axis_index = {name: i for i, name in enumerate(AXES)}
    low, high = geometry.ik_low, geometry.ik_high
    trajs = []
    for axis in axes:
        idx = axis_index[axis]
        amp = amps[axis]
        q_cur = q_center.copy()
        knots = [q_cur.copy()]
        total_samples = repeats * samples_per_repeat
        for k in range(1, total_samples + 1):
            offset = amp * sin(2.0 * pi * k / samples_per_repeat)
            xyz = list(center_xyz)
            rpy = list(center_rpy)
            if idx < 3:
                xyz[idx] += offset
            else:
                rpy[idx - 3] += offset
            q_cur = _solve_pose_ik(policy, q_cur, np.asarray(xyz, dtype=float), tuple(rpy), low, high)
            knots.append(q_cur.copy())
        # Close smoothly back to exact q_center
        knots[-1] = q_center.copy()
        trajs.append((f"{axis.upper()}×{repeats}", np.asarray(knots, dtype=float)))
    return trajs


def _print_result(policy, label, reached, error, report, *, details, stats):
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
    if details and "max_send_pose_age_ms" in report:
        parts.append(f"发送完成时反馈最大时差 {report['max_send_pose_age_ms']:.2f} ms")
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


def _check_offline(arm, center_xyz, center_rpy, pos_amp, rot_amps, axes, repeats, tolerance, speed_rad):
    policy = arm.policy._policy
    geometry = arm.policy._geometry
    start = np.deg2rad([0, 80, 75, 0, 0, 0] if arm.policy.hardware_config.arm == "rs" else [0, -80, -75, 0, 0, 0])
    _, q_center = geometry.plan(start, np.asarray(center_xyz), tolerance, None, pin.rpy.rpyToMatrix(*center_rpy))
    trajs = _build_axis_trajectories(
        policy, geometry, q_center, center_xyz, center_rpy, pos_amp, rot_amps, axes, repeats=repeats,
    )
    planner = geometry.planner
    planner.sync()
    for name, knots in trajs:
        for a, b in zip(knots, knots[1:]):
            if not planner.edge_valid(a, b):
                raise MotionRejected(f"{name} 轨迹碰撞或超限")
        goal, rot, _ = policy.fk(knots[-1])
        motion = ContinuousTrajectoryMotion(geometry, policy, knots, speed_rad, goal, rot)
        for u in np.linspace(0., 1., max(80, len(knots) * 2)):
            if not planner.valid(np.asarray(motion.segment.spline(u), dtype=float)):
                raise MotionRejected(f"{name} 样条中段碰撞或超限")
        print(f"  [{name:10s}] knots={len(knots):3d} · dur={motion.segment.duration:.2f} s", flush=True)
    print(f"离线连续轨迹规划通过 / Offline continuous planning passed · 中心/Center {center_xyz} · 轴数/Axes {len(trajs)}", flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="机械臂配置 / Arm profile YAML (default: rebotarm_rs.yaml)")
    parser.add_argument("--center", nargs=3, type=float, default=[0.3, 0.0, 0.4], metavar=("X", "Y", "Z"),
                        help="TCP 中心坐标 (m) / Center XYZ in metres (default: 0.3 0 0.4)")
    parser.add_argument("--center-rpy-deg", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("R", "P", "Y"),
                        help="中心姿态 (度) / Center RPY in degrees (default: 0 0 0)")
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
                        help="每轴结束额外停顿秒数 / Extra pause after each axis in seconds (default: 0)")
    parser.add_argument("--tolerance", type=float, default=0.002, metavar="M",
                        help="中心点到位容差 (m) / Center arrival tolerance in metres (default: 0.002)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=None, metavar="DEG/S",
                        help=f"每轴路径速度上限 / Joint speed limit (°/s, default: YAML or {DEFAULT_SPEED_DEG_S:g})")
    parser.add_argument("--timeout", type=float, default=20.0, help="单段中心点时限 / Timeout for center move (s)")
    parser.add_argument("--details", action="store_true", help="显示逐轴运动诊断 / Show detailed motion diagnostics")
    parser.add_argument("--log-csv", type=Path, default=None, metavar="PATH",
                        help="按 100 Hz 记录参考/实测角度、速度与力矩 CSV 用于抖动频谱分析")
    parser.add_argument("--check-only", action="store_true", help="仅离线检查路径规划 / Plan all trajectories offline")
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
    if args.max_joint_speed_deg_s is None:
        from rebot_policyik_sdk.hardware_config import load_config
        cfg_default = load_config(args.config).default_max_joint_speed_deg_s
        args.max_joint_speed_deg_s = DEFAULT_SPEED_DEG_S if cfg_default is None else cfg_default
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")

    center_xyz = tuple(args.center)
    center_rpy = tuple(radians(v) for v in args.center_rpy_deg)
    rot_amps = (radians(args.roll_amp_deg), radians(args.pitch_amp_deg), radians(args.yaw_amp_deg))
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
    print(f"中心/Center XYZ={args.center} m  RPY={args.center_rpy_deg}° · 连续 C2 样条 · "
          f"幅值/Amp XYZ ±{args.pos_amp*1000:.0f} mm · R/P/Y ±{args.roll_amp_deg:g}°/±{args.pitch_amp_deg:g}°/±{args.yaw_amp_deg:g}° · "
          f"每轴 {args.repeats_per_axis} 次 · 速度/Speed {args.max_joint_speed_deg_s:g}°/s", flush=True)

    if args.check_only:
        _check_offline(arm, center_xyz, center_rpy, args.pos_amp, rot_amps, args.axes,
                       args.repeats_per_axis, args.tolerance, speed_rad)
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
                report = {}
                error = None
                try:
                    reached = policy.move_to_pose(*center_xyz, *center_rpy, tolerance=args.tolerance,
                                                  timeout=args.timeout, diagnostics=report)
                except MotionRejected as exc:
                    reached, error = False, str(exc)
                else:
                    if not reached:
                        error = "目标超时"
                _print_result(policy, "CENTER", reached, error, report, details=args.details, stats=stats)
                if not reached:
                    raise MotionRejected(f"CENTER · {error}")

                # Pre-solve all continuous per-axis splines anchored at FK(q_center) so static
                # MIT gravity offset between q_center and center_xyz never injects a Z step at k=0/-1.
                q_center = policy._policy.reference.copy()
                ref_xyz, ref_rot, _ = policy._policy.fk(q_center)
                ref_rpy = tuple(float(v) for v in pin.rpy.matrixToRpy(ref_rot))
                trajs = _build_axis_trajectories(
                    policy._policy, policy._geometry, q_center, tuple(float(v) for v in ref_xyz), ref_rpy,
                    args.pos_amp, rot_amps, args.axes, repeats=args.repeats_per_axis,
                )

                cycle = 0
                while args.cycles == 0 or cycle < args.cycles:
                    cycle += 1
                    tag = f"{cycle}/{args.cycles}" if args.cycles else f"{cycle}/∞"
                    print(f"\n--- 第 {tag} 轮 / Cycle {tag} (Ctrl+C 回零退出 / Ctrl+C to home and exit) ---", flush=True)
                    for label, knots in trajs:
                        active_step[0] = label
                        rep = {}
                        err = None
                        try:
                            ok = policy.follow_joint_trajectory(knots, speed=speed_rad, diagnostics=rep)
                        except MotionRejected as exc:
                            ok, err = False, str(exc)
                        else:
                            if not ok:
                                err = "目标超时"
                        _print_result(policy, label, ok, err, rep, details=args.details, stats=stats)
                        if not ok:
                            # Let the SDK hold for operator recovery; never try the next axis.
                            raise MotionRejected(f"{label} · {err}")
                        if args.hold_s > 0:
                            sleep(args.hold_s)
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
                  f"各成功段末最大跟踪误差 {stats['max_track_deg']:.2f}°", flush=True)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
