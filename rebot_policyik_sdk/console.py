"""Operator recovery for the two interactive RS examples."""

from contextlib import ExitStack
import select
import sys
from time import sleep

from .controller import ControlFault, HomeHoldingError


def print_motion_report(report):
    if not report:
        return
    stage = {"planning": "规划", "start_bridge": "对齐规划起点", "path": "沿路径运动",
             "refinement": "PolicyIK 末端精调"}[report["stage"]]
    if "waypoint" in report:
        stage += f"（路点 {report['waypoint']}/{report['waypoints']}）"
        stage += f" 参考轨迹进度 {report['segment_fraction']:.0%}"
        if report["waiting_for_settle"]:
            errors = report["waypoint_error_deg"]
            axis = max(range(len(errors)), key=lambda i: abs(errors[i]))
            stage += (f" 等待稳定，最大关节位置误差 J{axis+1} {abs(errors[axis]):.3f}°，"
                      f"位置差分最大速度 {report['max_axis_speed_deg_s']:.2f}°/s")
    print(f"结束阶段：{stage}，本次目标耗时 {report['elapsed_s']:.2f} s，编码器估算 TCP 最大位移 {report['tcp_peak_mm']:.2f} mm。", flush=True)
    print(f"本次目标的 PPO 精调推理次数 {report['policy_evaluations']}", flush=True)
    if report.get("path_feedback_frames"):
        print(f"路径跟踪降速 {report['tracking_limited_frames']}/{report['path_feedback_frames']} 个反馈周期，"
              f"路径发送最大间隔 {report['max_path_send_gap_ms']:.2f} ms。", flush=True)
        counts = report.get("tracking_limited_frames_by_joint")
        if counts and any(counts):
            print("各轴主导路径降速的帧数：" + "，".join(
                f"J{i} {n}" for i, n in enumerate(counts, 1) if n), flush=True)
    if report.get("goal_hold_interruptions"):
        counts = "，".join(f"{reason} {count} 帧" for reason, count in report["goal_hold_interruptions"].items())
        print(f"末端到位判定未通过的反馈：{counts}", flush=True)
    measured = " ".join(f"{v:.5f}" for v in report["measured_xyz_m"])
    pose_error = f"位置误差 {report['position_error_mm']:.2f} mm"
    if "rotation_error_deg" in report:
        pose_error += f"，姿态误差 {report['rotation_error_deg']:.2f}°"
    print(f"动作结束时实测 XYZ（米） {measured}，{pose_error}。", flush=True)
    for key, label, unit in (("tracking_error_deg", "参考与反馈角差", "°"),
                             ("encoder_speed_deg_s", "编码器差分速度", "°/s"),
                             ("motor_speed_deg_s", "驱动帧速度", "°/s")):
        values = report[key]
        if values is not None:
            axis = max(range(len(values)), key=lambda i: abs(values[i]))
            print(f"最大{label} J{axis+1} {values[axis]:+.3f}{unit}", flush=True)
    for label, key in (("已发送位置参考", "reference_peak_deg"), ("编码器反馈", "encoder_peak_deg")):
        values = " ".join(f"{v:.3f}" for v in report[key])
        print(f"{label}相对本次起点的最大变化（J1–J6，度）：{values}", flush=True)


def _resolve_hold(arm, error):
    print(error, flush=True)
    print("回零暂停，六轴保持有力。排除障碍后输入 q 重试；已支撑好机械臂后输入 disable 手动失能。", flush=True)
    with ExitStack() as files:
        stream = sys.stdin
        while True:
            try:
                with arm._changed:
                    arm._check_running()
                if stream is None:
                    sleep(.25)
                    continue
                if not select.select([stream], [], [], .25)[0]:
                    continue
                line = stream.readline()
                if not line:
                    if not stream.isatty():
                        try:
                            stream = files.enter_context(open("/dev/tty", encoding="utf-8"))
                        except OSError:
                            stream = None
                            print("无控制终端，继续有力保持，请现场接管。", flush=True)
                    continue
                cmd = line.strip().lower()
                if cmd == "disable":
                    arm.end(home=False)
                    print("已按手动指令失能，回零未确认。", flush=True)
                    return
                if cmd in {"q", "retry"}:
                    arm.end()
                    return
                print("请输入 q 重试回零，或在支撑好后输入 disable。", flush=True)
            except HomeHoldingError as exc:
                print(exc, "仍可输入 q 重试或在支撑好后输入 disable。", flush=True)
            except KeyboardInterrupt:
                print("仍在保持，按现场情况选择 q 或 disable。", flush=True)


def run_console(arm, interact):
    def session():
        with arm:
            return interact(arm)
    return run_console_session(arm, session)


def run_console_session(arm, session):
    """Keep the operator recovery prompt available when a session cannot home."""
    status = 0
    try:
        try:
            status = session() or 0
        except HomeHoldingError as exc:
            status = 1
            _resolve_hold(arm, exc)
        except KeyboardInterrupt:
            status = 1
        except ControlFault:
            raise
        except Exception as exc:
            print(f"会话中止。{exc}", flush=True)
            status = 1
    except ControlFault as exc:
        print(f"控制故障，回零未确认。{exc}", file=sys.stderr, flush=True)
        return 1
    if arm.homed_and_disabled:
        print("六轴已回零并失能。", flush=True)
    return status
