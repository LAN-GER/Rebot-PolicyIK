"""Operator recovery for interactive RS and DM examples."""

from contextlib import ExitStack
import select
import sys
from time import sleep

from .cli import short_reason
from .controller import ControlFault, HomeHoldingError, PositionHoldingError


def print_device(arm):
    config = arm.hardware_config
    print(f"B601-{config.arm.upper()}  通道/Channel {config.channel}  末端/Frame {config.frame}", flush=True)


def print_motion_report(report, *, details=False):
    if not report:
        return
    stage = {"planning": "规划/Planning", "start_bridge": "对齐起点/Aligning",
             "path": "沿路径运动/Path", "refinement": "末端精调/Refinement"}[report["stage"]]
    line = f"结束阶段：{stage} · {report['elapsed_s']:.2f} s"
    if "waypoint" in report:
        line += f" · 参考轨迹进度/Path {report['segment_fraction']:.0%}"
    line += f" · 位置误差 {report['position_error_mm']:.2f} mm (position error)"
    if "rotation_error_deg" in report:
        line += f" · 姿态误差/Rotation {report['rotation_error_deg']:.2f}°"
    print(line, flush=True)
    if not details:
        return
    print(f"实测/Measured XYZ (m) {report['measured_xyz_m']} · PPO 次数/updates {report['policy_evaluations']}"
          f" · 最大位移/Peak travel {report['tcp_peak_mm']:.2f} mm")
    if report.get("path_feedback_frames"):
        print(f"降速周期/Limited cycles {report['tracking_limited_frames']}/{report['path_feedback_frames']}"
              f" · 最大发送间隔/Max send gap {report['max_path_send_gap_ms']:.2f} ms")
    if report.get("waiting_for_settle"):
        print(f"等待稳定/Settling · 最大轴速/Peak speed {report['max_axis_speed_deg_s']:.2f}°/s"
              f" · 路点/Waypoint {report['waypoint']}/{report['waypoints']}")
    counts = report.get("tracking_limited_frames_by_joint")
    if counts and any(counts):
        print("各轴降速帧/Limited frames ·", " ".join(f"J{i}={n}" for i, n in enumerate(counts, 1) if n))
    if report.get("goal_hold_interruptions"):
        labels = {"反馈间断": "feedback gap", "实测位置超差": "position error",
                  "实测姿态超差": "orientation error", "关节参考偏差超过 2°": "tracking error > 2°",
                  "窗口内关节跨度超过 0.10°": "joint spread > 0.10°"}
        for reason, count in report["goal_hold_interruptions"].items():
            print(f"判稳中断/Settle interruptions · {reason}/{labels.get(reason, reason)} × {count}")
    for key, label, unit in (("tracking_error_deg", "跟踪误差/Tracking error", "°"),
                             ("encoder_speed_deg_s", "编码器速度/Encoder speed", "°/s"),
                             ("motor_speed_deg_s", "驱动帧速度/Drive speed", "°/s")):
        values = report[key]
        if values is not None:
            axis = max(range(len(values)), key=lambda i: abs(values[i]))
            print(f"{label} J{axis + 1} {values[axis]:+.3f}{unit}")
    for key, label in (("reference_peak_deg", "已发送位置参考相对本次起点的最大变化/Peak reference travel"),
                       ("encoder_peak_deg", "编码器反馈相对本次起点的最大变化/Peak encoder travel")):
        values = " ".join(f"{v:.3f}" for v in report[key])
        print(f"{label} (°) {values}", flush=True)


def print_hold_notice(arm):
    reason = arm.pop_hold_notice()
    if reason:
        print(f"六轴保持 / Holding · {short_reason(reason)}", flush=True)


def _resolve_hold(arm, error):
    print(short_reason(error), flush=True)
    stage = "回零暂停 / Homing paused" if isinstance(error, HomeHoldingError) else "会话暂停 / Session paused"
    print(f"{stage} · 有力保持 / Holding torque\n路径畅通后 q 重试 / Clear path, then q to home · 支撑好后 disable / Support arm before disable", flush=True)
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
                            print("无终端，保持有力，请现场接管 / No terminal. Holding torque. Take over locally.", flush=True)
                    continue
                cmd = line.strip().lower()
                if cmd == "disable":
                    arm.end(home=False)
                    print("已按手动指令失能，回零未确认 / Manually disabled. Home unconfirmed.", flush=True)
                    return
                if cmd in {"q", "retry"}:
                    arm.end()
                    return
                print("q 重试回零 / Retry home · 支撑好后 disable / Support arm before disable", flush=True)
            except HomeHoldingError as exc:
                print(short_reason(exc), "· q 重试 / Retry · 支撑好后 disable / Support before disable", flush=True)
            except KeyboardInterrupt:
                print("保持中 / Holding · q 重试 / Retry · 支撑好后 disable / Support before disable", flush=True)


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
        except PositionHoldingError as exc:
            status = 1
            _resolve_hold(arm, exc)
        except KeyboardInterrupt:
            status = 1
        except ControlFault:
            raise
        except Exception as exc:
            print(f"会话中止 / Session stopped · {short_reason(exc)}", flush=True)
            status = 1
    except ControlFault as exc:
        print(f"控制故障，回零未确认 / Control fault, home unconfirmed · {short_reason(exc)}", file=sys.stderr, flush=True)
        return 1
    if arm.homed_and_disabled:
        print("六轴已回零并失能 / Homed and disabled.", flush=True)
    return status
