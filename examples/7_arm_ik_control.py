"""Interactive B601-RS gripper_end pose control. XYZ in metres, RPY in radians."""

import argparse
from math import isfinite, radians
import select
import sys

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.console import print_motion_report, run_console_session
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 20.
FINE_AND_HOME_SPEED_DEG_S = 15.


def show_pose(arm):
    print("gripper_end 的 x y z（米）和 roll pitch yaw（弧度）")
    print(" ".join(f"{v:.6f}" for v in arm.get_pose()), flush=True)


def interact(ctrl, rebotarm):
    arm = rebotarm.policy
    show_pose(arm)
    print("输入 x y z [roll pitch yaw]。只输入 XYZ 时，保持当前末端姿态。")
    print("state 查看关节角，end_state 查看末端位姿，q 回零退出。")
    while True:
        print("> ", end="", flush=True)
        if sys.stdin.isatty():
            while not select.select([sys.stdin], [], [], .25)[0]:
                arm.get_position()
        line = sys.stdin.readline()
        cmd = line.split("#", 1)[0].strip().lower()
        if not line or cmd in {"q", "quit", "exit"}:
            print("正在规划回零，六轴稳定到位后失能。", flush=True)
            return
        if not cmd:
            continue
        if cmd == "state":
            print("J1–J6（弧度）", tuple(round(v, 5) for v in rebotarm.get_state()[0]))
            continue
        if cmd == "end_state":
            show_pose(arm)
            continue
        try:
            parts = cmd.split()
            if parts[0] == "g" and len(parts) == 2:
                if not rebotarm.has_gripper:
                    print("当前六轴配置未启用夹爪电机。")
                    continue
                ctrl.set_gripper_target(float(parts[1]))
                continue
            values = tuple(map(float, parts))
            if len(values) not in (3, 6) or not all(map(isfinite, values)):
                raise ValueError
        except ValueError:
            print("请输入三个或六个有限数值。")
            continue
        report = {}
        if len(values) == 3:
            values += tuple(arm.get_pose()[3:])
        if not ctrl.move_to_ik(*values, diagnostics=report):
            if report:
                print("本次位姿指令结束时的反馈", flush=True)
                print_motion_report(report)
            print(f"{ctrl.last_error}，保持位置，请输入下一目标。", flush=True)
            continue
        print("已到位，保持位置。", flush=True)
        show_pose(arm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--timeout", type=float, default=60., help="每个位姿目标的最长等待时间（秒）")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=MAX_JOINT_SPEED_DEG_S,
                        metavar="DEG/S", help="位姿移动时每轴参考速度上限（度/秒，默认 %(default)g）")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="真机 YAML 配置文件")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    if not isfinite(args.timeout) or args.timeout <= 0.:
        parser.error("--timeout 必须是正的有限秒数")
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 必须大于 0 且不超过 {MAX_JOINT_SPEED_DEG_S:g}°/s")
    fine_home_deg_s = min(args.max_joint_speed_deg_s, FINE_AND_HOME_SPEED_DEG_S)
    print(f"每轴参考速度上限：沿规划路径移动 {args.max_joint_speed_deg_s:g}°/s，"
          f"末端精调和回零 {fine_home_deg_s:g}°/s。", flush=True)
    arm = RebotArm(args.config, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_home_deg_s), max_home_speed=radians(fine_home_deg_s),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    ctrl = RebotArmEndPose(arm, timeout=args.timeout)

    def session():
        try:
            ctrl.start()
            interact(ctrl, arm)
        finally:
            ctrl.end()

    return run_console_session(arm.policy, session)


if __name__ == "__main__":
    raise SystemExit(main())
