"""B601 六轴位姿控制 / Interactive B601 end-effector pose control. XYZ in metres, RPY in radians."""

from math import isfinite, radians
import select
import sys

from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.console import print_device, print_hold_notice, print_motion_report, run_console_session
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 20.
FINE_AND_HOME_SPEED_DEG_S = 15.


def show_pose(arm):
    print(f"{arm.frame} · 末端位姿/End pose · XYZ (m), RPY (rad)")
    print(" ".join(f"{v:.6f}" for v in arm.get_pose()), flush=True)


def interact(ctrl, rebotarm, *, details=False):
    arm = rebotarm.policy
    show_pose(arm)
    print("输入/Enter x y z [roll pitch yaw] · 仅 XYZ 保持当前姿态 / XYZ alone keeps orientation")
    print("state 关节/Joints · end_state 位姿/Pose · q 回零退出/Home and exit")
    while True:
        print_hold_notice(arm)
        print("> ", end="", flush=True)
        if sys.stdin.isatty():
            while not select.select([sys.stdin], [], [], .25)[0]:
                print_hold_notice(arm)
        line = sys.stdin.readline()
        cmd = line.split("#", 1)[0].strip().lower()
        if not line or cmd in {"q", "quit", "exit"}:
            print("正在回零，到位稳定后失能 / Homing, then disabling once settled.", flush=True)
            return
        if not cmd:
            continue
        if cmd == "state":
            print("J1–J6（弧度）/ Joint angles (rad)", tuple(round(v, 5) for v in rebotarm.get_state()[0]))
            continue
        if cmd == "end_state":
            show_pose(arm)
            continue
        try:
            parts = cmd.split()
            if parts[0] == "g" and len(parts) == 2:
                if not rebotarm.has_gripper:
                    print("夹爪未配置 / Gripper not configured.")
                    continue
                ctrl.set_gripper_target(float(parts[1]))
                continue
            values = tuple(map(float, parts))
            if len(values) not in (3, 6) or not all(map(isfinite, values)):
                raise ValueError
        except ValueError:
            print("请输入三个或六个有限数值 / Enter 3 or 6 finite numbers.")
            continue
        report = {}
        if len(values) == 3:
            values += tuple(arm.get_pose()[3:])
        if not ctrl.move_to_ik(*values, diagnostics=report):
            if ctrl.last_error == "目标超时":
                print("目标超时，保持位置 / Timed out, holding. 请输入下一目标 / Enter next target.", flush=True)
            else:
                print(f"保持位置 / Holding · {short_reason(ctrl.last_error)}", flush=True)
            print_motion_report(report, details=details)
            continue
        print("已到位，保持位置 / Reached, holding.", flush=True)
        show_pose(arm)


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--timeout", type=float, default=60., help="目标时限 / Target timeout (s)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=MAX_JOINT_SPEED_DEG_S,
                        metavar="DEG/S", help="每轴速度上限 / Joint speed limit (°/s, %(default)g)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="硬件配置 / Hardware YAML")
    parser.add_argument("--details", action="store_true", help="显示运动诊断 / Show motion diagnostics")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()
    if not isfinite(args.timeout) or args.timeout <= 0.:
        parser.error("--timeout 需要正的有限秒数 / Must be finite and positive (s)")
    if not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")
    fine_home_deg_s = min(args.max_joint_speed_deg_s, FINE_AND_HOME_SPEED_DEG_S)
    print(f"速度上限 / Speed limits · 路径/Path {args.max_joint_speed_deg_s:g}°/s，"
          f"精调和回零/Fine and home {fine_home_deg_s:g}°/s", flush=True)
    arm = RebotArm(args.config, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_home_deg_s), max_home_speed=radians(fine_home_deg_s),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    print_device(arm.policy)
    ctrl = RebotArmEndPose(arm, timeout=args.timeout)

    def session():
        with ctrl:
            ctrl.start()
            interact(ctrl, arm, details=args.details)

    return run_console_session(arm.policy, session)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
