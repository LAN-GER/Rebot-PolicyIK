"""六轴位置控制 / RRT-Connect + PolicyIK for the B601. Hold between base-frame XYZ targets in metres. Enter q to home and disable."""
from math import dist, isfinite, radians
import select
import sys

from rebot_policyik_sdk import MotionRejected, PolicyIK
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.console import print_device, print_hold_notice, print_motion_report, run_console
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


def read_goal(arm):
    while True:
        print_hold_notice(arm)
        print("绝对坐标/Absolute XYZ (m) · q 回零失能/Home and disable > ", end="", flush=True)
        if sys.stdin.isatty():
            # Surface a drive fault even while the operator is still typing.
            while not select.select([sys.stdin], [], [], .25)[0]:
                print_hold_notice(arm)
        line = sys.stdin.readline()
        if not line or line.strip().lower() in {"q", "quit", "exit"}:
            return None
        if not line.strip():
            continue
        try:
            xyz = tuple(map(float, line.split()))
            if len(xyz) == 3 and all(map(isfinite, xyz)):
                return xyz
        except ValueError:
            pass
        print("请输入三个有限数值 / Enter 3 finite numbers.")


def main(argv=None):
    parser = CommandParser(description=__doc__)
    parser.add_argument("xyz", nargs="*", type=float, metavar="M", help="首个目标 / First absolute XYZ (m)")
    parser.add_argument("--up-5mm", action="store_true", help="首目标沿基座 +Z 上移 5 mm / Lift 5 mm along base +Z first")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="硬件配置 / Hardware YAML")
    parser.add_argument("--details", action="store_true", help="显示运动诊断 / Show motion diagnostics")
    add_zero_tolerance_arguments(parser)
    parser.add_argument("--timeout", type=float, help="目标时限 / Timeout (s, lift 4, other targets 15)")
    args = parser.parse_args(argv)
    quiet_planner()
    if (args.up_5mm and args.xyz) or len(args.xyz) not in (0, 3):
        parser.error("首目标选 XYZ 或 --up-5mm，也可留空 / Supply XYZ, --up-5mm or neither")
    initial_timeout = args.timeout if args.timeout is not None else (4. if args.up_5mm else 15.)
    if not isfinite(initial_timeout) or initial_timeout <= 0 or not all(map(isfinite, args.xyz)):
        parser.error("坐标须有限，时限须为有限正数 / Use finite XYZ and a positive finite timeout")

    def interact(arm):
        timeout = initial_timeout
        start = arm.get_position()
        print(arm.controller_name, "| 起点/Start XYZ (m)", " ".join(f"{v:.6f}" for v in start), flush=True)
        if args.up_5mm:
            goal = (start[0], start[1], start[2] + .005)
        else:
            goal = tuple(args.xyz) if args.xyz else read_goal(arm)
        first_lift = args.up_5mm
        while goal is not None:
            print("目标/Target XYZ (m)", " ".join(f"{v:.6f}" for v in goal), flush=True)
            report = {}
            reached = False
            try:
                reached = arm.move_to_ik(*goal, timeout=timeout, diagnostics=report)
            except MotionRejected as exc:
                print(f"目标未完成，保持位置 / Holding · {short_reason(exc)}", flush=True)
            else:
                if not reached:
                    print("目标超时，保持位置 / Timed out, holding.", flush=True)
                else:
                    end = arm.get_position()
                    print("已到位，保持位置 / Reached, holding", "XYZ (m)", " ".join(f"{v:.6f}" for v in end), flush=True)
                    if first_lift:
                        print(f"编码器估算/Encoder ΔZ = {(end[2] - start[2]) * 1000:+.2f} mm，"
                              f"目标误差/Error = {dist(end, goal) * 1000:.2f} mm", flush=True)
            finally:
                if args.details or not reached:
                    print_motion_report(report, details=args.details)
            goal = read_goal(arm)
            first_lift = False
            timeout = args.timeout if args.timeout is not None else 15.
        print("正在回零，到位稳定后失能 / Homing, then disabling once settled.", flush=True)
    arm = PolicyIK(config_path=args.config, max_home_speed=radians(45),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    print_device(arm)
    return run_console(arm, interact)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
