"""RRT-Connect + PolicyIK for the B601-RS. Hold between base-frame XYZ targets in metres. Enter q to home and disable."""
import argparse
from math import dist, isfinite
import select
import sys

from rebot_policyik_sdk import MotionRejected, PolicyIK
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.console import print_motion_report, run_console
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


def read_goal(arm):
    while True:
        print("输入绝对 X Y Z（米），或输入 q 回零并失能 > ", end="", flush=True)
        if sys.stdin.isatty():
            # Surface a drive fault even while the operator is still typing.
            while not select.select([sys.stdin], [], [], .25)[0]:
                arm.get_position()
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
        print("请输入三个有限数值，用空格分隔。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", nargs="*", type=float, metavar="M", help="optional first absolute X Y Z (m)")
    parser.add_argument("--up-5mm", action="store_true", help="use measured XYZ plus 5 mm along base +Z as the first target")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="真机 YAML 配置文件")
    add_zero_tolerance_arguments(parser)
    parser.add_argument("--timeout", type=float, help="seconds per target (default: 4 for the initial 5 mm lift, otherwise 15)")
    args = parser.parse_args(argv)
    if (args.up_5mm and args.xyz) or len(args.xyz) not in (0, 3):
        parser.error("Start without a target, with three absolute coordinates, or with --up-5mm")
    initial_timeout = args.timeout if args.timeout is not None else (4. if args.up_5mm else 15.)
    if not isfinite(initial_timeout) or initial_timeout <= 0 or not all(map(isfinite, args.xyz)):
        parser.error("Coordinates must be finite and timeout must be finite and positive")
    def interact(arm):
        timeout = initial_timeout
        start = arm.get_position()
        print(arm.controller_name, "| Start XYZ (m)", start, flush=True)
        if args.up_5mm:
            goal = (start[0], start[1], start[2] + .005)
        else:
            goal = tuple(args.xyz) if args.xyz else read_goal(arm)
        first_lift = args.up_5mm
        while goal is not None:
            print("Target XYZ (m)", goal, flush=True)
            report = {}
            try:
                reached = arm.move_to_ik(*goal, timeout=timeout, diagnostics=report)
            except MotionRejected as exc:
                print(f"目标未执行完成，保持位置。{exc}", flush=True)
            else:
                if not reached:
                    print("Timed out 目标超时，保持位置。", flush=True)
                else:
                    end = arm.get_position()
                    print("Reached 已到位", "XYZ (m)", end, flush=True)
                    if first_lift:
                        print(f"编码器估算 ΔZ = {(end[2] - start[2]) * 1000:+.2f} mm，"
                              f"三维目标误差 = {dist(end, goal) * 1000:.2f} mm", flush=True)
                    print("正在保持位置。", flush=True)
            finally:
                print_motion_report(report)
            goal = read_goal(arm)
            first_lift = False
            timeout = args.timeout if args.timeout is not None else 15.
        print("正在将 J1–J6 回到 0°，到位后自动失能。", flush=True)
    arm = PolicyIK(config_path=args.config, j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    return run_console(arm, interact)


if __name__ == "__main__":
    raise SystemExit(main())
