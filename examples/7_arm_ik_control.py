"""B601 六轴位姿控制 / Interactive B601 end-effector pose control. XYZ in metres, RPY in radians."""

from math import isfinite, radians

from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.pose_console import run_pose_console
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.console import print_device
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 20.
FINE_SPEED_DEG_S = 15.
HOME_SPEED_DEG_S = 45.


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
    fine_deg_s = min(args.max_joint_speed_deg_s, FINE_SPEED_DEG_S)
    print(f"速度上限 / Speed limits · 路径/Path {args.max_joint_speed_deg_s:g}°/s，"
          f"精调/Fine {fine_deg_s:g}°/s，回零/Home {HOME_SPEED_DEG_S:g}°/s", flush=True)
    arm = RebotArm(args.config, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_deg_s), max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    print_device(arm.policy)
    config = arm.policy.hardware_config
    if config.arm_control_mode == "posvel":
        print("DM · POS_VEL 位速控制 / Position–velocity control", flush=True)
    if config.rs_tracking:
        print(f"RS · {config.rs_tracking} · MIT 速度前馈 + 外环积分 · {config.rate} Hz", flush=True)
    return run_pose_console(arm, timeout=args.timeout, details=args.details)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
