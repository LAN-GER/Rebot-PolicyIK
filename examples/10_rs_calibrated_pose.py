"""使用辨识动力学配置控制 B601 六轴位姿 / Six-axis pose control with calibrated dynamics (RS default, or --config for DM)."""

from math import isfinite, radians

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.pose_console import run_pose_console
from rebot_policyik_sdk.servo_io import add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 40.
FINE_SPEED_DEG_S = 15.
HOME_SPEED_DEG_S = 45.


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="机械臂配置 / Arm profile YAML (default: config/rebotarm.yaml -> rebotarm_rs.yaml)")
    parser.add_argument("--timeout", type=float, default=60., help="目标时限 / Target timeout (s)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=DEFAULT_SPEED_DEG_S, metavar="DEG/S",
                        help="每轴路径速度上限 / Joint speed limit (°/s, default: %(default)g)")
    parser.add_argument("--details", action="store_true", help="显示运动诊断 / Show motion diagnostics")
    parser.add_argument("--check-only", action="store_true", help="离线检查辨识文件 / Load the calibration offline")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()
    if not isfinite(args.timeout) or args.timeout <= 0.:
        parser.error("--timeout 需要正的有限秒数 / Must be finite and positive (s)")
    if not isfinite(args.max_joint_speed_deg_s) or not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")
    fine_deg_s = min(args.max_joint_speed_deg_s, FINE_SPEED_DEG_S)
    arm = RebotArm(args.config, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_deg_s), max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    config = arm.policy.hardware_config
    print(f"速度上限 / Speed limits · 路径/Path {args.max_joint_speed_deg_s:g}°/s，"
          f"精调/Fine {fine_deg_s:g}°/s，回零/Home {HOME_SPEED_DEG_S:g}°/s")
    print(f"辨识模型 / URDF  {config.gravity_urdf}")
    if config.dynamics_yaml is not None:
        print(f"辨识参数 / YAML  {config.dynamics_yaml}")
    if config.rs_tracking:
        print(f"RS · {config.rs_tracking} · {config.rate} Hz", flush=True)
    elif arm.policy._policy.urdf_ripple is not None:
        print(f"{config.arm.upper()} · MIT (calibrated gravity + ripple) · {config.rate} Hz", flush=True)
    else:
        print(f"{config.arm.upper()} · MIT (calibrated gravity) · {config.rate} Hz", flush=True)
    if args.check_only:
        return 0
    print_device(arm.policy)
    return run_pose_console(arm, timeout=args.timeout, details=args.details)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
