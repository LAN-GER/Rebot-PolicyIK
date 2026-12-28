"""使用辨识动力学配置控制 B601 六轴位姿 / Six-axis pose control with calibrated dynamics (RS default, or --config for DM)."""

import gc
from math import isfinite, radians

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from rebot_policyik_sdk.pose_console import run_pose_console
from rebot_policyik_sdk.servo_io import FINE_SPEED_DEG_S, add_zero_tolerance_arguments


MAX_JOINT_SPEED_DEG_S = 90.
DEFAULT_SPEED_DEG_S = 40.
HOME_SPEED_DEG_S = 45.


def main(argv=None):
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help="机械臂配置 / Arm profile YAML (default: config/rebotarm.yaml -> rebotarm_rs.yaml)")
    parser.add_argument("--timeout", type=float, default=60., help="目标时限 / Target timeout (s)")
    parser.add_argument("--max-joint-speed-deg-s", type=float, default=None, metavar="DEG/S",
                        help=f"每轴路径速度上限 / Joint speed limit (°/s, default: YAML or {DEFAULT_SPEED_DEG_S:g})")
    parser.add_argument("--no-pose-blend", action="store_true",
                        help="使用分阶段精调 / Disable pose blending during deceleration")
    parser.add_argument("--details", action="store_true", help="显示单行到位摘要 / Show a one-line motion summary")
    parser.add_argument("--verbose", action="store_true", help="显示配置和完整运动诊断 / Show full diagnostics")
    parser.add_argument("--check-only", action="store_true", help="离线检查辨识文件 / Load the calibration offline")
    add_zero_tolerance_arguments(parser)
    args = parser.parse_args(argv)
    quiet_planner()
    if not isfinite(args.timeout) or args.timeout <= 0.:
        parser.error("--timeout 需要正的有限秒数 / Must be finite and positive (s)")
    if args.max_joint_speed_deg_s is None:
        cfg_default = load_config(args.config).default_max_joint_speed_deg_s
        args.max_joint_speed_deg_s = DEFAULT_SPEED_DEG_S if cfg_default is None else cfg_default
    if not isfinite(args.max_joint_speed_deg_s) or not 0. < args.max_joint_speed_deg_s <= MAX_JOINT_SPEED_DEG_S:
        parser.error(f"--max-joint-speed-deg-s 有效范围 / Range: 0 < v ≤ {MAX_JOINT_SPEED_DEG_S:g}°/s")
    fine_deg_s = min(args.max_joint_speed_deg_s, FINE_SPEED_DEG_S)
    arm = RebotArm(args.config, pose_blend=not args.no_pose_blend, max_joint_speed=radians(args.max_joint_speed_deg_s),
                   max_fine_speed=radians(fine_deg_s), max_home_speed=radians(HOME_SPEED_DEG_S),
                   j2_zero_tolerance_deg=args.j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=args.j3_zero_tolerance_deg)
    config = arm.policy.hardware_config
    if args.verbose or args.check_only:
        print(f"位姿策略/Pose policy · 6D PolicyIK PPO · {config.pose_actor.name}")
        print(f"速度上限 / Speed limits · 路径/Path {args.max_joint_speed_deg_s:g}°/s，"
              f"精调/Fine {fine_deg_s:g}°/s，回零/Home {HOME_SPEED_DEG_S:g}°/s")
        print(f"辨识模型 / URDF  {config.gravity_urdf}")
        if config.dynamics_yaml is not None:
            print(f"辨识参数 / YAML  {config.dynamics_yaml}")
        if config.rs_tracking:
            print(f"RS · {config.rs_tracking} · {config.rate} Hz", flush=True)
        elif arm.policy._policy.urdf_ripple is not None:
            print(f"{config.arm.upper()} · MIT (calibrated RNEA + ripple) · {config.rate} Hz", flush=True)
        else:
            print(f"{config.arm.upper()} · MIT (calibrated RNEA) · {config.rate} Hz", flush=True)
        if args.check_only:
            return 0
        print_device(arm.policy)
    else:
        print(f"B601-{config.arm.upper()} · {config.channel} · {config.frame} · {config.rate:g} Hz"
              f" · 路径/Path ≤ {args.max_joint_speed_deg_s:g}°/s", flush=True)
    # Collect model-loading garbage before enabling drives. A first full
    # collection in the Python servo thread can stall multiple MIT sends.
    gc.collect()
    return run_pose_console(arm, timeout=args.timeout, details=args.details, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
