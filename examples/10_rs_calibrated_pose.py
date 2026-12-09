"""使用最新辨识结果控制 RS 位姿 / RS pose control with the calibration in config/rs_calibration."""

from pathlib import Path

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device
from rebot_policyik_sdk.pose_console import run_pose_console


def main(argv=None):
    parser = CommandParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="离线检查辨识文件 / Load the calibration offline")
    args = parser.parse_args(argv)
    quiet_planner()
    profile = Path(__file__).resolve().parents[1] / "config/rebotarm_rs_dynamics.yaml"
    arm = RebotArm(profile)
    config = arm.policy.hardware_config
    print(f"辨识模型 / URDF  {config.gravity_urdf}")
    print(f"辨识参数 / YAML  {config.dynamics_yaml}")
    print(f"RS · {config.rs_tracking} · {config.rate:g} Hz", flush=True)
    if args.check_only:
        return 0
    print_device(arm.policy)
    return run_pose_console(arm)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
