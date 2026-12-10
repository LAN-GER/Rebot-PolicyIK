"""使用最新辨识结果控制位姿 / Pose control with a calibrated dynamics profile (RS default, or --config for DM)."""

from pathlib import Path

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.console import print_device
from rebot_policyik_sdk.pose_console import run_pose_console


DEFAULT_DYNAMICS_PROFILE = Path(__file__).resolve().parents[1] / "config/rebotarm_rs_dynamics.yaml"


def main(argv=None):
    parser = CommandParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_DYNAMICS_PROFILE,
                        help="动力学配置 / Dynamics profile YAML (default: rebotarm_rs_dynamics.yaml)")
    parser.add_argument("--check-only", action="store_true", help="离线检查辨识文件 / Load the calibration offline")
    args = parser.parse_args(argv)
    quiet_planner()
    arm = RebotArm(args.config)
    config = arm.policy.hardware_config
    print(f"辨识模型 / URDF  {config.gravity_urdf}")
    print(f"辨识参数 / YAML  {config.dynamics_yaml}")
    if config.arm_control_mode == "posvel":
        print(f"{config.arm.upper()} · POS_VEL 位速控制 / Position–velocity control · {config.rate:g} Hz", flush=True)
    elif config.rs_tracking:
        print(f"RS · {config.rs_tracking} · {config.rate:g} Hz", flush=True)
    else:
        print(f"{config.arm.upper()} · {config.arm_control_mode} · {config.rate:g} Hz", flush=True)
    if args.check_only:
        if config.arm_control_mode != "mit" and config.gravity_urdf is not None and config.dynamics_yaml is not None:
            try:
                from rebot_dynamics_id import FeedforwardCompensator
            except ModuleNotFoundError as exc:
                if exc.name != "rebot_dynamics_id":
                    raise
                raise ImportError("The selected dynamics profile requires rebot-policyik-sdk[dynamics]") from exc
            FeedforwardCompensator(mode="full_dynamic", urdf_path=config.gravity_urdf,
                                   dyn_config_path=config.dynamics_yaml, friction_scale=1.)
        return 0
    print_device(arm.policy)
    return run_pose_console(arm)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
