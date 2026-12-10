"""B601 六轴柔顺重力补偿 / Six-axis B601 hand guiding with gravity compensation."""

from math import radians
import select
import sys

from rebot_policyik_sdk import MotionRejected, PolicyIK
from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli, short_reason
from rebot_policyik_sdk.console import print_device, print_hold_notice, run_console
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG


def interact(arm):
    arm.set_hand_guiding(True)
    print("手动拖动 / Hand guiding · tau 力矩/Torques · hold 保持/Hold · guide 拖动/Guide · q 回零/Home",
          flush=True)
    while True:
        print_hold_notice(arm)
        if not select.select([sys.stdin], [], [], .25)[0]:
            continue
        line = sys.stdin.readline()
        cmd = line.strip().lower()
        if not line or cmd in {"q", "quit", "exit"}:
            print("正在回零 / Homing · ≤ 45°/s", flush=True)
            return
        if cmd == "tau":
            values = " ".join(f"{v:+.3f}" for v in arm.get_gravity_torques())
            print(f"重力前馈/Gravity feedforward J1–J6 (N·m) {values}", flush=True)
        elif cmd in {"guide", "hold"}:
            try:
                arm.set_hand_guiding(cmd == "guide")
            except MotionRejected as exc:
                if cmd == "hold":
                    raise  # The console's recovery path handles an unconfirmed hold.
                print(short_reason(exc), flush=True)
            else:
                print("手动拖动 / Hand guiding" if cmd == "guide" else "保持位置 / Holding", flush=True)
        elif cmd:
            print("请输入/Enter tau, hold, guide, q", flush=True)


def main(argv=None):
    parser = CommandParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="机械臂配置 / Arm profile YAML")
    args = parser.parse_args(argv)
    quiet_planner()
    home_speed = radians(45)
    arm = PolicyIK(config_path=args.config, hand_guiding=True, max_joint_speed=home_speed, max_home_speed=home_speed)
    print_device(arm)
    if arm.hardware_config.gravity_compensation is None:
        parser.error("配置缺少 gravity_compensation / Missing hand-guiding profile")
    print("托住空载机械臂，准备拖动 / Support the unloaded arm for hand guiding.", flush=True)
    return run_console(arm, interact)


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
