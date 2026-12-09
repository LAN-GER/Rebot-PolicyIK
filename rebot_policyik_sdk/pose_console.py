"""Interactive pose commands shared by the B601 hardware examples."""

from math import isfinite
import select
import sys

from .cli import short_reason
from .console import print_hold_notice, print_motion_report, run_console_session
from .controllers import RebotArmEndPose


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
                print("夹爪未配置 / Gripper not configured.")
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


def run_pose_console(arm, *, timeout=60., details=False):
    ctrl = RebotArmEndPose(arm, timeout=timeout)

    def session():
        with ctrl:
            ctrl.start()
            interact(ctrl, arm, details=details)

    return run_console_session(arm.policy, session)
