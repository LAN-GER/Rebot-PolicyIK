"""交互式 XYZ 仿真 / Drive the simulated B601 by typing base-frame XYZ targets in metres."""

from math import hypot
import os
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread
import time

import numpy as np
import torch
from ompl import util as ou

from rebot_policyik_sdk.cli import CommandParser, quiet_planner, run_cli
from rebot_policyik_sdk.weights import load_actor
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from . import __version__
from .env import CONTROL_DT, ReachEnv, require_display
from .training_grid import TrainingGrid
from .hybrid import FAILURE_MESSAGES, MAX_GOAL_STEPS, HybridMotion


ACTOR = Path(__file__).resolve().parents[1] / "models/rs/b601_rs.pt"
PROMPT = "绝对坐标/Absolute XYZ (m) · q 回零退出/Home and exit > "


def read_commands(stream, commands):
    with stream:
        for line in stream:
            commands.put(line.strip())
    commands.put("q")


def run(env, actor, commands, frame, home_reference=None):
    if home_reference is None:
        home_reference = np.zeros(6)
    env.reset(options={"goal_xyz": (0., 0., 0.)})
    env.set_goal(env.tcp.xpos)
    motion = HybridMotion(env, lambda obs: actor(torch.from_numpy(obs[None])).numpy()[0], seed=91000)
    # Sum rigid link lengths for an upper bound on the TCP's radius from the base.
    body = env.model.site("tcp").bodyid[0]
    radius = np.linalg.norm(env.model.site("tcp").pos)
    while body:
        radius += np.linalg.norm(env.model.body_pos[body])
        body = env.model.body_parentid[body]
    print("仿真就绪 / Simulation ready · TCP XYZ (m)", env.tcp.xpos.round(5).tolist(), flush=True)
    print(PROMPT, end="", flush=True)
    moving = False
    parking = False
    with torch.inference_mode():
        while frame():
            if not moving:
                try:
                    line = commands.get_nowait()
                except Empty:
                    line = None
                if line is not None:
                    if line.lower() in {"q", "quit", "exit"}:
                        goal = motion.planner.tcp_at(home_reference)
                        if not motion.begin(goal, home=True, home_reference=home_reference):
                            print(f"回零失败 / Homing failed · {FAILURE_MESSAGES[motion.failure]} · 仿真结束 / Simulation ended", flush=True)
                            return
                        print("仿真回零中 / Homing in simulation.", flush=True)
                        moving = parking = True
                        continue
                    try:
                        xyz = [float(v) for v in line.split()]
                        if len(xyz) != 3 or not np.isfinite(xyz).all():
                            raise ValueError
                        if xyz[2] < 0 or hypot(*xyz) > radius:
                            raise ValueError
                    except ValueError:
                        if line:
                            print("请输入地面以上且在臂展内的坐标 / Enter finite XYZ above ground within reach.", flush=True)
                        print(PROMPT, end="", flush=True)
                    else:
                        if not motion.begin(xyz):
                            print(f"{FAILURE_MESSAGES[motion.failure]} · 保持原位 / Holding", flush=True)
                            print(PROMPT, end="", flush=True)
                            continue
                        moving = True
                        print(f"RRT-Connect 路段/Segments {len(motion.path) - 1} · 目标/Target XYZ (m) {xyz}", flush=True)
            phase = motion.phase
            result = motion.step()
            if result is not None and result[2]:
                raise RuntimeError("仿真检测到意外接触 / Unexpected contact in simulation")
            if moving:
                if phase == "fine" and motion.phase == "path":
                    print("精调进展不足，重新规划 / Refinement stalled, replanning.", flush=True)
                if phase == "path" and motion.phase == "fine":
                    print(f"PolicyIK 精调/Refinement · 误差/Error {env.error * 1000:.2f} mm。", flush=True)
                if env.steps >= MAX_GOAL_STEPS and motion.phase != "hold":
                    motion.reject("timeout")
                if motion.phase == "hold":
                    if motion.failure:
                        status = FAILURE_MESSAGES[motion.failure]
                    else:
                        status = "仿真已回零 / Homed" if parking else "已到位，保持位置 / Reached, holding"
                    print(f"{status}。TCP XYZ（米） {env.tcp.xpos.round(5).tolist()}，"
                          f"误差/Error {env.error * 1000:.2f} mm", flush=True)
                    if parking:
                        return
                    moving = False
                    print(PROMPT, end="", flush=True)


def main():
    parser = CommandParser(training_version=__version__, description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="机械臂配置 / Arm profile YAML")
    config = load_config(parser.parse_args().config)
    quiet_planner()
    require_display()
    ou.RNG.setSeed(91000)
    torch.set_num_threads(1)
    actor, _ = load_actor(config.actor, config.arm)
    env = ReachEnv(arm=config.arm, precision=True, servo_feedback=True, comparison_servo=True, tolerance=.001)
    commands = Queue()
    stream = os.fdopen(os.dup(sys.stdin.fileno()), encoding=sys.stdin.encoding or "utf-8")
    Thread(target=read_commands, args=(stream, commands), daemon=True).start()
    viewer = TrainingGrid(env.model, 1)
    try:
        deadline = time.monotonic()

        def frame():
            nonlocal deadline
            state = {"render_qpos": env.data.qpos, "goal_xyz": env.goal,
                     "distance_m": np.linalg.norm(env.goal - env.tcp.xpos)}
            if not viewer.draw([state]):
                return False
            deadline = max(deadline + CONTROL_DT, time.monotonic())
            time.sleep(max(0., deadline - time.monotonic()))
            return True

        run(env, actor, commands, frame, np.deg2rad(config.home_deg))
    finally:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
