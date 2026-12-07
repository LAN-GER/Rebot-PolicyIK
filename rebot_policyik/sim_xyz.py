"""Drive the simulated B601-RS by typing base-frame XYZ targets in metres."""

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

from .env import CONTROL_DT, ReachEnv, require_display
from .training_grid import TrainingGrid
from .hybrid import FAILURE_MESSAGES, MAX_GOAL_STEPS, HybridMotion


ACTOR = Path(__file__).resolve().parents[1] / "rebot_policyik_sdk/b601_rs.pt"
PROMPT = "输入绝对 X Y Z（米），或输入 q 回零退出 > "


def read_commands(stream, commands):
    with stream:
        for line in stream:
            commands.put(line.strip())
    commands.put("q")


def run(env, actor, commands, frame):
    env.reset(options={"goal_xyz": (0., 0., 0.)})
    env.set_goal(env.tcp.xpos)
    motion = HybridMotion(env, lambda obs: actor(torch.from_numpy(obs[None])).numpy()[0], seed=91000)
    # Sum rigid link lengths for an upper bound on the TCP's radius from the base.
    body = env.model.site("tcp").bodyid[0]
    radius = np.linalg.norm(env.model.site("tcp").pos)
    while body:
        radius += np.linalg.norm(env.model.body_pos[body])
        body = env.model.body_parentid[body]
    print("MuJoCo 仿真已就绪。当前 TCP XYZ（米）", env.tcp.xpos.round(5).tolist(), flush=True)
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
                        goal = motion.planner.tcp_at(np.zeros(6))
                        if not motion.begin(goal, home=True):
                            print(f"回零规划失败：{FAILURE_MESSAGES[motion.failure]}，结束仿真。", flush=True)
                            return
                        print("仿真六轴沿检查过的路径回零。", flush=True)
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
                            print("请输入地面以上、臂长范围内的三个有限坐标。", flush=True)
                        print(PROMPT, end="", flush=True)
                    else:
                        if not motion.begin(xyz):
                            print(f"{FAILURE_MESSAGES[motion.failure]}，保持原位。", flush=True)
                            print(PROMPT, end="", flush=True)
                            continue
                        moving = True
                        print(f"RRT-Connect 已规划 {len(motion.path) - 1} 段，目标 XYZ（米） {xyz}", flush=True)
            phase = motion.phase
            result = motion.step()
            if result is not None and result[2]:
                raise RuntimeError("仿真执行与预演发生偏差，检测到接触。")
            if moving:
                if phase == "fine" and motion.phase == "path":
                    print("精调进展不足，RRT-Connect 重新规划至更近的交接位置。", flush=True)
                if phase == "path" and motion.phase == "fine":
                    print(f"PolicyIK 接手精调，当前误差 {env.error * 1000:.2f} mm。", flush=True)
                if env.steps >= MAX_GOAL_STEPS and motion.phase != "hold":
                    motion.reject("timeout")
                if motion.phase == "hold":
                    if motion.failure:
                        status = FAILURE_MESSAGES[motion.failure]
                    else:
                        status = "仿真六轴已回零" if parking else "已到位，保持位置"
                    print(f"{status}。TCP XYZ（米） {env.tcp.xpos.round(5).tolist()}，"
                          f"误差 {env.error * 1000:.2f} mm", flush=True)
                    if parking:
                        return
                    moving = False
                    print(PROMPT, end="", flush=True)


def main():
    require_display()
    ou.RNG.setSeed(91000)
    torch.set_num_threads(1)
    actor = torch.jit.load(str(ACTOR), map_location="cpu").eval()
    env = ReachEnv(precision=True, servo_feedback=True, comparison_servo=True, tolerance=.001)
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

        run(env, actor, commands, frame)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
