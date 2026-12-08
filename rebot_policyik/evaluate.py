"""评估 PPO 策略 / Evaluate a B601 PPO policy with deterministic closed-loop actions."""

from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from rebot_policyik_sdk.cli import CommandParser, run_cli
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from . import __version__
from .env import APPROACH_TOLERANCE, CONTROL_SUBSTEPS, ReachEnv, bundled_checkpoint


def main():
    parser = CommandParser(training_version=__version__, description=__doc__)
    parser.add_argument("policy", type=Path, nargs="?", help="指定 PPO 权重 / PPO checkpoint (defaults to the selected arm)")
    parser.add_argument("--config", type=Path, help="选择或核对机械臂型号 / select or check the checkpoint arm")
    parser.add_argument("--episodes", type=int, default=20, help="评估回合数 / Episode count")
    parser.add_argument("--seed", type=int, default=10000, help="随机种子 / Random seed")
    parser.add_argument("--start-deg", type=float, nargs=6, help="起点 J1–J6 / Start joints (°)")
    goals = parser.add_mutually_exclusive_group()
    goals.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"), help="基座系目标 / Base-frame XYZ (m)")
    goals.add_argument("--random-goals", action="store_true", help="在训练范围内采样 / sample the training workspace")
    parser.add_argument("--tolerance", type=float, help="评估容差（米） / scoring tolerance in meters")
    parser.add_argument("--render", action="store_true", help="开启仿真窗口 / open the MuJoCo viewer")
    parser.add_argument("--details", action="store_true", help="显示逐回合指标 / Show per-episode metrics")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("回合数须为正 / --episodes must be positive")

    torch.set_num_threads(1)
    config = load_config(args.config or DEFAULT_CONFIG) if args.config or args.policy is None else None
    if args.policy is None:
        args.policy = bundled_checkpoint(config.arm)
    model = PPO.load(args.policy, device="cpu")
    if config is not None and model.reach_task.get("arm", "rs") != config.arm:
        parser.error("权重与配置的型号不符 / Checkpoint arm does not match the selected config")
    task = dict(model.reach_task)
    if args.start_deg is not None:
        task["start_deg"] = args.start_deg
    if args.goal is not None or args.random_goals:
        task["goal_xyz"] = args.goal
    tolerance = task["tolerance"] if args.tolerance is None else args.tolerance
    if not np.isfinite(tolerance) or tolerance <= 0:
        parser.error("容差须为正（米） / --tolerance must be a positive distance in meters")
    env = ReachEnv(**task, render_mode="human" if args.render else None)
    successes = 0
    holds = 0
    reached = 0
    reexits = 0
    collisions = 0
    settling_times = []
    final_errors = []
    dt = env.model.opt.timestep * CONTROL_SUBSTEPS
    try:
        for episode in range(args.episodes):
            obs, initial = env.reset(seed=args.seed + episode)
            distances = [initial["distance_m"]]
            while True:
                start_time = time.monotonic()
                action, _ = model.predict(obs, deterministic=True)
                obs, _, collision, timeout, info = env.step(action)
                distances.append(info["distance_m"])
                if args.render:
                    env.render()
                    time.sleep(max(0, 1 / env.metadata["render_fps"] - (time.monotonic() - start_time)))
                if collision or timeout:
                    break
            held = timeout and info["final_max_m"] <= tolerance
            success = held if env.precision else timeout and info["final_mean_m"] <= tolerance
            inside = np.asarray(distances) <= APPROACH_TOLERANCE
            reexited = bool(np.any(inside[:-1] & ~inside[1:]))
            reached += int(inside.any())
            reexits += int(reexited)
            if timeout and inside[-1]:
                outside = np.flatnonzero(~inside)
                settling_times.append((outside[-1] + 1) * dt if outside.size else 0.0)
            successes += int(success)
            holds += int(held)
            collisions += int(collision)
            final_errors.append(info["final_mean_m"])
            if args.details:
                print(f"回合/episode={episode + 1} 种子/seed={args.seed + episode} 目标/goal_m={initial['goal_xyz'].round(4).tolist()} "
                      f"初始误差/start_error_mm={initial['distance_m'] * 1000:.1f} "
                      f"末帧误差/end_error_mm={info['distance_m'] * 1000:.4g} "
                      f"末段均值/tail_mean_mm={info['final_mean_m'] * 1000:.4g} "
                      f"末段最大值/tail_max_mm={info['final_max_m'] * 1000:.4g} 退出10mm/left_10mm={reexited} "
                      f"碰撞/collision={collision} 成功/success={success}")
        median_settle = f"{np.median(settling_times):.3f}" if settling_times else "n/a"
        print(f"成功/Success {successes}/{args.episodes} · 碰撞/Collisions {collisions} · "
              f"末段平均误差/Mean tail error {np.mean(final_errors)*1000:.4g} mm")
        if args.details:
            print(f"成功/success={successes}/{args.episodes} ({successes / args.episodes:.1%}) "
                  f"末段判据/tail_criterion={'max' if env.precision else 'mean'} 容差/tolerance_mm={tolerance * 1000:g} "
                  f"稳定保持/held_all_tail_steps={holds}/{args.episodes} "
                  f"平均末段误差/mean_tail_error_mm={np.mean(final_errors) * 1000:.4g} "
                  f"末段均值95分位/p95_tail_mean_mm={np.quantile(final_errors, .95) * 1000:.4g} "
                  f"进入10mm/reached_10mm={reached}/{args.episodes} 再次退出10mm/reexited_10mm={reexits}/{reached} "
                  f"稳定在10mm内/settled_10mm={len(settling_times)}/{args.episodes} 稳定时间中位数/median_settle_s={median_settle} "
                  f"碰撞次数/collisions={collisions}")
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
