"""Evaluate a B601-RS PPO policy with deterministic closed-loop actions."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from .env import APPROACH_TOLERANCE, CONTROL_SUBSTEPS, ReachEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--start-deg", type=float, nargs=6)
    goals = parser.add_mutually_exclusive_group()
    goals.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"))
    goals.add_argument("--random-goals", action="store_true", help="sample the training workspace")
    parser.add_argument("--tolerance", type=float, help="scoring tolerance in meters")
    parser.add_argument("--render", action="store_true", help="open the MuJoCo viewer")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    torch.set_num_threads(1)
    model = PPO.load(args.policy, device="cpu")
    task = dict(model.reach_task)
    if args.start_deg is not None:
        task["start_deg"] = args.start_deg
    if args.goal is not None or args.random_goals:
        task["goal_xyz"] = args.goal
    tolerance = task["tolerance"] if args.tolerance is None else args.tolerance
    if not np.isfinite(tolerance) or tolerance <= 0:
        parser.error("--tolerance must be a positive distance in meters")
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
            print(f"episode={episode + 1} seed={args.seed + episode} goal_m={initial['goal_xyz'].round(4).tolist()} "
                  f"start_error_mm={initial['distance_m'] * 1000:.1f} "
                  f"end_error_mm={info['distance_m'] * 1000:.4g} "
                  f"tail_mean_mm={info['final_mean_m'] * 1000:.4g} "
                  f"tail_max_mm={info['final_max_m'] * 1000:.4g} left_10mm={reexited} "
                  f"collision={collision} success={success}")
        median_settle = f"{np.median(settling_times):.3f}" if settling_times else "n/a"
        print(f"success={successes}/{args.episodes} ({successes / args.episodes:.1%}) "
              f"tail_criterion={'max' if env.precision else 'mean'} tolerance_mm={tolerance * 1000:g} "
              f"held_all_tail_steps={holds}/{args.episodes} "
              f"mean_tail_error_mm={np.mean(final_errors) * 1000:.4g} "
              f"p95_tail_mean_mm={np.quantile(final_errors, .95) * 1000:.4g} "
              f"reached_10mm={reached}/{args.episodes} reexited_10mm={reexits}/{reached} "
              f"settled_10mm={len(settling_times)}/{args.episodes} median_settle_s={median_settle} "
              f"collisions={collisions}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
