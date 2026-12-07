"""Paired evaluation of the calibrated PPO actor and the unchanged Pinocchio baseline.

From the project root on this host:
    pin_site=/home/lan/miniforge3/envs/lerobot/lib/python3.12/site-packages/cmeel.prefix/lib/python3.12/site-packages
    PYTHONPATH="$PWD:$pin_site" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python runs/rs-servo-16k/benchmark.py --split holdout
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from stable_baselines3 import PPO

from rebot_policyik.env import ReachEnv, CONTROL_DT, HORIZON, FINAL_WINDOW

RUN = Path(__file__).resolve().parent
PRIOR = RUN.parent / "rs-grid-20261203-100526" / "pinocchio-comparison"
spec = importlib.util.spec_from_file_location("fixed_pinocchio_baseline", PRIOR / "benchmark.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
SEEDS = dict(dev=range(78000, 78064), previous=[*range(20000, 20100), *range(30000, 30100)],
             holdout=range(91000, 91200))


def rollout(env, act, seed, goal):
    obs, info = env.reset(seed=seed, options={"goal_xyz": goal})
    errors = [info["distance_m"] * 1000]
    pos = info["tcp_xyz"]
    speeds, times = [], []
    for _ in range(HORIZON):
        start = perf_counter_ns()
        action = act(obs)
        times.append((perf_counter_ns() - start) / 1000)
        obs, _, collision, timeout, info = env.step(action)
        errors.append(info["distance_m"] * 1000)
        speeds.append(float(np.linalg.norm(info["tcp_xyz"] - pos) / CONTROL_DT))
        pos = info["tcp_xyz"]
        if collision or timeout:
            break
    summary = dict(seed=seed, goal_m=goal.tolist(), collision=collision, errors_mm=errors,
                   peak_tcp_speed_m_s=max(speeds), action_median_us=float(np.median(times)))
    return summary


def summarize(rows):
    success_rows = [r for r in rows if not r["collision"] and len(r["errors_mm"]) == HORIZON + 1]
    tails = [r["errors_mm"][-FINAL_WINDOW:] for r in rows]
    result = dict(episodes=len(rows), collisions=len(rows)-len(success_rows),
                  tail_mean_mm=float(np.mean([np.mean(t) for t in tails])),
                  tail_max_mm=float(max(map(max, tails))),
                  median_peak_tcp_speed_m_s=float(np.median([r["peak_tcp_speed_m_s"] for r in rows])),
                  median_episode_action_us=float(np.median([r["action_median_us"] for r in rows])))
    for mm in (10, 1, 0.1):
        reached = 0
        reexits = 0
        settled = []
        held = 0
        for row in rows:
            inside = np.asarray(row["errors_mm"]) <= mm
            reached += int(inside.any())
            reexits += int((inside[:-1] & ~inside[1:]).any())
            if row["collision"] or len(inside) != HORIZON + 1:
                continue
            held += int(inside[-FINAL_WINDOW:].all())
            if inside[-1]:
                out = np.flatnonzero(~inside)
                settled.append((out[-1] + 1 if out.size else 0) * CONTROL_DT)
        result[str(mm)] = dict(reached=reached, held_final_second=held, reexits=reexits,
                               settled=len(settled), median_settle_s=float(np.median(settled)) if settled else None,
                               p95_settle_s=float(np.quantile(settled,.95)) if settled else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SEEDS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights = RUN / "policy.zip"
    ppo = PPO.load(weights, device="cpu")
    urdf = RUN.parents[1] / "rebot_policyik_sdk/config/b601_rs.urdf"
    model_digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
    assert model_digest == "3a7f1ec9bf286771e81539fff9d0b207a3229390735c58c3241af050e019bb7f"
    gains = dict(kp=0.35, kd=1.5)  # Gains selected in the original paired run.
    pin = baseline.PinPositionIK(urdf)
    policy_env = ReachEnv(**ppo.reach_task)
    pin_env = ReachEnv(**dict(ppo.reach_task, servo_feedback=False, precision=False))
    policy_act = lambda obs: ppo.predict(obs, deterministic=True)[0]
    pin_act = lambda obs: pin.action(pin_env, **gains)
    controllers = dict(PolicyIK=(policy_env, policy_act), Pinocchio=(pin_env, pin_act))
    episodes = {k: [] for k in controllers}
    warmup = policy_env.reset(seed=9901)[1]["goal_xyz"]
    for env, act in controllers.values():
        rollout(env, act, 9901, warmup)
    for i, seed in enumerate(SEEDS[args.split]):
        goal = policy_env.reset(seed=seed)[1]["goal_xyz"]
        order = list(controllers) if i % 2 == 0 else list(reversed(controllers))
        for key in order:
            row = rollout(*controllers[key], seed, goal)
            episodes[key].append(row)
        assert episodes["PolicyIK"][-1]["errors_mm"][0] == episodes["Pinocchio"][-1]["errors_mm"][0]
    if args.split == "previous":
        previous = json.loads((RUN.parent / "rs-precision-32k" / "pinocchio-paired.json").read_text())
        for row, old in zip(episodes["Pinocchio"], previous["episodes"]["Pinocchio"], strict=True):
            assert row["seed"] == old["seed"] and row["goal_m"] == old["goal"]
            np.testing.assert_allclose(row["errors_mm"], old["errors_mm"], rtol=0, atol=1e-8)
    summaries = {k:summarize(rows) for k,rows in episodes.items()}
    actor, reference = summaries.values()
    # Fixed acceptance criteria for the point-reaching task.
    passed = (actor["collisions"] == 0 and actor["0.1"]["held_final_second"] == len(SEEDS[args.split])
              and actor["tail_mean_mm"] < reference["tail_mean_mm"]
              and all(actor[t]["reexits"] <= reference[t]["reexits"]
                      and actor[t]["median_settle_s"] < reference[t]["median_settle_s"]
                      and actor[t]["p95_settle_s"] < reference[t]["p95_settle_s"] for t in ("1","0.1")))
    report = dict(split=args.split, passed=passed, summaries=summaries, pin_gains=gains,
                  dt_s=CONTROL_DT, tail_steps=FINAL_WINDOW, policy_steps=ppo.num_timesteps,
                  policy_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), urdf_sha256=model_digest,
                  episodes=episodes)
    (RUN / f"{args.split}-paired.json").write_text(json.dumps(report, allow_nan=False))
    print(json.dumps(dict(split=args.split, passed=passed, summaries=summaries), indent=2))
    for env, _ in controllers.values():
        env.close()


if __name__ == "__main__":
    main()
