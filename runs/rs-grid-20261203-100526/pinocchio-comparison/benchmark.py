"""Paired translation-only reaching benchmark. Reproduce on this host from the project root:

    run=runs/rs-grid-20261203-100526
    pin_site=/home/lan/miniforge3/envs/lerobot/lib/python3.12/site-packages/cmeel.prefix/lib/python3.12/site-packages
    PYTHONPATH="$PWD:$pin_site" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
        "$run/pinocchio-comparison/benchmark.py" --weights "$run/policy.zip" \
        --urdf ../reBotArm_control_py/urdf/00-arm-rs_asm-v3/urdf/00-arm-rs_asm-v3.urdf \
        --output /tmp/rebot-paired-results.json
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import pinocchio as pin
from stable_baselines3 import PPO
import torch

from rebot_policyik.env import ReachEnv, FINAL_WINDOW, HORIZON
from rebot_policyik.pin_ik import PinPositionIK

DT = 1 / ReachEnv.metadata["render_fps"]
TOL = 0.01


def validate_geometry(env, controller):
    rng = np.random.default_rng(891)
    env.reset(seed=891)
    max_fk, max_j = 0.0, 0.0
    jac = np.zeros((3, env.model.nv))
    for _ in range(128):
        env.data.qpos[env.q_idx] = rng.uniform(env.low, env.high)
        mujoco.mj_forward(env.model, env.data)
        jac_pin = controller.jacobian(env)
        pin.framesForwardKinematics(controller.model, controller.data, controller.q)
        fk = controller.data.oMf[controller.frame].translation
        mujoco.mj_jacSite(env.model, env.data, jac, None, env.tcp.id)
        max_fk = max(max_fk, float(np.linalg.norm(fk - env.tcp.xpos)))
        max_j = max(max_j, float(np.max(np.abs(jac_pin - jac[:, env.v_idx]))))
    assert max_fk < 1e-5 and max_j < 1e-5
    return dict(max_fk_m=max_fk, max_jacobian_m_per_rad=max_j)


def episode(env, task, act):
    obs, info = env.reset(options=task)
    errors = [info["distance_m"]]
    latencies = []
    for _ in range(HORIZON):
        before = time.perf_counter_ns()
        action = act(env, obs)
        latencies.append((time.perf_counter_ns() - before)/1000)
        obs, _, collision, timeout, info = env.step(action)
        errors.append(info["distance_m"])
        if collision or timeout:
            break
    errors = np.array(errors)
    outside = np.flatnonzero(errors > TOL)
    first_in = np.flatnonzero(errors <= TOL)
    settled = (int(outside[-1])+1 if outside.size else 0) * DT
    return dict(
        goal=info['goal_xyz'].tolist(), initial_mm=float(errors[0]*1000),
        success=bool(info["is_success"]), collision=bool(collision),
        tail_mm=info['final_mean_m']*1000,
        first_s=float(first_in[0]*DT) if len(first_in) else None,
        settle_s=settled if timeout and errors[-1] <= TOL else None,
        errors_mm=(errors*1000).tolist(),
    ), latencies


def summary(rows, latencies):
    errs = np.array([r["tail_mm"] for r in rows])
    first = [r["first_s"] for r in rows if r["first_s"] is not None]
    settled = [r["settle_s"] for r in rows if r["settle_s"] is not None]
    reexits = sum(
        any(prev <= TOL*1000 < cur for prev, cur in zip(r["errors_mm"], r["errors_mm"][1:]))
        for r in rows)
    return dict(n=len(rows), success=sum(r['success'] for r in rows),
                collisions=sum(r['collision'] for r in rows),
                sub_mm=sum(r['tail_mm']<=1 and r['success'] for r in rows),
                settled_n=len(settled), reexits=reexits,
                median_first_s=float(np.median(first)) if first else None,
                median_settle_s=float(np.median(settled)) if settled else None,
                mean_tail_mm=float(errs.mean()), median_tail_mm=float(np.median(errs)),
                p95_tail_mm=float(np.quantile(errs, .95)), worst_tail_mm=float(errs.max()),
                median_control_us=float(np.median(latencies)),
                p95_control_us=float(np.quantile(latencies,.95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = PPO.load(args.weights, device="cpu")
    assert policy.reach_task['tolerance'] == TOL and policy.reach_task['goal_xyz'] is None
    env = ReachEnv(**policy.reach_task)
    solver = PinPositionIK(args.urdf)
    geometry = validate_geometry(env, solver)
    print("Geometry validation:", geometry, flush=True)
    # Materialize the targets once; neither controller receives the FK joint solution.
    def tasks(seeds):
        return [(s, dict(goal_xyz=env.reset(seed=s)[1]['goal_xyz'].copy())) for s in seeds]
    dev = tasks(range(51000,51012))
    test = tasks(range(20000,20100))
    sweep = []
    for kp,kd in itertools.product((0.15,0.35,0.70),(0.6,1.5)):
        rows, durations = [], []
        for _,t in dev:
            row, timing = episode(env,t,lambda e,o:solver.action(e,kp,kd))
            rows.append(row)
            durations.extend(timing)
        sweep.append(dict(kp=kp, kd=kd, **summary(rows,durations)))
    def rank(s):
        return (-s['success'], -s['sub_mm'], -s['settled_n'],
                s['median_settle_s'] if s['median_settle_s'] is not None else float('inf'),
                s['mean_tail_mm'])
    best = min(sweep,key=rank)
    print("Validation-selected DLS:",best,flush=True)
    controllers = dict(policy=lambda e,o:policy.predict(o,deterministic=True)[0],
                       pinocchio=lambda e,o:solver.action(e,best['kp'],best['kd']))
    results = {k:[] for k in controllers}
    timing = {k:[] for k in controllers}
    for act in controllers.values():
        episode(env,dev[0][1],act)
    for i,(seed,t) in enumerate(test):
        # Alternate run order on successive paired tasks to reduce timing drift.
        order=list(controllers) if i%2==0 else list(reversed(controllers))
        for name in order:
            row, times=episode(env,t,controllers[name])
            results[name].append(dict(seed=seed, **row))
            timing[name].extend(times)
    summaries={k:summary(v,timing[k]) for k,v in results.items()}
    for a,b in zip(results['policy'],results['pinocchio'],strict=True):
        assert a['goal']==b['goal'] and a['initial_mm']==b['initial_mm']
    print(json.dumps(summaries, indent=2),flush=True)
    out=dict(checkpoint_steps=policy.num_timesteps, task=policy.reach_task, dt_s=DT,
             tail_steps=FINAL_WINDOW, horizon=HORIZON, pinocchio_version=pin.__version__,
             mujoco_version=mujoco.__version__, weights=str(args.weights), urdf=str(args.urdf),
             weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
             urdf_sha256=hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
             geometry=geometry, dev_seeds=[s for s,_ in dev], tuning=sweep,
             chosen=best, summaries=summaries, episodes=results)
    args.output.write_text(json.dumps(out,ensure_ascii=False,allow_nan=False))
    env.close()


if __name__=='__main__':
    main()
