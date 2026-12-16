"""Train a local six-dimensional PolicyIK actor with FK warm-up and clipped PPO.

MuJoCo supplies collision-free joint configurations, pose differences and local
kinematics. PPO uses a batched local approximation with randomized servo lag.
The full nonlinear plant and SDK guards are evaluated separately.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.motion_planner import ROTATION_WEIGHT, rotation_error
from rebot_policyik_sdk.pose_io import (DM_POSE_RESPONSE_TIME, FINE_RESPONSE_TIME, POSE_FORMAT,
                                       POSE_INPUTS, POSE_SCALE, POSE_STEP)
from rebot_policyik_sdk.servo_io import CONTROL_DT, FINE_SPEED_DEG_S


POS_TOL = .001 / POSE_SCALE
ROT_TOL = float(np.deg2rad(1.) * ROTATION_WEIGHT / POSE_SCALE)
JOINT_LIMIT = float(np.deg2rad(FINE_SPEED_DEG_S) * CONTROL_DT / POSE_STEP)


def project(matrix, vector):
    return torch.bmm(matrix, vector.unsqueeze(2)).squeeze(2)


class PoseActor(nn.Module):
    """A shared neural policy on the six motion axes, equivariant to SVD sign flips."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32),
                                 nn.Tanh(), nn.Linear(32, 1))

    def forward(self, obs):
        s, error = obs[:, :6], obs[:, 6:12]
        vt = obs[:, 12:48].reshape(-1, 6, 6)
        velocity = project(vt, obs[:, 48:54]).clamp(-2, 2)
        previous = project(vt, obs[:, 54:60])
        direction = torch.tanh(8 * error)
        features = torch.stack((torch.log(s.clamp_min(.0001) * 10), error.abs(),
                                direction * velocity, direction * previous), dim=2)
        # A zero residual gives exactly zero command. The policy learns the
        # response in each direction and converts it back into six joint steps.
        gain = self.net(features).squeeze(2).clamp(-6, 3).exp()
        return project(vt.transpose(1, 2), gain * error)


def sample_poses(arm, n, seed):
    """Collect FK pairs without using an IK solver or a teacher controller."""
    rng = np.random.default_rng(seed)
    model = mujoco.MjModel.from_xml_path(str(load_config(f"rebotarm_{arm}.yaml").collision_model))
    data = mujoco.MjData(model)
    tcp = data.site("tcp")
    joints = [model.joint(f"joint{i}") for i in range(1, 7)]
    indices = [j.qposadr[0] for j in joints]
    dofs = [j.dofadr[0] for j in joints]
    low, high = np.array([j.range for j in joints]).T
    jp, jr = np.empty((2, 3, model.nv))
    jacobians, errors, steps = [], [], []
    for _ in range(10 * n):
        q = rng.uniform(low + .025, high - .025)
        step = rng.uniform(-.012, .012, 6)
        data.qpos[indices] = q
        mujoco.mj_fwdPosition(model, data)
        if data.ncon or tcp.xpos[2] < .03:
            continue
        position, rotation = tcp.xpos.copy(), tcp.xmat.reshape(3, 3).copy()
        mujoco.mj_jacSite(model, data, jp, jr, tcp.id)
        data.qpos[indices] = q + step
        mujoco.mj_fwdPosition(model, data)
        if data.ncon:
            continue
        jacobians.append(np.vstack((jp[:, dofs], ROTATION_WEIGHT * jr[:, dofs])))
        angular = rotation_error(tcp.xmat.reshape(3, 3), rotation)
        errors.append(np.r_[tcp.xpos - position, ROTATION_WEIGHT * angular])
        steps.append(step)
        if len(steps) == n:
            break
    if len(steps) != n:
        raise RuntimeError("Insufficient contact-free training poses")
    u, s, vt = np.linalg.svd(np.array(jacobians))
    samples = (u, s, vt, np.array(errors) / POSE_SCALE, np.array(steps) / POSE_STEP)
    response_time = DM_POSE_RESPONSE_TIME if arm == "dm" else FINE_RESPONSE_TIME
    return tuple(torch.tensor(x, dtype=torch.float32) for x in samples), CONTROL_DT / response_time


def observation(u, s, vt, error, velocity, previous):
    return torch.cat((s, project(u.transpose(1, 2), error), vt.flatten(1), velocity, previous), dim=1)


def warmup(actor, samples, rate):
    # Learn small closing steps from measured FK pairs. Add sensor noise so
    # nearly uncontrollable directions do not dominate the fitted policy.
    optimizer = torch.optim.Adam(actor.parameters(), lr=.004)
    for _ in range(1200):
        idx = torch.randint(len(samples[0]), (256,))
        u, s, vt, error, steps = (x[idx] for x in samples)
        error = error + .012 * torch.randn_like(error)
        obs = observation(u, s, vt, error, .12 * torch.randn_like(error), .08 * torch.randn_like(error))
        loss = (actor(obs) - rate * steps).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"FK warm-up RMSE {loss.item()**.5:.5f}", flush=True)


def log_prob(action, mean, sigma):
    # The covariance is fixed within each PPO update and cancels in the ratio.
    return -.5 * ((action - mean) / sigma).square().sum(1)


@torch.no_grad()
def rollout(actor, data, batch, horizon, sigma, group=1):
    samples, share = data
    batch //= group
    idx = torch.randint(len(samples[0]), (batch,))
    u, s, vt, _, _ = (x[idx] for x in samples)
    # Include pure rotation, pure translation and simultaneous corrections.
    error = torch.randn(batch, 2, 3)
    error /= error.norm(dim=2, keepdim=True).clamp_min(1e-6)
    error *= torch.rand(batch, 2, 1) * 1.35
    error[:batch//4, 0] = 0.
    error[batch//4:batch//2, 1] = 0.
    error = error.flatten(1)
    axis = error / error.norm(dim=1, keepdim=True).clamp_min(1e-6)
    previous = torch.zeros_like(error)
    older = previous
    velocity = .02 * torch.randn_like(error)
    response = .18 + .60 * torch.rand(batch, 1)
    delay = torch.rand(batch, 1)
    threshold = .02 * torch.rand_like(error)
    # Replicas share an initial task and actuator parameters but sample
    # independent actions, so advantages can account for task difficulty.
    u, s, vt, axis, error, velocity, previous, older, response, delay, threshold = (
        x.repeat_interleave(group, 0) for x in
        (u, s, vt, axis, error, velocity, previous, older, response, delay, threshold))
    obs_list, actions, rewards, probs = [], [], [], []
    for _ in range(horizon):
        obs = observation(u, s, vt, error, velocity, previous)
        mean = actor(obs)
        action = mean + sigma * torch.randn_like(mean) if sigma else mean
        # Use the SDK's joint and task-space envelope in the rollout.
        proposed = project(u, s * project(vt, action)) * (POSE_STEP / POSE_SCALE)
        bound = torch.stack((error[:, :3].norm(dim=1).clamp_min(POS_TOL),
                             error[:, 3:].norm(dim=1).clamp_min(ROT_TOL)), dim=1) * share
        scale = (proposed.reshape(-1, 2, 3).norm(dim=2) / bound).amax(1, keepdim=True)
        scale = torch.maximum(scale, action.abs().amax(1, keepdim=True) / JOINT_LIMIT)
        applied = action / scale.clamp_min(1.)
        desired = delay * previous + (1 - delay) * applied
        velocity = velocity + response * (desired - velocity)
        travel = velocity * (1 - threshold / (velocity.abs() + .03))
        error -= project(u, s * project(vt, travel)) * (POSE_STEP / POSE_SCALE)
        pos, rot = error[:, :3].norm(dim=1), error[:, 3:].norm(dim=1)
        # Dense return for convergence, quiet motion, and staying within both tolerances.
        reward = -(pos + rot) + .3 * ((pos < POS_TOL) & (rot < ROT_TOL)).float()
        lateral = error - axis * (axis * error).sum(1, keepdim=True)
        reward -= 3. * lateral.norm(dim=1)
        reward -= .7 * (applied - previous).square().sum(1)
        reward -= .3 * (applied - 2 * previous + older).square().sum(1)
        reward -= .4 * velocity.square().sum(1)
        obs_list.append(obs)
        actions.append(action)
        rewards.append(reward)
        if sigma:
            probs.append(log_prob(action, mean, sigma))
        older, previous = previous, applied
    return torch.cat(obs_list), torch.cat(actions), torch.stack(rewards), torch.cat(probs) if probs else None, error


def ppo(actor, data, updates, checkpoint):
    critic = nn.Sequential(nn.Linear(24, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam([dict(params=actor.parameters(), lr=.00012),
                            dict(params=critic.parameters(), lr=.003)])
    if checkpoint is not None:
        critic.load_state_dict(checkpoint["critic"])
        opt.load_state_dict(checkpoint["optimizer"])
    batch, horizon, group = 128, 32, 4
    for k in range(updates):
        sigma = .018 - .014 * k / updates
        obs, action, rewards, old_logp, _ = rollout(actor, data, batch, horizon, sigma, group)
        # Values should not depend on the arbitrary sign of each singular vector.
        vt = obs[:, 12:48].reshape(-1, 6, 6)
        state = torch.cat((obs[:, :6].log1p(), obs[:, 6:12].abs(),
                           project(vt, obs[:, 48:54]).abs(), project(vt, obs[:, 54:]).abs()), dim=1)
        with torch.no_grad():
            values = critic(state).reshape(horizon, batch)
            advantages = torch.zeros_like(values)
            carry = next_value = 0.
            for t in reversed(range(horizon)):
                td = rewards[t] + .97 * next_value - values[t]
                carry = td + .97 * .92 * carry
                advantages[t] = carry
                next_value = values[t]
            returns = (advantages + values).flatten()
            grouped = advantages.reshape(horizon, -1, group)
            centered = grouped - grouped.mean(dim=2, keepdim=True)
            adv = centered.flatten() / (centered.std() + 1e-8)
        for _ in range(3):
            for idx in torch.randperm(len(obs)).split(512):
                mean = actor(obs[idx])
                ratio = (log_prob(action[idx], mean, sigma) - old_logp[idx]).exp()
                objective = torch.minimum(ratio * adv[idx], ratio.clamp(.8, 1.2) * adv[idx])
                loss = -objective.mean() + .5 * (critic(state[idx]).flatten() - returns[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), .5)
                nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                opt.step()
        if k % 10 == 0 or k == updates - 1:
            print(f"PPO {k+1}/{updates}  mean return {rewards.sum(0).mean():.3f}", flush=True)
    return critic, opt, updates * batch * horizon


def evaluate(actor, test):
    with torch.random.fork_rng():
        torch.manual_seed(9876)
        _, _, rewards, _, error = rollout(actor, test, 1024, 48, 0.)
    mm = error[:, :3].norm(dim=1) * POSE_SCALE * 1000
    deg = torch.rad2deg(error[:, 3:].norm(dim=1) * POSE_SCALE / ROTATION_WEIGHT)
    return dict(success=int(((mm <= 1.) & (deg <= 1.)).sum()), episodes=len(mm),
                mean_mm=float(mm.mean()), mean_deg=float(deg.mean()), mean_return=float(rewards.sum(0).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("rs", "dm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1612)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--resume", type=Path, help="Continue a pose_ppo.pth checkpoint")
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    actor = PoseActor()
    data = sample_poses(args.arm, 4096, args.seed)
    test = sample_poses(args.arm, 1024, args.seed + 1)
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        meta = checkpoint["metadata"]
        if meta["arm"] != args.arm or meta["format"] != POSE_FORMAT:
            raise ValueError("Incompatible pose checkpoint")
        actor.load_state_dict(checkpoint["actor"])
    else:
        warmup(actor, data[0], .06 if args.arm == "dm" else .11)
    before = evaluate(actor, test)
    print("Before PPO", before, flush=True)
    critic, opt, count = ppo(actor, data, args.updates, checkpoint)
    if checkpoint is not None:
        count += checkpoint["metadata"]["ppo_steps"]
    after = evaluate(actor, test)
    print("After PPO", after, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    meta = dict(arm=args.arm, format=POSE_FORMAT, inputs=POSE_INPUTS, outputs=6,
                rotation_weight=ROTATION_WEIGHT, pose_step=POSE_STEP, pose_scale=POSE_SCALE,
                ppo_steps=count, seed=args.seed, before=before, after=after)
    torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), optimizer=opt.state_dict(),
                    metadata=meta), args.out / "pose_ppo.pth")
    scripted = torch.jit.script(actor.eval())
    torch.jit.save(scripted, str(args.out / f"b601_{args.arm}_pose.pt"),
                   _extra_files={f"{args.arm}.json": json.dumps(meta)})
    (args.out / "metrics.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
