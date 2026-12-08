"""RS 电机离线回放 / Verify the RS MIT trial with recorded encoder feedback and a MuJoCo arm."""

from argparse import SUPPRESS
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from rebot_policyik_sdk.cli import CommandParser, run_cli, short_reason
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, config_path, load_config
from . import __version__
from .servo_io import CONTROL_DT

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/rs-servo-16k"


def export_actor(weights, output):
    import mujoco
    import torch
    from stable_baselines3 import PPO
    from .env import ReachEnv
    from .feedback_policy import FeedbackPolicy

    class Actor(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.mlp = policy.mlp_extractor.policy_net
            self.head = policy.action_net
            self.servo = policy.servo

        def forward(self, obs):
            return self.servo(obs, self.head(self.mlp(obs[:, :38]))).clamp(-1, 1)

    torch.set_num_threads(1)
    ppo = PPO.load(weights, device="cpu")
    if not isinstance(ppo.policy, FeedbackPolicy):
        raise ValueError("Expected the B601-RS servo-feedback PPO checkpoint")
    env = ReachEnv(**ppo.reach_task)
    actor = torch.jit.trace(Actor(ppo.policy).eval(), torch.zeros(1, 44))
    checks, samples = [], []
    for i in range(4):
        obs, _ = env.reset(seed=i)
        for _ in range(24):
            samples.append(obs)
            obs, _, terminated, truncated, _ = env.step(ppo.predict(obs, deterministic=True)[0])
            if terminated or truncated:
                break
        mujoco.mj_forward(env.model, env.data)
        checks.append(dict(q=env.data.qpos[env.q_idx].tolist(), xyz=env.tcp.xpos.tolist(),
                           rotation=env.tcp.xmat.reshape(3, 3).tolist()))
    batch = np.stack(samples)
    with torch.inference_mode():
        np.testing.assert_allclose(actor(torch.from_numpy(batch)).numpy(),
                                   ppo.predict(batch, deterministic=True)[0], atol=1e-6, rtol=0)
    meta = dict(arm=env.arm, low=env.low.tolist(), high=env.high.tolist(), fk_checks=checks)
    torch.jit.save(actor, str(output), _extra_files={f"{env.arm}.json": json.dumps(meta)})
    env.close()


def sdk_worker(actor_path, capture_path, config_path):
    from rebot_policyik_sdk.hardware_config import JOINTS, RS_CONFIG
    from .rs_mit_trial import RSMITTrial
    import torch

    torch.set_num_threads(1)

    class RecordingMotor:
        def __init__(self):
            self.packet = None

        def send_mit(self, pos, vel, kp, kd, tau):
            self.packet = (pos, vel, kp, kd, tau)

    cfg = load_config(config_path)
    motors = {name: RecordingMotor() for name in JOINTS}

    class RecordingGroup:
        joint_names = JOINTS
        mode = "mit"

        def send_mit(self, pos, vel, tau):
            for joint, p, v, effort in zip(cfg.joints, pos, vel, tau):
                motors[joint.name].send_mit(p, v, joint.kp, joint.kd, effort)

    arm = SimpleNamespace(arm=RecordingGroup(), hardware_yaml=RS_CONFIG, arm_control_mode="mit")
    rows = json.loads(capture_path.read_text())["live_shadow"]
    if not rows:
        raise ValueError("Capture has no encoder samples")
    sample = (rows[0]["t"], rows[0]["q_rad"], np.zeros(6))
    now = sample[0]
    holds = []
    def make_control():
        return RSMITTrial(actor_path, lambda: sample, sample[1],
                          lambda arm, dt, reason: holds.append(reason), clock=lambda: now, config=cfg)

    control = make_control()
    rejected = {name: 0 for name in JOINTS}
    below_zero = np.zeros(6, dtype=int)
    min_tolerated = np.full(6, np.inf)
    min_q = np.full(6, np.inf)
    max_q = np.full(6, -np.inf)
    proposals = 0
    last_sample = None
    for row in rows:
        q = np.asarray(row["q_rad"])
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Expected six finite encoder readings in every frame")
        min_q = np.minimum(min_q, q)
        max_q = np.maximum(max_q, q)
        bad_axes = control.feedback_violations(q)
        tolerated_axes = (q < control.low) & ~bad_axes
        below_zero += tolerated_axes
        min_tolerated[tolerated_axes] = np.minimum(min_tolerated[tolerated_axes], q[tolerated_axes])
        for name, bad in zip(JOINTS, bad_axes):
            rejected[name] += int(bad)
        now = row["t"]
        if last_sample is not None and now <= last_sample[0]:
            raise ValueError("Capture timestamps must be strictly increasing")
        velocity = (q - last_sample[1]) / (now - last_sample[0]) if last_sample else np.zeros(6)
        sample = (now, q, velocity)
        last_sample = (now, q)
        for motor in motors.values():
            motor.packet = None
        control(arm, 1 / cfg.rate)
        sent = [m.packet is not None for m in motors.values()]
        if any(sent) and (not all(sent) or any(rejected.values()) or control.fault or control.finished):
            raise RuntimeError("Unexpected MIT output during encoder replay")
        proposals += int(all(sent))
    if len(holds) + proposals != len(rows):
        raise RuntimeError("Incomplete encoder replay")
    details = [dict(joint=i+1, outside_frames=rejected[name],
                    measured_deg=np.rad2deg([min_q[i], max_q[i]]).round(5).tolist(),
                    allowed_deg=np.rad2deg([control.feedback_low[i], control.high[i]]).round(5).tolist())
               for i, name in enumerate(JOINTS) if rejected[name]]
    tolerated = [dict(joint=i+1, frames=int(count), min_reading_deg=float(np.rad2deg(min_tolerated[i])),
                      feedback_min_deg=float(np.rad2deg(control.feedback_low[i])),
                      reference_min_deg=float(np.rad2deg(control.low[i])))
                 for i, count in enumerate(below_zero) if count]
    print(json.dumps(dict(rate=cfg.rate, recorded_frames=len(rows), rejected=rejected,
                          outside_joint_details=details, last_q=q.tolist(),
                          tolerated_zero_readings=tolerated,
                          plant_start=np.clip(q, control.low, control.high).tolist(),
                          proposals=proposals, fault=control.fault)), flush=True)
    control = None
    for line in sys.stdin:
        now, stamp, q, velocity = json.loads(line)
        sample = stamp, q, velocity
        if control is None:
            control = make_control()
        for m in motors.values():
            m.packet = None
        control(arm, 1 / cfg.rate)
        print(json.dumps(dict(packets=[m.packet for m in motors.values()], fault=control.fault,
                              finished=control.finished, updates=control.updates),
                         allow_nan=False), flush=True)


def simulate(worker, from_capture):
    import mujoco
    from .env import ReachEnv

    def reply():
        line = worker.stdout.readline()
        if not line:
            raise RuntimeError(f"SDK replay worker exited with status {worker.wait()}")
        return json.loads(line)

    setup = reply()
    if from_capture and any(setup["rejected"].values()):
        return setup, [], "measured_joints_outside_limits"
    env = ReachEnv(precision=True, servo_feedback=True)
    try:
        options = {"start_deg": np.rad2deg(setup["plant_start"])} if from_capture else {}
        env.reset(seed=0, options=options)
    except ValueError as exc:
        env.close()
        return setup, [], str(exc)
    model, data = env.model, env.data
    rate = setup["rate"]
    dt = 1 / rate
    ids = env.servos
    saved_timestep = model.opt.timestep
    saved_limits = model.actuator_ctrllimited[ids].copy()
    saved_gains = model.actuator_gainprm[ids].copy()
    saved_bias = model.actuator_biasprm[ids].copy()
    model.opt.timestep = dt
    # Shift the position actuator reference by feedforward/kp so MuJoCo applies the
    # recorded MIT law including its force limit and implicit velocity damping.
    model.actuator_ctrllimited[ids] = False
    origin = env.tcp.xpos.copy()
    # Model the residual outside the physical joint range as a fixed encoder offset
    # in this replay. Feedback and MIT position targets use the same encoder units.
    encoder_offset = (np.array(setup["last_q"]) - setup["plant_start"]
                      if from_capture else np.zeros(6))
    last_q = data.qpos[env.q_idx].copy() + encoder_offset
    stamp, next_read = 0., 0.
    velocity = np.zeros(6)
    trace = []
    updates = 0
    fault = None
    try:
        for tick in range(round(4 * rate) + 1):
            now = tick * dt
            if now + 1e-9 >= next_read:
                q = data.qpos[env.q_idx] + encoder_offset
                velocity = (q - last_q) / (now - stamp) if tick else velocity
                last_q, stamp = q, now
                next_read += CONTROL_DT
            worker.stdin.write(json.dumps([now, stamp, last_q.tolist(), velocity.tolist()]) + "\n")
            worker.stdin.flush()
            response = reply()
            updates = response["updates"]
            if response["fault"]:
                fault = f"{now:.3f} s: {response['fault']}"
                break
            if response["finished"]:
                if now < 4 or any(p is not None for p in response["packets"]):
                    raise RuntimeError("Unexpected end of SDK trial")
                break
            pos, vel, kp, kd, tau = np.asarray(response["packets"]).T
            model.actuator_gainprm[ids, 0] = kp
            model.actuator_biasprm[ids, 1] = -kp
            model.actuator_biasprm[ids, 2] = -kd
            data.ctrl[ids] = pos - encoder_offset + (tau + kd * vel) / kp
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            displacement = (env.tcp.xpos - origin) * 1000
            trace.append(dict(t=(tick + 1) * dt, xyz_displacement_mm=displacement.tolist(),
                              reference_rad=pos.tolist(), collision=bool(data.ncon),
                              error_mm=float(np.linalg.norm(displacement - [0., 0., 5.]))))
            if data.ncon:
                fault = "MuJoCo reported contact"
                break
    finally:
        model.opt.timestep = saved_timestep
        model.actuator_ctrllimited[ids] = saved_limits
        model.actuator_gainprm[ids] = saved_gains
        model.actuator_biasprm[ids] = saved_bias
        env.close()
    if not fault and (updates != 120 or len(trace) != round(4 * rate) or not response["finished"]):
        fault = "Incomplete SDK policy trial"
    return setup, trace, fault


def run_rehearsal(capture, actor, config, sdk_python, *, from_capture):
    child_env = dict(os.environ, PYTHONPATH=str(ROOT))
    cmd = [str(sdk_python), "-m", "rebot_policyik.verify_rs_mit", "--worker", str(actor.resolve()),
           "--capture", str(capture.resolve()), "--config", str(config.resolve())]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=child_env) as worker:
        try:
            result = simulate(worker, from_capture)
        finally:
            worker.stdin.close()
        if worker.wait():
            raise RuntimeError("SDK replay worker failed")
    return result


def trajectory_checks(trace, fault, rate):
    if not trace:
        return {"sdk_rehearsal_complete": False}
    xyz = np.array([r["xyz_displacement_mm"] for r in trace])
    return dict(sdk_rehearsal_complete=fault is None, no_model_contact=not any(r["collision"] for r in trace),
                no_downward_excursion_over_1mm=bool(xyz[:, 2].min() >= -1),
                no_upward_excursion_over_6mm=bool(xyz[:, 2].max() <= 6),
                lateral_excursion_within_2mm=bool(np.linalg.norm(xyz[:, :2], axis=1).max() <= 2),
                final_second_within_1mm=fault is None and max(r["error_mm"] for r in trace[-round(rate):]) <= 1)


def main():
    parser = CommandParser(training_version=__version__, description=__doc__)
    parser.add_argument("--weights", type=Path, default=RUN / "policy.zip", help="PPO 权重 / PPO checkpoint")
    parser.add_argument("--capture", type=Path, default=RUN / "first-hardware-shadow.json", help="编码器记录 / Encoder capture JSON")
    parser.add_argument("--from-capture", action="store_true", help="从末帧姿态回放并逐帧检查限位 / Use the last measured pose and enforce limits on every captured frame")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="机械臂配置 / Arm profile YAML")
    parser.add_argument("--sdk-python", type=Path, default=ROOT / ".venv-hardware/bin/python", help="SDK 解释器 / SDK Python")
    parser.add_argument("--save-actor", type=Path, help="保存已验证的推理权重 / Keep the verified TorchScript actor for the SDK runtime")
    parser.add_argument("--worker", type=Path, help=SUPPRESS)
    args = parser.parse_args()
    args.config = config_path(args.config)
    if load_config(args.config).arm != "rs":
        parser.error("请选择 RS 配置 / This RS diagnostic requires the RS device profile")
    if args.worker:
        sdk_worker(args.worker, args.capture, args.config)
        return
    with TemporaryDirectory() as tmp:
        actor = Path(tmp) / "actor.pt"
        export_actor(args.weights, actor)
        setup, trace, fault = run_rehearsal(args.capture, actor, args.config, args.sdk_python,
                                            from_capture=args.from_capture)
        print(f"编码器帧/Encoder frames {setup['recorded_frames']} · 模拟指令/Mock commands {setup['proposals']}")
        for item in setup["outside_joint_details"]:
            print(f"J{item['joint']} 实测/Measured {item['measured_deg']}° · 允许/Allowed {item['allowed_deg']}°。")
        for item in setup["tolerated_zero_readings"]:
            print(f"J{item['joint']} 零位容差内/Within zero tolerance {item['frames']} · "
                  f"最低/Min {item['min_reading_deg']:.5f}°，参考下限/Reference min {item['reference_min_deg']:g}°。")
        if trace:
            start = "实测起点/Measured start" if args.from_capture else "训练起点/Training start"
            print(f"{start} · +Z 5 mm · 模拟指令/Mock commands {len(trace)} · "
                  f"末帧位移/Final displacement {np.round(trace[-1]['xyz_displacement_mm'], 3).tolist()} mm。")
        checks = trajectory_checks(trace, fault, setup["rate"])
        if not all(checks.values()):
            print("仿真失败/Replay failed ·", short_reason(fault or ", ".join(k for k, v in checks.items() if not v)))
            raise SystemExit(2)
        if args.save_actor:
            with args.save_actor.open("xb") as dest:
                dest.write(actor.read_bytes())


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
