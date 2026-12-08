"""训练 CPU PPO 策略 / Train a CPU PPO policy on the B601 position task."""

import json
from pathlib import Path
import time
from zipfile import ZipFile

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from rebot_policyik_sdk.cli import CommandParser, run_cli
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from . import __version__
from .env import ReachEnv, require_display
from .feedback_policy import FeedbackPolicy


class TrainingMonitor(BaseCallback):
    def __init__(self, render, grid=None):
        super().__init__()
        self.render = render
        self.grid = grid
        self.next_frame = 0.0

    def _on_rollout_end(self):
        print(f"已采样 / Sampled · {self.num_timesteps} 步/steps", flush=True)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.logger.record_mean("reach/final_mean_error_mm", 1000 * info["final_mean_m"])
                self.logger.record_mean("reach/final_max_error_mm", 1000 * info["final_max_m"])
        if self.render:
            if self.grid is None:
                visible, = self.training_env.env_method("show_frame", self.num_timesteps, indices=[0])
            else:
                visible = self.grid.draw(self.locals["infos"], self.num_timesteps)
            if not visible:
                return False
            time.sleep(max(0, self.next_frame - time.monotonic()))
            self.next_frame = time.monotonic() + 1 / ReachEnv.metadata["render_fps"]
        return True


def main():
    parser = CommandParser(training_version=__version__, description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000, help="本次采样步数 / transitions for this run")
    parser.add_argument("--resume", type=Path, help="从权重续训 / continue from a saved PPO model or checkpoint")
    parser.add_argument("--envs", type=int, default=4, help="采样环境数 / number of sampling environments")
    parser.add_argument("--parallel", action="store_true",
                        help="每个环境独立进程采样 / run each sampling environment in its own CPU process")
    parser.add_argument("--seed", type=int, help="随机种子 / Random seed")
    parser.add_argument("--start-deg", type=float, nargs=6, help="起点 J1–J6 / Start joints (°)")
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="固定基座系目标（米） / fixed target in base-frame meters (default: sample reachable goals)")
    parser.add_argument("--precision", action="store_true",
                        help="速度阻尼与 1 mm 稳定训练 / use velocity damping and train for a sustained 1 mm hold; supports --resume")
    parser.add_argument("--servo-feedback", action="store_true",
                        help="标定反馈层并训练稳定保持 0.1 mm / calibrate a local feedback layer in the PPO actor and train for a 0.1 mm hold")
    parser.add_argument("--tolerance", type=float, help="新策略训练容差（米） / training tolerance in meters for a new policy")
    parser.add_argument("--out", type=Path, help="训练输出目录 / output directory (default runs/<arm>)")
    parser.add_argument("--render", action="store_true",
                        help="同窗口预览并记录训练曲线 / watch all training arms in one MuJoCo window and record TensorBoard curves")
    parser.add_argument("--tensorboard", action="store_true",
                        help="无窗口记录训练曲线 / record live TensorBoard curves without requiring a graphics desktop")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="机械臂配置 / Arm profile YAML")
    args = parser.parse_args()
    arm = load_config(args.config).arm
    args.out = args.out or Path("runs") / arm
    if args.steps < 1 or args.envs < 1:
        parser.error("步数和环境数须为正 / --steps and --envs must be positive")

    torch.set_num_threads(1)
    visualize = args.render or args.tensorboard
    if args.render:
        try:
            require_display()
        except RuntimeError as exc:
            parser.error(str(exc))
    convert_actor = False
    if args.resume:
        if any(value is not None for value in (args.start_deg, args.goal, args.tolerance)):
            parser.error("续训沿用权重中的任务设置 / --resume uses the task settings stored in the checkpoint")
        with ZipFile(args.resume) as checkpoint_zip:
            metadata = json.loads(checkpoint_zip.read("data"))
        task = metadata["reach_task"]
        if task.get("arm", "rs") != arm:
            parser.error(f"权重与配置的型号不符 / Checkpoint arm {task.get('arm', 'rs')} does not match {arm} config")
        task["arm"] = arm
        convert_actor = args.servo_feedback and not task.get("servo_feedback", False)
        if args.precision and not task.get("precision"):
            task.update(precision=True, tolerance=0.001)
        seed = (metadata["seed"] + metadata["num_timesteps"]) % (2**32)
    else:
        tolerance = 0.001 if args.precision else 0.01
        if args.tolerance is not None:
            tolerance = args.tolerance
        task = dict(arm=arm, start_deg=args.start_deg, goal_xyz=args.goal, tolerance=tolerance)
        if args.precision:
            task["precision"] = True
        seed = 7
    if args.servo_feedback and not task.get("servo_feedback", False):
        task.update(servo_feedback=True, precision=True,
                    tolerance=args.tolerance if args.tolerance is not None else 0.0001)
    if args.seed is not None:
        seed = args.seed
    # Validate the initial task before allocating a run directory.
    probe = ReachEnv(**task)
    probe.reset(seed=seed)
    probe.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        args.out.mkdir()
    except FileExistsError:
        parser.error(f"请更换输出目录 / {args.out} already exists. Choose a new --out directory.")
    use_grid = args.render and args.envs > 1
    envs = make_vec_env(
        ReachEnv, n_envs=args.envs, seed=seed,
        vec_env_cls=SubprocVecEnv if args.parallel else None,
        env_kwargs=dict(task, capture_qpos=use_grid,
                        render_mode="human" if args.render and not use_grid else None),
        monitor_dir=str(args.out / "monitor"),
        monitor_kwargs={"info_keywords": ("is_success", "final_mean_m", "final_max_m", "collision")},
    )
    grid = None
    try:
        if args.parallel:
            print(f"并行采样/Parallel workers {envs.num_envs} · PPO × 1", flush=True)
        feedback = task.get("servo_feedback", False)
        learning_rate = 0.00003 if feedback else (0.0001 if task.get("precision") else 0.0003)
        if args.resume and not convert_actor:
            # SB3 sizes its rollout buffer at load time, including the environment count.
            overrides = {"learning_rate": learning_rate} if task.get("precision") else {}
            model = PPO.load(args.resume, env=envs, device="cpu", seed=seed, verbose=0, **overrides)
        else:
            model = PPO(FeedbackPolicy if feedback else "MlpPolicy", envs, device="cpu", seed=seed, verbose=0,
                        n_steps=256, batch_size=128, n_epochs=8, gamma=0.99,
                        learning_rate=learning_rate,
                        policy_kwargs={"net_arch": [128, 128], "log_std_init": -4.0 if feedback else -0.7})
            if convert_actor:
                source = PPO.load(args.resume, device="cpu")
                missing, extra = model.policy.load_state_dict(source.policy.state_dict(), strict=False)
                if extra or any(not key.startswith("servo.") for key in missing):
                    raise ValueError("Source checkpoint does not match the PPO network")
                with torch.no_grad():
                    model.policy.log_std.fill_(-4.0)
                model.num_timesteps = source.num_timesteps
            if feedback:
                from .calibrate import calibrate
                calibrate(model.policy.servo, arm)
        model.reach_task = task
        checkpoint = CheckpointCallback(save_freq=max(1, 50_000 // args.envs),
                                        save_path=str(args.out / "checkpoints"), name_prefix="ppo")
        callbacks = [checkpoint]
        # A resumed policy can carry the previous run's TensorBoard directory.
        model.tensorboard_log = str(args.out / "tensorboard") if visualize else None
        if visualize:
            if use_grid:
                from .training_grid import TrainingGrid
                grid = TrainingGrid(probe.model, args.envs)

            print(f"训练日志/TensorBoard logs · {model.tensorboard_log}", flush=True)
        callbacks.append(TrainingMonitor(args.render, grid))
        model.learn(total_timesteps=args.steps, callback=callbacks, log_interval=1 if visualize else 10,
                    reset_num_timesteps=args.resume is None)
        model.save(args.out / "policy.zip")
        if feedback:
            from .verify_rs_mit import export_actor
            export_actor(args.out / "policy.zip", args.out / f"b601_{arm}.pt")
        print(f"权重已保存/Checkpoint saved · {args.out / 'policy.zip'} · 总步数/Steps {model.num_timesteps}")
    finally:
        if grid is not None:
            grid.close()
        envs.close()


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
