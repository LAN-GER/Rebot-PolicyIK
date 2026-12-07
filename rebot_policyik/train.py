"""Train a CPU PPO policy on the B601-RS position task."""

import argparse
import json
from pathlib import Path
import time
from zipfile import ZipFile

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from .env import DEFAULT_START_DEG, ReachEnv, require_display
from .feedback_policy import FeedbackPolicy


class TrainingMonitor(BaseCallback):
    def __init__(self, render, grid=None):
        super().__init__()
        self.render = render
        self.grid = grid
        self.next_frame = 0.0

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000, help="transitions for this run")
    parser.add_argument("--resume", type=Path, help="continue from a saved PPO model or checkpoint")
    parser.add_argument("--envs", type=int, default=4, help="number of sampling environments")
    parser.add_argument("--parallel", action="store_true",
                        help="run each sampling environment in its own CPU process")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start-deg", type=float, nargs=6)
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="fixed target in base-frame meters (default: sample reachable goals)")
    parser.add_argument("--precision", action="store_true",
                        help="use velocity damping and train for a sustained 1 mm hold; supports --resume")
    parser.add_argument("--servo-feedback", action="store_true",
                        help="calibrate a local feedback layer in the PPO actor and train for a 0.1 mm hold")
    parser.add_argument("--tolerance", type=float, help="training tolerance in meters for a new policy")
    parser.add_argument("--out", type=Path, default=Path("runs/rs"))
    parser.add_argument("--render", action="store_true",
                        help="watch all training arms in one MuJoCo window and record TensorBoard curves")
    parser.add_argument("--tensorboard", action="store_true",
                        help="record live TensorBoard curves without requiring a graphics desktop")
    args = parser.parse_args()
    if args.steps < 1 or args.envs < 1:
        parser.error("--steps and --envs must be positive")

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
            parser.error("--resume uses the task settings stored in the checkpoint")
        with ZipFile(args.resume) as checkpoint_zip:
            metadata = json.loads(checkpoint_zip.read("data"))
        task = metadata["reach_task"]
        convert_actor = args.servo_feedback and not task.get("servo_feedback", False)
        if args.precision and not task.get("precision"):
            task.update(precision=True, tolerance=0.001)
        seed = (metadata["seed"] + metadata["num_timesteps"]) % (2**32)
    else:
        start_deg = DEFAULT_START_DEG if args.start_deg is None else args.start_deg
        tolerance = 0.001 if args.precision else 0.01
        if args.tolerance is not None:
            tolerance = args.tolerance
        task = dict(start_deg=list(start_deg), goal_xyz=args.goal, tolerance=tolerance)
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
        parser.error(f"{args.out} already exists. Choose a new --out directory.")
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
            print(f"Parallel sampling with {envs.num_envs} CPU workers and one PPO learner", flush=True)
        feedback = task.get("servo_feedback", False)
        learning_rate = 0.00003 if feedback else (0.0001 if task.get("precision") else 0.0003)
        if args.resume and not convert_actor:
            # SB3 sizes its rollout buffer at load time, including the environment count.
            overrides = {"learning_rate": learning_rate} if task.get("precision") else {}
            model = PPO.load(args.resume, env=envs, device="cpu", seed=seed, **overrides)
        else:
            model = PPO(FeedbackPolicy if feedback else "MlpPolicy", envs, device="cpu", seed=seed, verbose=1,
                        n_steps=256, batch_size=128, n_epochs=8, gamma=0.99,
                        learning_rate=learning_rate,
                        policy_kwargs={"net_arch": [128, 128], "log_std_init": -4.0 if feedback else -0.7})
            if convert_actor:
                source = PPO.load(args.resume, device="cpu")
                missing, extra = model.policy.load_state_dict(source.policy.state_dict(), strict=False)
                if extra or any(not key.startswith("servo.") for key in missing):
                    raise ValueError("Source checkpoint does not match the RS PPO network")
                with torch.no_grad():
                    model.policy.log_std.fill_(-4.0)
                model.num_timesteps = source.num_timesteps
            if feedback:
                from .calibrate import calibrate
                calibrate(model.policy.servo)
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
            callbacks.append(TrainingMonitor(args.render, grid))
            print(f"TensorBoard logs: {model.tensorboard_log}", flush=True)
        model.learn(total_timesteps=args.steps, callback=callbacks, log_interval=1 if visualize else 10,
                    reset_num_timesteps=args.resume is None)
        model.save(args.out / "policy.zip")
        print(f"Saved {args.out / 'policy.zip'} after {model.num_timesteps} steps")
    finally:
        if grid is not None:
            grid.close()
        envs.close()


if __name__ == "__main__":
    main()
