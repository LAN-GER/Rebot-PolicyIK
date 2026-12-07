"""Watch Pinocchio and PolicyIK drive two independent, synchronized MuJoCo arms."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
import torch

from .env import CONTROL_DT, FINAL_WINDOW, HORIZON, ReachEnv
from .workspace import workspace_excludes
from .hybrid import MAX_GOAL_STEPS, HybridMotion


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "runs/rs-servo-16k/policy.zip"


class Arm:
    def __init__(self, name, env, action, hybrid=None):
        self.name, self.env, self.action = name, env, action
        self.hybrid = hybrid

    def start_goal(self, obs, tolerance_mm):
        self.obs = obs
        self.tolerance_mm = tolerance_mm
        self.errors = [self.env.error * 1000]
        self.trail = [self.env.tcp.xpos.copy()]
        self.entry = 0.0 if self.errors[0] <= tolerance_mm else None
        self.collision = False
        self.contacts = []
        self.ik = None
        self.unreachable = False
        self.started_at = self.env.data.time

    def step(self, record=True, hold=False):
        if self.collision:
            return
        if self.hybrid:
            if self.hybrid.failure and record:
                return
            if hold and self.hybrid.phase != "hold":
                self.hybrid.hold()
            result = self.hybrid.step()
            if result is None:
                return
        else:
            action = np.zeros(6) if hold or self.rejected else self.action(self.obs)
            result = self.env.step(action)
        self.obs, _, self.collision, _, info = result
        if self.collision:
            m = self.env.model
            self.contacts = sorted({tuple(m.body(m.geom_bodyid[g]).name for g in c.geom)
                                    for c in self.env.data.contact})
        if record:
            error = 1000 * info["distance_m"]
            if error > self.tolerance_mm:
                self.entry = None
            elif self.entry is None:
                self.entry = len(self.errors) * CONTROL_DT
            self.errors.append(error)
            if np.linalg.norm(info["tcp_xyz"] - self.trail[-1]) >= .0005:
                self.trail.append(info["tcp_xyz"])

    @property
    def rejected(self):
        return self.unreachable or (self.ik is not None and not self.ik.success) or bool(self.hybrid and self.hybrid.failure)

    def held(self, samples):
        return (not self.rejected and not self.collision and len(self.errors) > samples
                and (not self.hybrid or self.hybrid.phase == "hold" and self.hybrid.handoff_mm is not None)
                and max(self.errors[-samples:]) <= self.tolerance_mm)

    def result(self, samples):
        if self.unreachable:
            status = "unreachable"
        elif self.collision:
            status = "contact"
        elif self.hybrid and self.hybrid.failure:
            status = self.hybrid.failure
        elif self.rejected:
            status = "ik_failed"
        else:
            status = "reached" if self.held(samples) else "timeout"
        row = dict(status=status, final_mm=self.errors[-1], contacts=self.contacts,
                   simulated_s=round(self.env.data.time - self.started_at, 6),
                   settled_s=self.entry if status == "reached" else None)
        if self.hybrid:
            segments = max(0, len(self.hybrid.path) - 1)
            # The shortcut pass always tests the direct edge first.
            row.update(path_segments=segments, direct_segment_clear=(segments == 1) if segments else None,
                       handoff_mm=self.hybrid.handoff_mm,
                       policy_fine_steps=self.hybrid.fine_steps, reapproaches=self.hybrid.reapproaches)
        if self.ik is not None:
            row.update(ik_solved=bool(self.ik.success), ik_residual_mm=float(self.ik.error)*1000,
                       ik_iterations=int(self.ik.iterations))
        return row


class PairedReach:
    def __init__(self, policy, solver, seed, episodes, goals=(), interactive=False, controller=None):
        self.goals, self.interactive = goals or [], interactive
        use_planner = (interactive or bool(self.goals)) if controller is None else controller == "hybrid"
        self.sequence = interactive or len(self.goals) > 1
        self.stop_on_settle = self.sequence or (use_planner and bool(self.goals))
        self.horizon = MAX_GOAL_STEPS if use_planner else (450 if self.sequence else HORIZON)
        self.tolerance_mm = 1. if self.stop_on_settle else .1
        self.samples = 7 if self.stop_on_settle else FINAL_WINDOW
        self.solver = solver
        task = dict(policy.reach_task, tolerance=self.tolerance_mm / 1000, comparison_servo=True)
        policy_env = ReachEnv(**task)
        pin_env = ReachEnv(**dict(task, precision=False, servo_feedback=False))
        solver.align_limits((pin_env, policy_env))
        self.pin = Arm("Seeed IK (XYZ)", pin_env, lambda _: solver.action(pin_env, self.pin.ik))

        def policy_action(obs):
            return policy.predict(obs, deterministic=True)[0]

        hybrid = HybridMotion(policy_env, policy_action, seed) if use_planner else None
        self.policy = Arm("RRT-Connect + PolicyIK" if hybrid else "PolicyIK", policy_env, policy_action, hybrid)
        self.arms = (self.pin, self.policy)
        self.seed, self.episodes = seed, episodes
        self.reset(0)
        if self.interactive and self.goals:
            self.retarget(self.goals[0])

    def reset(self, episode):
        goal = self.goals[0] if self.goals else None
        obs, _ = self.policy.env.reset(seed=self.seed + episode,
                                       options={"goal_xyz": goal} if goal is not None else {})
        if self.interactive:
            obs = self.policy.env.set_goal(self.policy.env.tcp.xpos)
        self.policy.start_goal(obs, self.tolerance_mm)
        obs, _ = self.pin.env.reset(seed=self.seed + episode, options={"goal_xyz": self.policy.env.goal})
        self.pin.start_goal(obs, self.tolerance_mm)
        if self.interactive:
            self.done = self.waiting = True
            self.episode, self.step_number = -1, 0
            if self.policy.hybrid:
                self.policy.hybrid.failure = None
                self.policy.hybrid.hold()
        else:
            self._begin(episode)

    def retarget(self, goal):
        for arm in self.arms:
            arm.start_goal(arm.env.set_goal(goal), self.tolerance_mm)
        self._begin(self.episode + 1)

    def _begin(self, episode):
        self.episode, self.step_number = episode, 0
        self.done = self.waiting = False
        env = self.pin.env
        # Random evaluation targets come with a sampled FK witness. User-entered
        # coordinates need a workspace check before either side starts moving.
        hybrid = self.policy.hybrid
        if hybrid:
            hybrid.begin(env.goal)
            outside = hybrid.failure == "unreachable"
            if hybrid.failure and not outside:
                print(f"RRT-Connect + PolicyIK: {hybrid.failure}", flush=True)
            elif not hybrid.failure:
                print(f"RRT-Connect 已规划 {len(hybrid.path) - 1} 段，接近目标后由 PolicyIK 精调。", flush=True)
        else:
            outside = (self.goals or self.interactive) and workspace_excludes(env, env.goal, env.tolerance)
        if outside:
            for arm in self.arms:
                arm.unreachable = True
            self.done = True
            print(f"目标 {env.goal.tolist()} 超出当前关节限位下的工作空间，两侧保持原位。", flush=True)
            return
        self.pin.ik = self.solver.solve(self.pin.env)
        self.done = all(a.rejected for a in self.arms)

    def step(self):
        if self.done:
            return
        for arm in self.arms:
            arm.step()
        self.step_number += 1
        finished = [a.collision or a.rejected or (self.stop_on_settle and a.held(self.samples)) for a in self.arms]
        self.done = self.step_number >= self.horizon or all(finished)
        if self.done:
            hybrid = self.policy.hybrid
            if hybrid and not hybrid.failure and hybrid.phase != "hold" and not self.policy.collision:
                hybrid.reject("timeout")
            for arm in self.arms:
                row = arm.result(self.samples)
                print(f"goal={self.episode + 1} {arm.name}: {row['status']} "
                      f"TCP={row['final_mm']:.3f} mm contacts={arm.contacts}", flush=True)

    @property
    def blocked(self):
        return self.sequence and any(a.collision for a in self.arms)

    def next_goal(self):
        if self.sequence:
            self.retarget(self.goals[self.episode + 1])
        else:
            self.reset(self.episode + 1)

    def close(self):
        for arm in self.arms:
            arm.env.close()


def evaluate(pair, output):
    rows = []
    for i in range(pair.episodes):
        if i:
            pair.next_goal()
        while not pair.done:
            pair.step()
        rows.append(dict(goal=pair.policy.env.goal.tolist(), steps=pair.step_number,
                         **{a.name: a.result(pair.samples) for a in pair.arms}))
        if pair.blocked:
            break
    if output:
        with output.open("x") as f:
            json.dump(dict(seeed_revision="131dcf2c252802be54903e3f14c3222e16ce4125",
                           tolerance_mm=pair.tolerance_mm, horizon_steps=pair.horizon,
                           required_samples=pair.samples, control_dt=CONTROL_DT,
                           gravity_feedforward=True, model="models/reach.xml",
                           joint_limits_deg=np.rad2deg([pair.pin.env.command_low,
                                                       pair.pin.env.command_high]).tolist(),
                           continuous=pair.sequence, seed=pair.seed, results=rows), f, indent=2)
    for arm in pair.arms:
        print(f"{arm.name}: {sum(r[arm.name]['status'] == 'reached' for r in rows)}/{len(rows)} reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--urdf", type=Path, help="RS URDF (default: pinned Seeed source)")
    parser.add_argument("--seed", type=int, default=91000)
    parser.add_argument("--episodes", type=int, help="number of goals (live default: continue until closed)")
    parser.add_argument("--goal", type=float, nargs=3, action="append", metavar=("X", "Y", "Z"),
                        help="shared target in base-frame meters")
    parser.add_argument("--speed", type=float, default=1, help="simulation time scale (default: real time)")
    parser.add_argument("--video", type=Path, help="record an MP4 instead of opening a window")
    parser.add_argument("--controller", choices=("hybrid", "policy"), help="right arm (typed goals default to hybrid)")
    parser.add_argument("--interactive", action="store_true", help="type sequential absolute XYZ goals in the terminal")
    parser.add_argument("--headless", action="store_true", help="evaluate without a window")
    parser.add_argument("--output", type=Path, help="write a new JSON file in headless mode")
    args = parser.parse_args()
    goals = args.goal or []
    if goals and not np.isfinite(goals).all():
        parser.error("coordinates must be finite")
    if args.interactive and (len(goals) > 1 or args.headless or args.video or args.episodes):
        parser.error("--interactive accepts at most one initial --goal and then reads the terminal")
    if len(goals) > 1 and (args.video or args.episodes):
        parser.error("repeated --goal specifies a complete live or headless sequence")
    if (args.headless and args.video) or (args.output and not args.headless):
        parser.error("use --output with --headless and --video separately")
    if args.output and args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if not os.getenv("POLICYIK_SEEED_ROOT"):
        parser.error("请使用 ./compare-ik.sh 加载固定版本的 Seeed 源码")
    if args.urdf is None:
        args.urdf = Path(os.environ["POLICYIK_SEEED_ROOT"]) / "urdf/RS/urdf/ReBot_Arm_RS.urdf"
    if (args.episodes is not None and args.episodes < 1) or args.seed < 0 or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("episodes and speed must be positive, seed nonnegative")
    for file in (args.weights, args.urdf):
        if not file.is_file():
            parser.error(f"file not found: {file}")
    if args.video and args.video.exists():
        parser.error(f"video already exists: {args.video}")
    try:
        from .seeed_ik import SeeedPositionIK
    except ModuleNotFoundError as exc:
        if exc.name != "pinocchio":
            raise
        parser.error("找不到 Pinocchio，请用 ./compare-ik.sh 启动，或用 PINOCCHIO_SITE 指定安装目录。")
    torch.set_num_threads(1)
    episodes = len(goals) if len(goals) > 1 else args.episodes
    if episodes is None:
        episodes = 3 if args.video else 1 if args.headless else None
    from ompl import util as ou
    ou.RNG.setSeed(max(1, args.seed))
    pair = PairedReach(PPO.load(args.weights, device="cpu"), SeeedPositionIK(args.urdf),
                       args.seed, episodes, goals, args.interactive, args.controller)
    try:
        if args.headless:
            evaluate(pair, args.output)
        elif args.video:
            from .comparison_view import ComparisonView, write_video
            with ComparisonView(pair.pin.env.model) as view:
                write_video(args.video, pair, view, args.speed)
        else:
            from .live_compare import LiveComparison
            viewer = LiveComparison(pair, args.speed)
            try:
                viewer.run()
            finally:
                viewer.close()
    finally:
        pair.close()


if __name__ == "__main__":
    main()
