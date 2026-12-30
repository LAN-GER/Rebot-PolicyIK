"""Goal-conditioned, position-only PolicyIK task for the MuJoCo B601."""

from collections import deque
from copy import copy
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .servo_io import APPROACH_TOLERANCE, CONTROL_DT, observation, reference_step_limit


MODELS = Path(__file__).resolve().parents[1] / "models"
DEFAULT_START_DEG = (0, 80, 75, 0, 0, 0)
# Training workspace in joint space, centered on the nominal posture.
GOAL_SPREAD_DEG = (32, 18, 20, 12, 20, 10)
CONTROL_SUBSTEPS = 10
FINAL_WINDOW = 30
HORIZON = 120
GRIPPER_OPENING = 0.02


def bundled_checkpoint(arm):
    return MODELS / arm / {"rs": "b601_rs_ppo.zip", "dm": "b601_dm_ppo.zip"}[arm]


def scene_path(arm):
    return MODELS / arm / {"rs": "reach.xml", "dm": "dm_reach.xml"}[arm]


def require_display():
    import glfw
    import warnings

    # A missing graphical display is reported once by the operator command.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=glfw.GLFWError,
                                message=r".*(DISPLAY environment variable is missing|Failed to open display)")
        available = glfw.init()
    if not available:
        raise RuntimeError("MuJoCo 无法打开窗口，请在图形桌面运行 / Run in a graphical session. 无窗口训练 / Headless training: --tensorboard")


@lru_cache(maxsize=2)
def _model(arm="rs"):
    # Only MjData (including the goal marker) changes between environments.
    if arm not in ("rs", "dm"):
        raise ValueError(f"Unknown B601 arm: {arm}")
    return mujoco.MjModel.from_xml_path(str(scene_path(arm)))


def _vector(value, size, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return value.copy()


class ReachEnv(gym.Env):
    """start_deg uses J1..J6 in degrees. goal_xyz is in base-frame meters."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, start_deg=None, goal_xyz=None, tolerance=0.01,
                 render_mode=None, capture_qpos=False, precision=False, servo_feedback=False,
                 comparison_servo=False, arm="rs"):
        super().__init__()
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("tolerance must be a positive distance in meters")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or 'human'")
        self.render_mode = render_mode
        self.capture_qpos = capture_qpos
        self.viewer = None
        self.window_closed = False
        self.arm = arm
        self.nominal_deg = DEFAULT_START_DEG if arm == "rs" else (0, -80, -75, 0, 0, 0)
        self.model = copy(_model(arm)) if comparison_servo else _model(arm)
        self.data = mujoco.MjData(self.model)
        self.tcp = self.data.site("tcp")
        self.marker = self.model.body("goal").mocapid[0]
        joints = [self.model.joint(f"joint{i}") for i in range(1, 7)]
        self.q_idx = np.array([j.qposadr[0] for j in joints])
        self.v_idx = np.array([j.dofadr[0] for j in joints])
        self.servos = [self.model.actuator(f"joint{i}_servo").id for i in range(1, 7)]
        self.gravity_data = mujoco.MjData(self.model) if comparison_servo else None
        if comparison_servo:
            # The effective ctrl includes tau_gravity / kp. Joint reference limits
            # and the actuator's physical force limits still apply.
            self.model.actuator_ctrllimited[self.servos] = False
        physical_low, physical_high = np.array([j.range for j in joints]).T
        # The bundled RS PPO actor was trained with these observation scales.
        if arm == "rs":
            self.low = np.deg2rad([-145, 0, 0, -80, -90, -90])
            self.high = np.deg2rad([145, 170, 200, 90, 90, 90])
        else:
            self.low, self.high = physical_low, physical_high
        self.command_low = np.maximum(self.low, physical_low)
        self.command_high = np.minimum(self.high, physical_high)
        self.start = self._start(self.nominal_deg if start_deg is None else start_deg)
        self.fixed_goal = None if goal_xyz is None else _vector(goal_xyz, 3, "goal_xyz")
        self.tolerance = tolerance
        self.precision = precision
        self.servo_feedback = servo_feedback
        if servo_feedback and not precision:
            raise ValueError("servo_feedback requires precision observations")
        self.previous_velocity = np.zeros(6)
        self.action_space = spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (44 if servo_feedback else 38,), dtype=np.float32)
        self.last_action = np.zeros(6)
        self.tail = deque(maxlen=FINAL_WINDOW)

    def _start(self, degrees):
        q = np.deg2rad(_vector(degrees, 6, "start_deg"))
        if np.any(q < self.command_low - 1e-9) or np.any(q > self.command_high + 1e-9):
            raise ValueError("start_deg exceeds the selected arm joint limits")
        return np.clip(q, self.command_low, self.command_high)

    def _sample_goal(self):
        # FK is used solely at reset. Discard the sampled joint solution.
        for _ in range(100):
            degrees = self.nominal_deg + self.np_random.uniform(-1, 1, 6) * GOAL_SPREAD_DEG
            q = np.deg2rad(degrees)
            if np.any(q < self.command_low) or np.any(q > self.command_high):
                continue
            self.data.qpos[self.q_idx] = q
            mujoco.mj_forward(self.model, self.data)
            if self.data.ncon == 0 and self.tcp.xpos[2] > 0.05:
                return self.tcp.xpos.copy()
        raise RuntimeError("Could not sample a contact-free target")

    def reset_gripper(self):
        if self.arm == "rs":
            for name in ("joint7", "joint_left", "joint_right"):
                self.data.joint(name).qpos[0] = GRIPPER_OPENING
            self.data.actuator("joint7_servo").ctrl[0] = GRIPPER_OPENING
            self.data.joint("pinion_joint").qpos[0] = self.model.equality("rack_pinion").data[1] * GRIPPER_OPENING
        else:
            self.data.joint("finger_left").qpos[0] = GRIPPER_OPENING
            self.data.joint("finger_right").qpos[0] = -GRIPPER_OPENING
            self.data.actuator("finger_servo").ctrl[0] = GRIPPER_OPENING

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        start = self._start(options["start_deg"]) if "start_deg" in options else self.start
        goal = options.get("goal_xyz", self.fixed_goal)
        mujoco.mj_resetData(self.model, self.data)
        self.reset_gripper()
        if goal is None:
            goal = self._sample_goal()
        self.data.qpos[self.q_idx] = start
        self.reference = start.copy()
        self.data.ctrl[self.servos] = self.reference
        obs = self.set_goal(goal)
        if self.data.ncon:
            raise ValueError("start_deg places the arm in contact with itself or the floor")
        return obs, self._info()

    def set_goal(self, goal_xyz):
        """Retarget the live arm without resetting its joints, velocities or servo references."""
        self.goal = _vector(goal_xyz, 3, "goal_xyz")
        self.data.mocap_pos[self.marker] = self.goal
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.previous_velocity.fill(0)
        self.last_action.fill(0)
        self.tail.clear()
        self.error = float(np.linalg.norm(self.goal - self.tcp.xpos))
        self.best = self.error
        return self._obs()

    def _obs(self):
        return observation(self.data.qpos[self.q_idx], self.data.qvel[self.v_idx],
                           self.low, self.high, self.goal, self.tcp.xpos,
                           self.tcp.xmat.reshape(3, 3), self.error, self.best,
                           APPROACH_TOLERANCE if self.precision else self.tolerance,
                           self.reference, self.last_action,
                           self.previous_velocity if self.servo_feedback else None)

    def _info(self):
        return {"distance_m": self.error, "tcp_xyz": self.tcp.xpos.copy(),
                "goal_xyz": self.goal.copy(), "collision": bool(self.data.ncon)}

    def advance_reference(self, data, reference, check=None):
        """One gravity-compensated control tick, also used for simulation lookahead."""
        self.gravity_data.qpos[:] = data.qpos
        mujoco.mj_forward(self.model, self.gravity_data)
        data.ctrl[self.servos] = reference + (self.gravity_data.qfrc_bias[self.v_idx]
                                               / self.model.actuator_gainprm[self.servos, 0])
        for _ in range(CONTROL_SUBSTEPS):
            mujoco.mj_step(self.model, data)
            mujoco.mj_forward(self.model, data)
            if data.ncon or (check is not None and not check(data)):
                return False
        return True

    def step(self, action):
        action = np.clip(_vector(action, 6, "action"), -1, 1)
        # Retain the previous command, including the offset needed under gravity.
        cap = reference_step_limit(self.error)
        if self.servo_feedback:
            # The actor has already mapped observations to bounded reference increments.
            self.previous_velocity[:] = self.data.qvel[self.v_idx]
        elif self.precision:
            # Begin braking 75 mm out. Keep integrating references under load.
            fine_gain = 0.015 + 0.985 * min(self.error / 0.075, 1.0)
            dt = self.model.opt.timestep * CONTROL_SUBSTEPS
            increment = 0.0625 * fine_gain * action - 1.2 * dt * self.data.qvel[self.v_idx]
            action = np.clip(increment / cap, -1, 1)
        self.reference = np.clip(self.reference + cap * action, self.command_low, self.command_high)
        if self.gravity_data is None:
            self.data.ctrl[self.servos] = self.reference
            mujoco.mj_step(self.model, self.data, nstep=CONTROL_SUBSTEPS)
            mujoco.mj_forward(self.model, self.data)
        else:
            self.advance_reference(self.data, self.reference)
        previous_error = self.error
        progress_scale = APPROACH_TOLERANCE if self.precision else self.tolerance
        previous = previous_error / progress_scale
        self.error = float(np.linalg.norm(self.goal - self.tcp.xpos))
        rho, best = self.error / progress_scale, self.best / progress_scale
        self.tail.append(self.error)
        self.steps += 1

        tracking = (1 - np.tanh(self.error / 0.20)) + (1 - np.tanh(self.error / 0.05))
        shaping = min(previous, 50) - 0.99 * min(rho, 50)
        improvement = max(0.0, (np.tanh(2 * (1 - rho)) - np.tanh(2 * (1 - best))) / 2)
        backslide = min(3.0, max(0.0, rho - best))
        motion = 0.01 * np.mean((action - self.last_action) ** 2)
        motion += 0.001 * np.mean(self.data.qvel[self.v_idx] ** 2)
        collision = bool(self.data.ncon)
        reward = (tracking + shaping + 26.831 * improvement + float(self.error <= self.tolerance)
                  - 0.2 * backslide - motion - 10.0 * collision)
        if self.precision:
            reward += 2 / (1 + (self.error / self.tolerance) ** 2)
            if previous_error <= APPROACH_TOLERANCE < self.error:
                reward -= 2.0
        self.best = min(self.best, self.error)
        self.last_action = action
        timeout = self.steps >= HORIZON and not collision
        info = self._info()
        if self.capture_qpos:
            # SB3 auto-resets on termination. Keep the pose paired with this step's goal.
            info["render_qpos"] = self.data.qpos.copy()
        if collision or timeout:
            info["final_mean_m"] = float(np.mean(self.tail))
            info["final_max_m"] = max(self.tail)
            score = info["final_max_m"] if self.precision else info["final_mean_m"]
            info["is_success"] = bool(timeout and score <= self.tolerance)
        return self._obs(), float(reward), collision, timeout, info

    def render(self):
        if self.render_mode == "human":
            self.show_frame()

    def show_frame(self, training_step=None):
        """Draw the current state. A closed training window requests an orderly stop."""
        import glfw
        from gymnasium.envs.mujoco import MujocoRenderer

        if self.window_closed:
            return False
        if self.viewer is None:
            require_display()
            camera = dict(lookat=np.array([0.26, 0, 0.28]), distance=1.45,
                          azimuth=125, elevation=-22)
            self.viewer = MujocoRenderer(self.model, self.data, default_cam_config=camera,
                                         width=960, height=640)
        window_viewer = self.viewer.viewer
        if window_viewer is not None and glfw.window_should_close(window_viewer.window):
            self.window_closed = True
            self.close()
            return False
        self.viewer.render("human")
        if training_step is not None:
            title = f"B601-RS | PPO step {training_step:,} | TCP error {1000 * self.error:.1f} mm"
            glfw.set_window_title(self.viewer.viewer.window, title)
        return True

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
