"""RS model, deterministic policy inference and joint-reference integration."""

import json
from pathlib import Path

import numpy as np
import yaml
# In the workstation's SDK environment, Pinocchio loads the matching C++ runtime.
import reBotArm_control_py
from reBotArm_control_py.dynamics import compute_generalized_gravity
from reBotArm_control_py.kinematics import compute_fk, load_robot_model, pad_q_for_model
import torch

from .servo_io import (APPROACH_TOLERANCE, CONTROL_DT, J2_ZERO_TOLERANCES_DEG, J3_ZERO_TOLERANCES_DEG,
                       ZERO_FEEDBACK_TOLERANCE_DEG, observation, reference_step_limit)


JOINTS = [f"joint{i}" for i in range(1, 7)]
RS_CONFIG = "rebotarm_rs.yaml"


def six(values):
    a = np.asarray(values, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Expected six finite arm joint values")
    return a.copy()


class JointPolicy:
    def __init__(self, actor_path, *, j2_zero_tolerance_deg=ZERO_FEEDBACK_TOLERANCE_DEG,
                 j3_zero_tolerance_deg=ZERO_FEEDBACK_TOLERANCE_DEG):
        if j2_zero_tolerance_deg not in J2_ZERO_TOLERANCES_DEG:
            raise ValueError(f"j2_zero_tolerance_deg must be one of {J2_ZERO_TOLERANCES_DEG}")
        if j3_zero_tolerance_deg not in J3_ZERO_TOLERANCES_DEG:
            raise ValueError(f"j3_zero_tolerance_deg must be one of {J3_ZERO_TOLERANCES_DEG}")
        metadata = {"rs.json": ""}
        self.actor = torch.jit.load(str(actor_path), map_location="cpu", _extra_files=metadata).eval()
        setup = json.loads(metadata["rs.json"])
        self.train_low, self.train_high = six(setup["low"]), six(setup["high"])
        sdk = Path(reBotArm_control_py.__file__).resolve().parents[1]
        cfg = yaml.safe_load((sdk / "config" / RS_CONFIG).read_text())
        self.model = load_robot_model(cfg["urdf_path"])
        self.frame = cfg["end_effector_frame"]
        names = [name for name in self.model.names if name in JOINTS]
        if names != JOINTS or self.frame != "gripper_end" or not self.model.existFrame(self.frame):
            raise ValueError("Unexpected RS arm joint order or TCP frame")
        for index, name in enumerate(JOINTS):
            joint = self.model.joints[self.model.getJointId(name)]
            if (joint.idx_q, joint.idx_v, joint.nq, joint.nv) != (index, index, 1, 1):
                raise ValueError(f"Unexpected RS model coordinates for {name}")
        self.data = self.model.createData()
        tcp_frame = self.model.frames[self.model.getFrameId(self.frame)]
        # Rigid link lengths bound the radius even when all links align.
        self.reach_radius = np.linalg.norm(tcp_frame.placement.translation)
        joint_id = self.model.getJointId(JOINTS[-1])
        while joint_id:
            self.reach_radius += np.linalg.norm(self.model.jointPlacements[joint_id].translation)
            joint_id = self.model.parents[joint_id]
        self.low = np.maximum(self.train_low, self.model.lowerPositionLimit[:6])
        self.high = np.minimum(self.train_high, self.model.upperPositionLimit[:6])
        self.feedback_low = self.low.copy()
        for i, tolerance in ((1, j2_zero_tolerance_deg), (2, j3_zero_tolerance_deg)):
            if self.low[i] == 0:
                self.feedback_low[i] -= np.deg2rad(tolerance)
        for pose in setup["fk_checks"]:
            p, r, _ = self.fk(six(pose["q"]))
            if max(np.abs(p - pose["xyz"]).max(), np.abs(r - pose["rotation"]).max()) > 1e-5:
                raise ValueError("SDK TCP frame disagrees with the training model")
        # Warm TorchScript before the callback enters the owner's loop.
        with torch.inference_mode():
            for _ in range(3):
                self.actor(torch.zeros(1, 44))

    def fk(self, q):
        return compute_fk(self.model, pad_q_for_model(self.model, q, 6), self.frame)

    def feedback_violations(self, q):
        q = six(q)
        return (q < self.feedback_low) | (q > self.high)

    def check_feedback_limits(self, q):
        bad = self.feedback_violations(q)
        if bad.any():
            joints = ", ".join(
                f"{JOINTS[i]} measured {np.rad2deg(q[i]):.5f} deg "
                f"(allowed {np.rad2deg(self.feedback_low[i]):.5f} to {np.rad2deg(self.high[i]):.5f} deg)"
                for i in np.flatnonzero(bad))
            raise ValueError(f"Outside RS feedback limits: {joints}")

    def reset(self, reference):
        self.check_feedback_limits(reference)
        self.reference = np.clip(reference, self.low, self.high)
        self.reset_history()

    def reset_history(self):
        self.previous_velocity = np.zeros(6)
        self.last_action = np.zeros(6)
        self.best = np.inf

    def advance(self, goal, q, velocity, position, rotation, interval, speed):
        error = np.linalg.norm(goal - position)
        self.best = min(self.best, error)
        obs = observation(q, velocity, self.train_low, self.train_high, goal, position,
                          rotation, error, self.best, APPROACH_TOLERANCE, self.reference,
                          self.last_action, self.previous_velocity)
        with torch.inference_mode():
            action = six(self.actor(torch.from_numpy(obs[None])).numpy()[0])
        cap = reference_step_limit(error)
        bound = speed * min(CONTROL_DT, interval)
        delta = np.clip(cap * np.clip(action, -1, 1), -bound, bound)
        target = np.clip(self.reference + delta, self.low, self.high)
        self.last_action = (target - self.reference) / cap
        self.reference = target
        self.previous_velocity = velocity.copy()

    def gravity(self, q):
        padded = pad_q_for_model(self.model, q, 6)
        gravity = six(compute_generalized_gravity(self.model, padded, self.data)[:6])
        if np.any(np.abs(gravity) > self.model.effortLimit[:6]):
            raise ValueError("Gravity feedforward exceeds the RS URDF torque limit")
        return gravity
