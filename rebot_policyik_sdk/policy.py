"""B601 model, deterministic policy inference and joint-reference integration."""

import numpy as np
import pinocchio as pin
import torch

from .weights import load_actor
from .hardware_config import JOINTS, load_config
from .motion_planner import ROTATION_WEIGHT
from .pose_io import POSE_FORMAT, POSE_INPUTS, POSE_SCALE, POSE_STEP, pose_observation
from .servo_io import (APPROACH_TOLERANCE, CONTROL_DT, J2_ZERO_TOLERANCES_DEG, J3_ZERO_TOLERANCES_DEG,
                       DEFAULT_J2_ZERO_DEG, DEFAULT_J3_ZERO_DEG, observation, reference_step_limit)


def six(values):
    a = np.asarray(values, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Expected six finite arm joint values")
    return a.copy()


class JointPolicy:
    def __init__(self, actor_path, *, config=None, pose_actor_path=None, j2_zero_tolerance_deg=DEFAULT_J2_ZERO_DEG,
                 j3_zero_tolerance_deg=DEFAULT_J3_ZERO_DEG, use_gravity_feedforward=True):
        if j2_zero_tolerance_deg not in J2_ZERO_TOLERANCES_DEG:
            raise ValueError(f"j2_zero_tolerance_deg must be one of {J2_ZERO_TOLERANCES_DEG}")
        if j3_zero_tolerance_deg not in J3_ZERO_TOLERANCES_DEG:
            raise ValueError(f"j3_zero_tolerance_deg must be one of {J3_ZERO_TOLERANCES_DEG}")
        config = load_config() if config is None else config
        self.config = config
        self.actor, setup = load_actor(actor_path, config.arm)
        pose_path = config.pose_actor if pose_actor_path is None else pose_actor_path
        self.pose_actor, pose_setup = load_actor(pose_path, config.arm)
        expected = dict(format=POSE_FORMAT, arm=config.arm, inputs=POSE_INPUTS, outputs=6,
                        rotation_weight=ROTATION_WEIGHT, pose_step=POSE_STEP, pose_scale=POSE_SCALE)
        if any(pose_setup.get(k) != v for k, v in expected.items()):
            raise ValueError("Incompatible 6D PolicyIK pose actor metadata")
        # Warm up TorchScript JIT outside the 200–250 Hz servo thread so first blend/fine inference never stalls.
        with torch.inference_mode():
            self.pose_actor(torch.zeros(1, POSE_INPUTS, dtype=torch.float32))
        self.train_low, self.train_high = six(setup["low"]), six(setup["high"])
        self.model = pin.buildModelFromUrdf(str(config.urdf))
        self.frame = config.frame
        names = [name for name in self.model.names if name in JOINTS]
        expected_frame = "end_link" if config.arm == "dm" else "gripper_end"
        if names != JOINTS or self.frame != expected_frame or not self.model.existFrame(self.frame):
            raise ValueError("Unexpected arm joint order or TCP frame")
        for index, name in enumerate(JOINTS):
            joint = self.model.joints[self.model.getJointId(name)]
            if (joint.idx_q, joint.idx_v, joint.nq, joint.nv) != (index, index, 1, 1):
                raise ValueError(f"Unexpected model coordinates for {name}")
        self.data = self.model.createData()
        self.feedforward = None
        self.tracking = None
        self.urdf_ripple = None
        self.use_gravity_feedforward = use_gravity_feedforward
        if use_gravity_feedforward:
            try:
                from rebot_dynamics_id import FeedforwardCompensator
            except ModuleNotFoundError as exc:
                if exc.name != "rebot_dynamics_id":
                    raise
                raise ImportError("Calibrated dynamics feedforward requires rebot-dynamics-id") from exc

            if config.rs_tracking:
                from .rs_tracking import RSTracking
                self.feedforward = FeedforwardCompensator(mode="urdf_rnea", urdf_path=config.gravity_urdf)
                self.tracking = RSTracking(self.feedforward, config.gravity_urdf, config.rs_tracking,
                                           friction_scale=config.friction_scale,
                                           ki_scale=config.ki_scale, ripple_scale=config.ripple_scale)
            else:
                from .rs_tracking import load_urdf_ripple
                self.feedforward = FeedforwardCompensator(mode="urdf_rnea", urdf_path=config.gravity_urdf)
                self.urdf_ripple = load_urdf_ripple(config.gravity_urdf, ripple_scale=config.ripple_scale)
            model = self.feedforward.model
            if model.nq != 6 or list(model.names)[1:] != JOINTS:
                raise ValueError("Gravity URDF must have six scalar joints in J1–J6 order")
            # Both built-in arms use the same joint names but have opposing axis signs.
            axes = pin.computeJointJacobians(model, self.feedforward.data, pin.neutral(model))
            sdk_axes = pin.computeJointJacobians(self.model, self.data, pin.neutral(self.model))
            if not np.allclose(axes, sdk_axes[:, :6], atol=1e-6):
                raise ValueError("Gravity URDF joint axes do not match the configured arm")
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
        self.feedback_high = self.high.copy()
        for i, tolerance in ((1, j2_zero_tolerance_deg), (2, j3_zero_tolerance_deg)):
            if self.low[i] == 0:
                self.feedback_low[i] -= np.deg2rad(tolerance)
        for i, tolerance in ((1, config.j2_positive_zero_tolerance_deg), (2, config.j3_positive_zero_tolerance_deg)):
            if self.high[i] == 0:
                self.feedback_high[i] += np.deg2rad(tolerance)
        for pose in setup["fk_checks"]:
            p, r, _ = self.fk(six(pose["q"]))
            if max(np.abs(p - pose["xyz"]).max(), np.abs(r - pose["rotation"]).max()) > 1e-5:
                raise ValueError("SDK TCP frame disagrees with the training model")
        # Warm TorchScript before the callback enters the owner's loop.
        with torch.inference_mode():
            for _ in range(3):
                self.actor(torch.zeros(1, 44))
                probe = self.pose_actor(torch.zeros(1, POSE_INPUTS))
                if probe.shape != (1, 6) or not torch.isfinite(probe).all():
                    raise ValueError("Invalid 6D PolicyIK pose actor output")

    def fk(self, q):
        data = self.model.createData()
        pin.framesForwardKinematics(self.model, data, self.model_q(q))
        pose = data.oMf[self.model.getFrameId(self.frame)]
        return pose.translation.copy(), pose.rotation.copy(), pose.homogeneous.copy()

    def model_q(self, q):
        # Passive gripper joints use the zero configuration of the URDF.
        padded = np.zeros(self.model.nq)
        padded[:6] = q
        return padded

    def feedback_violations(self, q):
        q = six(q)
        return (q < self.feedback_low) | (q > self.feedback_high)

    def check_feedback_limits(self, q):
        bad = self.feedback_violations(q)
        if bad.any():
            joints = ", ".join(
                f"{JOINTS[i]} measured {np.rad2deg(q[i]):.5f} deg "
                f"(allowed {np.rad2deg(self.feedback_low[i]):.5f} to {np.rad2deg(self.feedback_high[i]):.5f} deg)"
                for i in np.flatnonzero(bad))
            raise ValueError(f"Outside {self.config.arm.upper()} feedback limits: {joints}")

    def reset(self, reference):
        self.check_feedback_limits(reference)
        self.reference = np.clip(reference, self.low, self.high)
        self.reset_history()

    def reset_history(self):
        self.previous_velocity = np.zeros(6)
        self.last_action = np.zeros(6)
        self.best = np.inf

    def pose_step(self, jacobian, error, velocity):
        """Return a six-axis PPO proposal. Only the guarded motion loop may commit it."""
        obs = pose_observation(jacobian, error, velocity, self.last_action)
        if not np.isfinite(obs).all():
            raise ValueError("Invalid 6D PolicyIK observation")
        with torch.inference_mode():
            action = six(self.pose_actor(torch.from_numpy(obs[None])).numpy()[0])
        return POSE_STEP * action / max(1., np.max(np.abs(action)))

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

    def tracking_torque(self, q, reference, velocity, acceleration, *, ripple_q=None):
        tau = six(self.tracking.torque(q, reference, velocity, acceleration, ripple_q=ripple_q))
        limits = self.model.effortLimit[:6]
        return np.clip(tau, -limits, limits)

    def dynamic_torque(self, q, reference, velocity, acceleration):
        """Full URDF RNEA (gravity + Coriolis + link inertia) feedforward torque (N·m)."""
        if not self.use_gravity_feedforward or self.feedforward is None:
            return np.zeros(6)
        tau = six(self.feedforward.compute(six(q), six(reference), six(velocity), six(acceleration)))
        limits = self.model.effortLimit[:6]
        return np.clip(tau, -limits, limits)

    def urdf_ripple_torque(self, q_rotor):
        if self.urdf_ripple is None:
            return np.zeros(6)
        return six(self.urdf_ripple.torque(six(q_rotor)))

    def urdf_friction_torque(self, velocity, *, acceleration=None, stribeck_boost=None):
        if self.feedforward is None:
            return np.zeros(6)
        from .rs_tracking import urdf_friction_torque
        return urdf_friction_torque(self.feedforward.model, six(velocity), self.config.friction_scale,
                                    acceleration=acceleration, stribeck_boost=stribeck_boost)

    def gravity(self, q):
        if not self.use_gravity_feedforward:
            return np.zeros(6)
        q = six(q)
        gravity = six(self.feedforward.compute(q_meas=q))
        if np.any(np.abs(gravity) > self.model.effortLimit[:6]):
            raise ValueError("Gravity feedforward exceeds the URDF torque limit")
        return gravity
