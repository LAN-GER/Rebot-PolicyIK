"""Encoder angles to base-frame position and roll, pitch, yaw."""

from functools import lru_cache

import numpy as np
import pinocchio as pin

from .hardware_config import load_config


@lru_cache(maxsize=1)
def _default_model():
    config = load_config()
    return pin.buildModelFromUrdf(str(config.urdf)), config.frame


def joint_to_pose(q, frame_name=None):
    model, default_frame = _default_model()
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or not 6 <= q.size <= model.nq or not np.isfinite(q).all():
        raise ValueError("Expected six arm angles, optionally followed by passive gripper joints")
    name = default_frame if frame_name is None else frame_name
    if not model.existFrame(name):
        raise ValueError(f"Unknown RS frame: {name}")
    padded = np.zeros(model.nq)
    padded[:q.size] = q
    data = model.createData()
    pin.framesForwardKinematics(model, data, padded)
    pose = data.oMf[model.getFrameId(name)]
    return pose.translation.copy(), pin.rpy.matrixToRpy(pose.rotation)
