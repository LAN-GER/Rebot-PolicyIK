"""Observation and action conventions for local 6D PolicyIK."""

import numpy as np

from .servo_io import CONTROL_DT

FINE_RESPONSE_TIME = .30
DM_POSE_RESPONSE_TIME = .60
POSE_FORMAT = "policyik-pose-v1"
POSE_INPUTS = 60
POSE_STEP = .003125  # radians per normalized action at 30 Hz
POSE_SCALE = .004  # metres, after weighting the base-frame rotation vector


def pose_observation(jacobian, error, velocity, last_action):
    """Express the task in orthogonal axes. No inverse or joint step is computed here."""
    u, values, vt = np.linalg.svd(jacobian, full_matrices=False)
    return np.concatenate((values, u.T @ error / POSE_SCALE, vt.ravel(),
                           velocity * (CONTROL_DT / POSE_STEP), last_action)).astype(np.float32)
