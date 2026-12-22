"""Shared training and Seeed conventions. Positions are radians and base-frame metres."""

import numpy as np


CONTROL_DT = 1 / 30
FINE_SPEED_DEG_S = 5.
APPROACH_TOLERANCE = 0.01
FIRST_TRIAL_SPEED = 0.05  # rad/s per joint
# Lower-stop feedback tolerances, independent of commanded joint limits.
ZERO_FEEDBACK_TOLERANCE_DEG = 0.05
DEFAULT_J2_ZERO_DEG = 0.2
DEFAULT_J3_ZERO_DEG = 2.0
J2_ZERO_TOLERANCES_DEG = (ZERO_FEEDBACK_TOLERANCE_DEG, 0.10, 0.125, DEFAULT_J2_ZERO_DEG)
J3_ZERO_TOLERANCES_DEG = (ZERO_FEEDBACK_TOLERANCE_DEG, 0.10, 0.125, DEFAULT_J3_ZERO_DEG)


def six(values):
    a = np.asarray(values, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all():
        raise ValueError("Expected six finite arm joint values")
    return a.copy()


def add_zero_tolerance_arguments(parser):
    for joint, default, choices in ((2, DEFAULT_J2_ZERO_DEG, J2_ZERO_TOLERANCES_DEG),
                                    (3, DEFAULT_J3_ZERO_DEG, J3_ZERO_TOLERANCES_DEG)):
        parser.add_argument(f"--j{joint}-zero-tolerance-deg", type=float, choices=choices,
                            default=default,
                            help=f"RS J{joint} 零位反馈容差 / Zero feedback tolerance (°, %(default)g). 核对零位标记 / Check zero marks.")


def reference_step_limit(error_m):
    """Largest reference increment per axis and 30 Hz step, in radians."""
    return 0.0625 * (0.05 + 0.95 * np.clip((error_m - 0.001) / 0.049, 0, 1))


def observation(q, velocity, low, high, goal, position, rotation, error, best,
                history_scale, reference, last_action, previous_velocity=None):
    delta = goal - position
    local = rotation.T @ delta
    history = np.array([best, error - best]) / history_scale
    fields = [
        2 * (q - low) / (high - low) - 1, velocity / 4,
        goal, delta, np.clip(local / 0.01, -1, 1), np.clip(local / 0.0005, -1, 1),
        np.clip(history, 0, 50) / 50, reference - q, last_action,
    ]
    if previous_velocity is not None:
        fields.append(previous_velocity / 4)
    return np.concatenate(fields).astype(np.float32)
