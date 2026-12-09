"""B601-RS rectangle tracking preset from the calibrated PolicyIK controller."""

import numpy as np
import yaml

from .hardware_config import JOINTS


KI = np.array([200., 380., 340., 90., 28., 22.])
I_LIMIT = np.array([1.2, 1.5, 1.5, .5, .3, .4])


def _load_joint_rows(path):
    calibration = yaml.safe_load(path.read_text())
    if not isinstance(calibration, dict) or calibration.get("model", "rs") not in ("rs", "rebot_rs"):
        raise ValueError(f"Expected an RS dynamics calibration in {path}")
    rows = calibration.get("joints")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a list of joint dynamics entries in {path}")
    if [row.get("name") for row in rows] != JOINTS:
        raise ValueError(f"Expected six dynamics entries in J1–J6 order in {path}")
    return rows


def resolve_tracking_mode(path, requested):
    rows = _load_joint_rows(path)
    if requested == "full_dynamic":
        return requested
    if not any("torque_offset_nm" in r or "torque_ripple" in r for r in rows) and requested == "auto":
        return "full_dynamic"
    for row in rows:
        ripple = row.get("torque_ripple")
        if ("torque_offset_nm" not in row or not isinstance(ripple, dict)
                or not {"harmonic_order", "cos_nm", "sin_nm"} <= ripple.keys()):
            raise ValueError(f"Incomplete offset/ripple parameters for {row['name']} in {path}")
    return "full_dynamic_ripple"


class RSTracking:
    def __init__(self, compensator, calibration, mode):
        self.compensator = compensator
        self.unit_terms = None
        if mode == "full_dynamic_ripple":
            rows = _load_joint_rows(calibration)
            ripple = [r["torque_ripple"] for r in rows]
            self.unit_terms = np.array([
                [row["torque_offset_nm"] for row in rows],
                [r["harmonic_order"] for r in ripple],
                [r["cos_nm"] for r in ripple],
                [r["sin_nm"] for r in ripple],
            ])
            if not np.isfinite(self.unit_terms).all():
                raise ValueError("Invalid RS motor calibration")
        self.integral = np.zeros(6)

    def update_integral(self, q, reference, velocity, elapsed):
        dt = np.clip(elapsed, 0., .05)
        gate = np.clip(np.abs(velocity) / .005, 0., 1.)
        error = reference - q
        residual = np.sign(error) * np.maximum(np.abs(error) - .00035, 0.)
        self.integral *= np.exp(-dt * (1. - gate))
        self.integral += KI * gate * residual * dt
        np.clip(self.integral, -I_LIMIT, I_LIMIT, out=self.integral)

    def torque(self, q, reference, velocity, acceleration):
        tau = self.compensator.compute(q, reference, velocity, acceleration)
        if self.unit_terms is not None:
            offset, order, cosine, sine = self.unit_terms
            phase = order * reference
            tau += offset + cosine * np.cos(phase) + sine * np.sin(phase)
        return tau + self.integral
