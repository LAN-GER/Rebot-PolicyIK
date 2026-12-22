"""Rigid-body feedforward for the six identified B601 joints, in N·m."""

from pathlib import Path

import pinocchio as pin

from .hardware_config import JOINTS
from .servo_io import six


class CalibratedDynamics:
    def __init__(self, urdf_path):
        self.urdf_path = Path(urdf_path).resolve()
        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        if self.model.nq != 6 or self.model.nv != 6 or list(self.model.names)[1:] != JOINTS:
            raise ValueError("Gravity URDF must have six scalar joints in J1–J6 order")
        self.data = self.model.createData()

    def gravity(self, q):
        return pin.computeGeneralizedGravity(self.model, self.data, six(q)).copy()

    def compute(self, q_meas, q_ref, dq_ref, ddq_ref):
        """Use reference inertia and velocity terms, with gravity at the supplied posture."""
        ref = six(q_ref)
        tau = pin.rnea(self.model, self.data, ref, six(dq_ref), six(ddq_ref)).copy()
        # Both arms pass the same reference for gravity during smooth tracking.
        if q_meas is q_ref:
            return tau
        # Pinocchio reuses Data buffers. Save g(ref) before evaluating g(measured).
        g_ref = pin.computeGeneralizedGravity(self.model, self.data, ref).copy()
        return self.gravity(q_meas) + (tau - g_ref)
