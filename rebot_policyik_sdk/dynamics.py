"""Rigid-body feedforward for the six identified B601 joints, in N·m."""

from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from .hardware_config import JOINTS
from .servo_io import six


_ZERO = np.zeros(6)


def identification_digest(root, ext):
    # The exporter's digest covers the chain and fit, excluding the digest itself.
    digest = ext.attrib.pop("sha256")
    try:
        xml = ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)
    finally:
        ext.set("sha256", digest)
    return sha256(xml.encode()).hexdigest()


def checked_identification(root):
    """Verify the RS export before using it or editing its ripple parameters."""
    nodes = root.findall("rebot_identification")
    if not nodes:
        return None
    ext = nodes[0]
    if (len(nodes) != 1 or ext.get("model") != "rs" or ext.get("version") != "1"
            or ext.get("kind") != "fused" or ext.get("joints") != " ".join(JOINTS)):
        raise ValueError("Expected one six-axis RS v1 fused identification")
    digest = ext.get("sha256")
    if not digest or digest != identification_digest(root, ext):
        raise ValueError("RS identification checksum mismatch")
    return ext


def _load_fused(model, ext):
    def vector(name, size, dtype=float):
        values = np.array((ext.findtext(name) or "").split(), dtype=dtype)
        if len(ext.findall(name)) != 1 or values.size != size or not np.isfinite(values).all():
            raise ValueError(f"Invalid RS identification field: {name}")
        return values

    idx = vector("static_idx_g", 10, int)
    frame = ext.get("static_frame")
    if frame not in (None, "step"):
        raise ValueError("Unexpected RS static frame")
    # Exact quarter turns in the STEP wrist make columns 19/14 and 23/17
    # equivalent. Compare labels only, keeping each fitted weight with its pivot.
    equivalent = {19: 14, 23: 17} if frame == "step" else {}
    if sorted(equivalent.get(i, i) for i in idx) != [5, 6, 9, 10, 13, 14, 17, 18, 21, 22]:
        raise ValueError("Unexpected RS gravity columns")
    weights = vector("static_pi_g", 10)
    bias = vector("static_offset", 6)
    flag = ext.get("static_has_offset")
    if (flag not in ("true", "false") or (flag == "false" and bias.any())
            or np.any(np.abs(bias) > model.effortLimit)):
        raise ValueError("Invalid RS gravity offset")

    # The fitted inertias already include the rotor contribution. The plain
    # URDF inertials are a separate approximation for generic URDF tools.
    for i, params in enumerate(vector("pi_phys", 60).reshape(6, 10), 1):
        if params[0] <= 0:
            raise ValueError(f"Invalid identified mass at J{i}")
        inertia = pin.Inertia.FromDynamicParameters(params)
        moments = np.linalg.eigvalsh(inertia.inertia)
        if moments[0] <= 0 or moments[2] > moments[0] + moments[1] + 1e-12:
            raise ValueError(f"Invalid identified inertia at J{i}")
        model.inertias[i] = inertia
    model.armature = _ZERO.copy()
    for field, attr in (("fc", "friction"), ("fv", "damping")):
        values = vector(field, 6)
        if np.any(values < 0) or not np.allclose(values, getattr(model, attr), atol=5.1e-7, rtol=0):
            raise ValueError(f"Inconsistent RS {field}")
        setattr(model, attr, values)
    # Hopcan has four static columns per link, Pinocchio has ten dynamic ones.
    return 10 * (idx // 4) + idx % 4, weights, bias


class CalibratedDynamics:
    def __init__(self, urdf_path):
        self.urdf_path = Path(urdf_path).resolve()
        xml = self.urdf_path.read_text(encoding="utf-8")
        ext = checked_identification(ET.fromstring(xml))
        self.model = pin.buildModelFromXML(xml)
        if self.model.nq != 6 or self.model.nv != 6 or list(self.model.names)[1:] != JOINTS:
            raise ValueError("Gravity URDF must have six scalar joints in J1–J6 order")
        self.static_fit = _load_fused(self.model, ext) if ext is not None else None
        self.data = self.model.createData()

    def gravity(self, q):
        q = six(q)
        if self.static_fit is None:
            return pin.computeGeneralizedGravity(self.model, self.data, q).copy()
        columns, weights, bias = self.static_fit
        regressor = pin.computeJointTorqueRegressor(self.model, self.data, q, _ZERO, _ZERO)
        return regressor[:, columns] @ weights + bias

    def compute(self, q_meas, q_ref, dq_ref, ddq_ref):
        """Use reference inertia and velocity terms, with gravity at the supplied posture."""
        ref = six(q_ref)
        tau = pin.rnea(self.model, self.data, ref, six(dq_ref), six(ddq_ref)).copy()
        # Both arms pass the same reference for gravity during smooth tracking.
        if self.static_fit is None and q_meas is q_ref:
            return tau
        # Pinocchio reuses Data buffers. Save g(ref) before evaluating g(measured).
        g_ref = pin.computeGeneralizedGravity(self.model, self.data, ref).copy()
        return self.gravity(q_meas) + (tau - g_ref)
