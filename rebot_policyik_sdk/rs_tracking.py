"""B601-RS tracking feedforward and shared URDF friction / cogging ripple loaders."""

import xml.etree.ElementTree as ET

import numpy as np

from .hardware_config import JOINTS


KI = np.array([35., 60., 55., 18., 10., 8.])
I_LIMIT = np.array([.6, .8, .8, .3, .2, .2])
INTEGRAL_DEADBAND = .00175  # ~0.10 deg; avoids integrating encoder noise or cogging ripple
INTEGRAL_GATE_SPEED = .05   # rad/s (~2.9 deg/s); keeps integral gentle at slow speeds
INTEGRAL_DECAY_RATE = 4.    # 1/s when stopped
INTEGRAL_REVERSE_DECAY = 8.  # 1/s when reference reverses against stored windup


def urdf_friction_torque(model, velocity, friction_scale):
    """Smooth Stribeck-free Coulomb + viscous friction feedforward from URDF <dynamics> tags."""
    scale = np.asarray(friction_scale, dtype=float)
    if not np.any(scale > 0.):
        return np.zeros(6)
    fc = np.asarray(model.friction[:6], dtype=float)
    fv = np.asarray(model.damping[:6], dtype=float)
    if not (np.any(fc > 0.) or np.any(fv > 0.)):
        return np.zeros(6)
    v = np.asarray(velocity, dtype=float)
    # Smooth tanh transition (0.04 rad/s ≈ 2.3 deg/s) pre-loads slow-speed friction cleanly.
    return scale * (fc * np.tanh(v / .04) + fv * v)


def resolve_tracking_mode(urdf_path, requested):
    if requested == "full_dynamic":
        return requested
    ripple = load_urdf_ripple(urdf_path)
    if ripple is None:
        if requested == "auto":
            return "full_dynamic"
        raise ValueError(f"Missing <torque_ripple> parameters in {urdf_path}")
    return "full_dynamic_ripple"


class RSTracking:
    def __init__(self, compensator, urdf_path, mode, *, friction_scale=.5, ki_scale=1., ripple_scale=1.):
        self.compensator = compensator
        self.friction_scale = friction_scale
        self.ki = KI * float(ki_scale)
        self.ripple_scale = float(ripple_scale)
        self.urdf_ripple = None
        if mode == "full_dynamic_ripple":
            self.urdf_ripple = load_urdf_ripple(urdf_path, ripple_scale=1.)
            if self.urdf_ripple is None:
                raise ValueError(f"Missing <torque_ripple> parameters in {urdf_path}")
        self.integral = np.zeros(6)

    def update_integral(self, q, reference, velocity, elapsed):
        dt = np.clip(elapsed, 0., .05)
        gate = np.clip(np.abs(velocity) / INTEGRAL_GATE_SPEED, 0., 1.)
        error = reference - q
        residual = np.sign(error) * np.maximum(np.abs(error) - INTEGRAL_DEADBAND, 0.)
        reversing = (velocity * self.integral) < 0.
        decay = np.where(reversing, INTEGRAL_REVERSE_DECAY, INTEGRAL_DECAY_RATE * (1. - gate))
        self.integral *= np.exp(-dt * decay)
        self.integral += self.ki * gate * residual * dt
        np.clip(self.integral, -I_LIMIT, I_LIMIT, out=self.integral)

    def friction_torque(self, velocity):
        return urdf_friction_torque(self.compensator.model, velocity, self.friction_scale)

    def torque(self, q, reference, velocity, acceleration, *, ripple_q=None):
        tau = self.compensator.compute(q, reference, velocity, acceleration)
        tau = tau + self.friction_torque(velocity)
        if self.urdf_ripple is not None and self.ripple_scale > 0.:
            q_rip = reference if ripple_q is None else ripple_q
            tau = tau + self.ripple_scale * self.ripple_torque(q_rip)
        return tau + self.integral

    def ripple_torque(self, q_rip):
        """Unscaled torque needed to balance the identified motor harmonics."""
        if self.urdf_ripple is None:
            return np.zeros(6)
        return self.urdf_ripple.torque(q_rip)


class UrdfRipple:
    """Multi-harmonic cogging ripple loaded from <torque_ripple> tags inside a calibrated URDF."""

    def __init__(self, offsets, harmonics, *, ripple_scale=1.):
        self.offsets = np.asarray(offsets, dtype=float)
        self.harmonics = harmonics  # list of (orders_6, cos_6, sin_6) arrays
        self.ripple_scale = float(ripple_scale)

    def torque(self, q):
        if self.ripple_scale <= 0.:
            return np.zeros(6)
        ripple = self.offsets.copy()
        for orders, cosines, sines in self.harmonics:
            phase = orders * q
            ripple = ripple + cosines * np.cos(phase) + sines * np.sin(phase)
        return self.ripple_scale * ripple


def load_urdf_ripple(urdf_path, *, ripple_scale=1.):
    """Parse optional <torque_ripple> elements inside J1–J6 <joint> tags of a URDF."""
    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    by_name = {joint.attrib.get("name"): joint for joint in root.findall("joint")}
    offsets = np.zeros(6)
    per_joint = [[] for _ in range(6)]
    found_any = False
    for j, name in enumerate(JOINTS):
        joint = by_name.get(name)
        if joint is None:
            continue
        node = joint.find("torque_ripple")
        if node is None:
            continue
        found_any = True
        offsets[j] = float(node.attrib.get("offset_nm", "0.0"))
        for term in node.findall("harmonic"):
            if not {"order", "cos_nm", "sin_nm"} <= term.attrib.keys():
                raise ValueError(f"Incomplete <torque_ripple> harmonic for {name} in {urdf_path}")
            order = float(term.attrib["order"])
            cos_nm = float(term.attrib["cos_nm"])
            sin_nm = float(term.attrib["sin_nm"])
            if not np.isfinite([order, cos_nm, sin_nm]).all():
                raise ValueError(f"Invalid <torque_ripple> harmonic for {name} in {urdf_path}")
            per_joint[j].append((order, cos_nm, sin_nm))
    if not found_any:
        return None
    if not np.isfinite(offsets).all():
        raise ValueError(f"Invalid <torque_ripple> offset in {urdf_path}")
    max_terms = max((len(items) for items in per_joint), default=0)
    harmonics = []
    for slot in range(max_terms):
        orders = np.zeros(6)
        cosines = np.zeros(6)
        sines = np.zeros(6)
        for j, items in enumerate(per_joint):
            if slot < len(items):
                orders[j], cosines[j], sines[j] = items[slot]
        harmonics.append(np.array([orders, cosines, sines]))
    return UrdfRipple(offsets, harmonics, ripple_scale=ripple_scale)
