"""B601-RS rectangle tracking preset from the calibrated PolicyIK controller."""

import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .hardware_config import JOINTS


KI = np.array([35., 60., 55., 18., 10., 8.])
I_LIMIT = np.array([.6, .8, .8, .3, .2, .2])
INTEGRAL_DEADBAND = .00175  # ~0.10 deg; avoids integrating encoder noise or cogging ripple
INTEGRAL_GATE_SPEED = .05   # rad/s (~2.9 deg/s); keeps integral gentle at slow speeds
INTEGRAL_DECAY_RATE = 4.    # 1/s when stopped
INTEGRAL_REVERSE_DECAY = 8.  # 1/s when reference reverses against stored windup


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
    def __init__(self, compensator, calibration, mode, *, ki_scale=1., ripple_scale=1.):
        self.compensator = compensator
        self.ki = KI * float(ki_scale)
        self.ripple_scale = float(ripple_scale)
        self.unit_terms = None
        self.extra_harmonics = []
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
            # Optional additional harmonics per joint (e.g. 2nd harmonic 252/280).
            max_extra = max((len(r.get("extra", ())) for r in ripple), default=0)
            for slot in range(max_extra):
                orders = np.zeros(6)
                cosines = np.zeros(6)
                sines = np.zeros(6)
                for j, r in enumerate(ripple):
                    extras = r.get("extra", ())
                    if slot < len(extras):
                        item = extras[slot]
                        orders[j] = float(item["harmonic_order"])
                        cosines[j] = float(item["cos_nm"])
                        sines[j] = float(item["sin_nm"])
                terms = np.array([orders, cosines, sines])
                if not np.isfinite(terms).all():
                    raise ValueError("Invalid extra RS harmonic calibration")
                self.extra_harmonics.append(terms)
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

    def torque(self, q, reference, velocity, acceleration, *, ripple_q=None):
        tau = self.compensator.compute(q, reference, velocity, acceleration)
        if self.unit_terms is not None and self.ripple_scale > 0.:
            q_rip = reference if ripple_q is None else ripple_q
            tau += self.ripple_scale * self.ripple_torque(q_rip)
        return tau + self.integral

    def ripple_torque(self, q_rip):
        """Unscaled torque needed to balance the identified motor harmonics."""
        if self.unit_terms is None:
            return np.zeros(6)
        offset, order, cosine, sine = self.unit_terms
        phase = order * q_rip
        ripple = offset + cosine * np.cos(phase) + sine * np.sin(phase)
        for e_order, e_cos, e_sin in self.extra_harmonics:
            e_phase = e_order * q_rip
            ripple = ripple + e_cos * np.cos(e_phase) + e_sin * np.sin(e_phase)
        return ripple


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
