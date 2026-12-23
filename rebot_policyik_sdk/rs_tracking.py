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

RIPPLE_GUARD_V_MIN = np.deg2rad(4.)    # rad/s; below this friction/stick-slip dominates
RIPPLE_GUARD_V_MAX = np.deg2rad(35.)   # rad/s; keeps k=240 well below 50 Hz Nyquist
RIPPLE_GUARD_A_MAX = .35               # rad/s^2 (~20 deg/s^2); ignore ramp inertia transients
RIPPLE_GUARD_EMA_TAU = .25             # s; strips DC gravity + directional friction offset
RIPPLE_GUARD_WINDOW = 1.5              # s; exponential correlation window
RIPPLE_GUARD_MIN_TRAVEL = .35          # rad (~20 deg; >= 7 full k=126 / 13 k=240 cycles)
RIPPLE_GUARD_MIN_RMS = .08             # Nm (~0.11 Nm peak); ignore noise-floor harmonics
RIPPLE_GUARD_NEG_ALPHA = -.25          # unnormalized slope < -0.25
RIPPLE_GUARD_NEG_CORR = -.45           # Pearson r < -0.45 (statistically significant anti-phase)
RIPPLE_GUARD_BAD_DWELL = .40           # s of persistent anti-phase evidence before muting
RIPPLE_GUARD_FADE_TIME = .15           # s smooth fade-out so muting causes zero torque step


class RipplePhaseGuard:
    """Online per-joint phase detector that smoothly mutes anti-phase cogging feedforward.

    Correlates high-pass filtered non-gravity motor torque ``tau_meas - g(q)`` against the
    unscaled modeled ripple ``r(q)`` during near-constant-speed motion (``|v| in [4, 35] deg/s``,
    ``|a_ref| <= 0.35 rad/s^2``). Only mutes an axis when modeled ripple is significant
    (``rms >= 0.08 Nm``) and BOTH unnormalized slope (``alpha < -0.25``) and Pearson
    correlation (``r < -0.45``) stay strongly negative, preventing inertia/friction false alarms.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.scale = np.ones(6)
        self.muted = np.zeros(6, dtype=bool)
        self.alignment = np.full(6, np.nan)
        self.correlation = np.full(6, np.nan)
        self._dir = np.zeros(6)
        self._y_ema = np.zeros(6)
        self._r_ema = np.zeros(6)
        self._has_ema = np.zeros(6, dtype=bool)
        self._s_rr = np.zeros(6)
        self._s_yy = np.zeros(6)
        self._s_yr = np.zeros(6)
        self._weight = np.zeros(6)
        self._travel = np.zeros(6)
        self._bad_time = np.zeros(6)

    def update(self, velocity, tau_meas, gravity, ripple_unscaled, elapsed, *, acceleration=None):
        """Update per-axis phase correlation; return list of ``(joint_index, alpha)`` newly muted."""
        dt = float(np.clip(elapsed, 0., .05))
        if dt <= 0.:
            return []
        if self.muted.any():
            self.scale = np.where(self.muted, np.maximum(0., self.scale - dt / RIPPLE_GUARD_FADE_TIME), self.scale)
        tau = np.asarray(tau_meas, dtype=float)
        if tau.shape != (6,) or not np.isfinite(tau).all():
            return []
        v = np.asarray(velocity, dtype=float)
        acc = np.zeros(6) if acceleration is None else np.asarray(acceleration, dtype=float)
        y = tau - np.asarray(gravity, dtype=float)
        r = np.asarray(ripple_unscaled, dtype=float)
        beta = 1. - np.exp(-dt / RIPPLE_GUARD_EMA_TAU)
        decay = np.exp(-dt / RIPPLE_GUARD_WINDOW)
        newly_muted = []
        for j in range(6):
            if self.muted[j]:
                continue
            av = abs(float(v[j]))
            aa = abs(float(acc[j]))
            if not (RIPPLE_GUARD_V_MIN <= av <= RIPPLE_GUARD_V_MAX) or aa > RIPPLE_GUARD_A_MAX:
                if av < .5 * RIPPLE_GUARD_V_MIN or aa > RIPPLE_GUARD_A_MAX:
                    self._has_ema[j] = False
                continue
            sgn = 1. if v[j] > 0. else -1.
            if not self._has_ema[j] or self._dir[j] != sgn:
                self._y_ema[j] = float(y[j])
                self._r_ema[j] = float(r[j])
                self._dir[j] = sgn
                self._has_ema[j] = True
                continue
            self._y_ema[j] += beta * (float(y[j]) - self._y_ema[j])
            self._r_ema[j] += beta * (float(r[j]) - self._r_ema[j])
            y_hp = float(y[j]) - self._y_ema[j]
            r_hp = float(r[j]) - self._r_ema[j]
            self._s_rr[j] = decay * self._s_rr[j] + (r_hp * r_hp) * dt
            self._s_yy[j] = decay * self._s_yy[j] + (y_hp * y_hp) * dt
            self._s_yr[j] = decay * self._s_yr[j] + (y_hp * r_hp) * dt
            self._weight[j] = decay * self._weight[j] + dt
            self._travel[j] += av * dt
            if self._travel[j] >= RIPPLE_GUARD_MIN_TRAVEL and self._weight[j] >= .3:
                rms_r = np.sqrt(self._s_rr[j] / self._weight[j])
                if rms_r >= RIPPLE_GUARD_MIN_RMS and self._s_yy[j] > 1e-12:
                    alpha = float(self._s_yr[j] / max(self._s_rr[j], 1e-12))
                    corr = float(self._s_yr[j] / np.sqrt(self._s_rr[j] * self._s_yy[j]))
                    self.alignment[j] = alpha
                    self.correlation[j] = corr
                    if alpha < RIPPLE_GUARD_NEG_ALPHA and corr < RIPPLE_GUARD_NEG_CORR:
                        self._bad_time[j] += dt
                        if self._bad_time[j] >= RIPPLE_GUARD_BAD_DWELL:
                            self.muted[j] = True
                            self.scale[j] = max(0., self.scale[j] - dt / RIPPLE_GUARD_FADE_TIME)
                            newly_muted.append((j, alpha))
                    else:
                        self._bad_time[j] = max(0., self._bad_time[j] - dt)
        return newly_muted


FRICTION_ACCEL_LEAD = .025  # s; smoothly pre-loads Coulomb breakaway friction across reversals
STRIBECK_VEL = .12  # rad/s (~6.9 deg/s); transition speed of DM 40:1 gearbox Stribeck hump


def urdf_friction_torque(model, velocity, friction_scale, *, acceleration=None, stribeck_boost=None):
    """Smooth Coulomb + optional Stribeck + viscous friction feedforward from URDF <dynamics> tags."""
    scale = np.asarray(friction_scale, dtype=float)
    if not np.any(scale > 0.):
        return np.zeros(6)
    fc = np.asarray(model.friction[:6], dtype=float)
    fv = np.asarray(model.damping[:6], dtype=float)
    if not (np.any(fc > 0.) or np.any(fv > 0.)):
        return np.zeros(6)
    v = np.asarray(velocity, dtype=float)
    v_eff = v if acceleration is None else (v + FRICTION_ACCEL_LEAD * np.asarray(acceleration, dtype=float))
    if stribeck_boost is not None:
        boost = np.asarray(stribeck_boost, dtype=float)
        fc = fc * (1. + boost * np.exp(-(v / STRIBECK_VEL) ** 2))
    # Smooth tanh transition (0.04 rad/s ≈ 2.3 deg/s) pre-loads slow-speed friction cleanly.
    return scale * (fc * np.tanh(v_eff / .04) + fv * v)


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
        self.ripple_scale = ripple_scale if isinstance(ripple_scale, (tuple, list, np.ndarray)) else float(ripple_scale)
        self.urdf_ripple = None
        self.ripple_guard = RipplePhaseGuard()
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

    def friction_torque(self, velocity, *, acceleration=None):
        return urdf_friction_torque(
            self.compensator.model, velocity, self.friction_scale, acceleration=acceleration)

    def torque(self, q, reference, velocity, acceleration, *, ripple_q=None, friction_acceleration=None):
        tau = self.compensator.compute(q, reference, velocity, acceleration)
        tau = tau + self.friction_torque(velocity, acceleration=friction_acceleration)
        if self.urdf_ripple is not None:
            rscale = np.asarray(self.ripple_scale, dtype=float)
            if np.any(rscale > 0.):
                q_rip = reference if ripple_q is None else ripple_q
                tau = tau + (rscale * self.ripple_guard.scale) * self.ripple_torque(q_rip)
        return tau + self.integral

    def ripple_torque(self, q_rip):
        """Unscaled torque needed to balance the identified motor harmonics."""
        if self.urdf_ripple is None:
            return np.zeros(6)
        return self.urdf_ripple.unscaled_torque(q_rip)


class UrdfRipple:
    """Multi-harmonic cogging ripple loaded from <torque_ripple> tags inside a calibrated URDF."""

    def __init__(self, offsets, harmonics, *, ripple_scale=1.):
        self.offsets = np.asarray(offsets, dtype=float)
        self.harmonics = harmonics  # list of (orders_6, cos_6, sin_6) arrays
        self.ripple_scale = ripple_scale if isinstance(ripple_scale, (tuple, list, np.ndarray)) else float(ripple_scale)
        self.ripple_guard = RipplePhaseGuard()

    def unscaled_torque(self, q):
        ripple = self.offsets.copy()
        for orders, cosines, sines in self.harmonics:
            phase = orders * q
            ripple = ripple + cosines * np.cos(phase) + sines * np.sin(phase)
        return ripple

    def torque(self, q):
        rscale = np.asarray(self.ripple_scale, dtype=float)
        if not np.any(rscale > 0.):
            return np.zeros(6)
        return (rscale * self.ripple_guard.scale) * self.unscaled_torque(q)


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
