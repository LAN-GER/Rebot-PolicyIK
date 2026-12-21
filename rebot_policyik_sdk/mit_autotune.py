"""Two-stage automatic MIT gain & friction tuner for B601-RS and B601-DM.

Stage 1 (offline, physics-based):
    Uses the calibrated Pinocchio URDF to compute
    effective inertia M_ii(q) + armature, TCP Jacobian lever arms, identified Coulomb friction,
    and protocol-aware initial MIT gains (kp, kd), friction_scale, and control rate.

Stage 2 (on-hardware closed-loop helpers):
    - Multi-speed bidirectional friction & drag regression (`analyze_friction_sweep`) to compute
      safe per-axis `friction_scale` without overcompensation and detect cable drag / Stribeck.
    - Multi-band frequency-domain & TCP-projected trial scoring (`evaluate_trial_telemetry`) with
      hard real-time chatter/overspeed safety guards (`check_trial_safety_sample`).
    - Comment-preserving YAML write-back (`update_profile_yaml`) with `.bak` backup and reload check.
"""

from dataclasses import dataclass, field
from math import isfinite, pi, sqrt
from pathlib import Path
import re
from shutil import copyfile

import numpy as np
import pinocchio as pin
import yaml

from .hardware_config import JOINTS, load_config


@dataclass(frozen=True)
class MotorTuneSpec:
    kp_min: float
    kp_max: float
    kd_min: float
    kd_max: float
    wire_kd_max: float
    host_kd_extra_max: float
    default_armature: float
    target_fn_hz: float
    target_zeta: float
    effort_limit: float
    tau_chatter_ref: float
    max_static_tcp_mm: float
    min_zeta: float = 0.65
    max_zeta: float = 1.50
    stribeck_kd_per_nm: float = 0.0


MOTOR_SPECS = {
    "rs-06": MotorTuneSpec(
        kp_min=70.0, kp_max=220.0, kd_min=5.0, kd_max=22.0,
        wire_kd_max=100.0, host_kd_extra_max=0.0,
        default_armature=0.030, target_fn_hz=4.5, target_zeta=1.10,
        effort_limit=36.0, tau_chatter_ref=0.14, max_static_tcp_mm=2.2,
        min_zeta=0.70, max_zeta=1.65,
    ),
    "rs-00": MotorTuneSpec(
        kp_min=45.0, kp_max=130.0, kd_min=2.5, kd_max=9.0,
        wire_kd_max=100.0, host_kd_extra_max=0.0,
        default_armature=0.020, target_fn_hz=8.5, target_zeta=1.18,
        effort_limit=14.0, tau_chatter_ref=0.06, max_static_tcp_mm=1.8,
        min_zeta=0.75, max_zeta=1.65,
    ),
    "4340P": MotorTuneSpec(
        kp_min=120.0, kp_max=260.0, kd_min=6.0, kd_max=15.0,
        wire_kd_max=5.0, host_kd_extra_max=10.0,
        default_armature=0.055, target_fn_hz=4.8, target_zeta=0.95,
        effort_limit=27.0, tau_chatter_ref=0.12, max_static_tcp_mm=1.6,
        min_zeta=0.68, max_zeta=1.45, stribeck_kd_per_nm=1.5,
    ),
    "4310": MotorTuneSpec(
        kp_min=28.0, kp_max=75.0, kd_min=1.5, kd_max=5.0,
        wire_kd_max=5.0, host_kd_extra_max=0.0,
        default_armature=0.015, target_fn_hz=7.5, target_zeta=1.10,
        effort_limit=7.0, tau_chatter_ref=0.045, max_static_tcp_mm=1.8,
        min_zeta=0.70, max_zeta=1.40,
    ),
}

# Representative safe working postures (degrees) used to estimate workspace inertia and lever arms.
WORKSPACE_BASE_DEG = {
    "rs": np.array([0.0, 50.0, 65.0, -15.0, 0.0, 0.0]),
    "dm": np.array([0.0, -50.0, -65.0, 15.0, 0.0, 0.0]),
}


@dataclass(frozen=True)
class JointOfflineEstimate:
    name: str
    model: str
    inertia_link: float
    armature: float
    inertia_eff: float
    lever_m: float
    fc_model: float
    kp: float
    kd: float
    fn_hz: float
    zeta: float


@dataclass(frozen=True)
class OfflineTuneResult:
    arm: str
    recommended_rate: int
    friction_scale: float | tuple[float, ...]
    joints: tuple[JointOfflineEstimate, ...]
    warnings: tuple[str, ...] = ()

    @property
    def kp(self):
        return [j.kp for j in self.joints]

    @property
    def kd(self):
        return [j.kd for j in self.joints]


@dataclass(frozen=True)
class FrictionFitResult:
    joint_index: int
    bias_nm: float
    fc_pos: float
    fc_neg: float
    fc_mean: float
    fc_slow: float
    fc_fast: float
    fv: float
    stribeck_drop_nm: float
    asymmetry_nm: float
    recommended_scale: float
    valid: bool
    warnings: tuple[str, ...] = ()
    recommended_stribeck_boost: float = 0.0


@dataclass(frozen=True)
class TrialMetrics:
    kp: float
    kd: float
    v_lo: float
    v_mid: float
    v_hi: float
    tcp_lo_mm: float
    tcp_mid_mm: float
    tcp_hi_mm: float
    tcp_total_mm: float
    track_rms_deg: float
    tau_chatter_nm: float
    cost: float
    safe: bool = True
    safety_reason: str = ""
    dv_hi_deg_s: float = 0.0


def _round_gain(value, step=0.5):
    return round(round(float(value) / step) * step, 2)


def _sample_workspace_poses(kin_model, arm, *, count=24):
    low = np.asarray(kin_model.lowerPositionLimit[:6], dtype=float)
    high = np.asarray(kin_model.upperPositionLimit[:6], dtype=float)
    center = np.clip(np.deg2rad(WORKSPACE_BASE_DEG[arm]), low + 0.05, high - 0.05)
    spans = np.deg2rad([45.0, 25.0, 25.0, 35.0, 35.0, 40.0])
    rng = np.random.default_rng(20261214)
    poses = [center]
    for _ in range(count - 1):
        delta = rng.uniform(-1.0, 1.0, size=6) * spans
        poses.append(np.clip(center + delta, low + 0.05, high - 0.05))
    return poses


def _load_identified_dynamics(config):
    """Return (dyn_model, armature_6, fc_6) from the calibrated URDF."""
    dyn_model = pin.buildModelFromUrdf(str(config.gravity_urdf))
    armature = np.array([MOTOR_SPECS[j.model].default_armature for j in config.joints], dtype=float)
    fc = np.asarray(dyn_model.friction[:6], dtype=float).copy()
    return dyn_model, armature, fc


def estimate_initial_mit(config=None):
    """Stage 1: Analytically compute safe, physics-based MIT gains from calibrated dynamics."""
    config = load_config() if config is None else config
    kin_model = pin.buildModelFromUrdf(str(config.urdf))
    kin_data = kin_model.createData()
    frame_id = kin_model.getFrameId(config.frame)
    dyn_model, armature, fc_model = _load_identified_dynamics(config)
    dyn_data = dyn_model.createData()

    poses = _sample_workspace_poses(kin_model, config.arm)
    m_diags = np.zeros((len(poses), 6), dtype=float)
    levers = np.zeros((len(poses), 6), dtype=float)
    for k, q in enumerate(poses):
        M = pin.crba(dyn_model, dyn_data, q)
        m_diags[k] = np.maximum(0.0, np.diag(M)[:6])
        q_pad = np.zeros(kin_model.nq)
        q_pad[:6] = q
        pin.computeJointJacobians(kin_model, kin_data, q_pad)
        pin.updateFramePlacements(kin_model, kin_data)
        J = pin.getFrameJacobian(kin_model, kin_data, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        levers[k] = np.linalg.norm(J[:3, :6], axis=0)

    inertia_link = np.percentile(m_diags, 75, axis=0)
    lever_med = np.median(levers, axis=0)

    recommended_rate = 250 if config.arm == "rs" else 200
    init_fscale = 0.35 if config.arm == "rs" else (0.50,) * 6
    warnings = []
    estimates = []
    for i, joint in enumerate(config.joints):
        spec = MOTOR_SPECS[joint.model]
        i_link = float(inertia_link[i])
        i_arm = float(armature[i])
        i_eff = max(i_link + i_arm, 0.002)
        lever = float(lever_med[i])
        lever_eff = max(lever, 0.15)  # treat wrist-roll J6 with 15 cm equivalent tool radius
        fc_i = float(fc_model[i])

        # 1. Target bandwidth stiffness: kp_bw = I_eff * (2*pi*f_n)^2,
        #    gently softening f_n for very heavy base joints (I_eff > 0.25) so kp does not saturate.
        fn_scale = (0.22 / max(i_eff, 0.22)) ** 0.35
        kp_bw = i_eff * (2.0 * pi * spec.target_fn_hz * fn_scale) ** 2

        # 2. Disturbance-rejection floor from uncompensated friction:
        #    Keep static TCP offset from residual friction <= max_static_tcp_mm.
        fscale_i = init_fscale if isinstance(init_fscale, float) else init_fscale[i]
        residual_fc = max(0.0, (1.0 - fscale_i) * fc_i)
        max_q_err_rad = (spec.max_static_tcp_mm / 1000.0) / lever_eff
        kp_dist = (residual_fc / max(max_q_err_rad, 1e-4)) if residual_fc > 0.0 else 0.0

        # Blend bandwidth stiffness and disturbance rejection, enforcing min_zeta achievable
        # within kd_max_safe so heavy joints cannot saturate into underdamped resonance.
        kd_max_safe = min(spec.kd_max, spec.wire_kd_max + spec.host_kd_extra_max)
        kp_max_damped = min(spec.kp_max, (kd_max_safe / (2.0 * spec.min_zeta)) ** 2 / i_eff)
        kp_raw = max(kp_bw, kp_dist)
        kp = _round_gain(np.clip(kp_raw, spec.kp_min, max(spec.kp_min, kp_max_damped)), step=5.0 if kp_raw >= 60.0 else 2.0)

        # 3. Damping from target damping ratio + Stribeck negative-damping margin for 40:1 joints,
        #    clamped inside the physical [min_zeta, max_zeta] window to prevent wrist chatter.
        kd_ideal = 2.0 * spec.target_zeta * sqrt(kp * i_eff) + spec.stribeck_kd_per_nm * fc_i
        kd_lo_z = max(spec.kd_min, 2.0 * spec.min_zeta * sqrt(kp * i_eff))
        kd_hi_z = min(kd_max_safe, 2.0 * spec.max_zeta * sqrt(kp * i_eff))
        kd_hi_z = max(kd_lo_z, kd_hi_z)
        kd = _round_gain(np.clip(kd_ideal, kd_lo_z, kd_hi_z), step=0.5 if kd_ideal >= 5.0 else 0.1)

        fn_hz = sqrt(kp / i_eff) / (2.0 * pi)
        zeta = kd / (2.0 * sqrt(kp * i_eff))
        if config.arm == "dm" and fc_i <= 0.0:
            warnings.append(f"{joint.name}: URDF 未包含 <dynamics friction>，建议检查是否使用了辨识版 URDF")
        estimates.append(JointOfflineEstimate(
            name=joint.name, model=joint.model,
            inertia_link=i_link, armature=i_arm, inertia_eff=i_eff,
            lever_m=lever, fc_model=fc_i,
            kp=kp, kd=kd, fn_hz=fn_hz, zeta=zeta,
        ))
    return OfflineTuneResult(
        arm=config.arm,
        recommended_rate=recommended_rate,
        friction_scale=init_fscale,
        joints=tuple(estimates),
        warnings=tuple(warnings),
    )


def analyze_friction_sweep(t, q, dq, tau, gravity, fc_model, joint_index, effort_limit):
    """Stage 2A: Regress real Coulomb/Stribeck friction and cable drag from bidirectional sweep."""
    dq = np.asarray(dq, dtype=float)
    res = np.asarray(tau, dtype=float) - np.asarray(gravity, dtype=float)
    finite = np.isfinite(dq) & np.isfinite(res)
    dq, res = dq[finite], res[finite]

    # Moving samples above 2.0 deg/s (~0.035 rad/s)
    mv = np.abs(dq) >= np.deg2rad(2.0)
    pos = dq >= np.deg2rad(2.0)
    neg = dq <= -np.deg2rad(2.0)
    if pos.sum() < 15 or neg.sum() < 15:
        return FrictionFitResult(
            joint_index=joint_index, bias_nm=0.0, fc_pos=0.0, fc_neg=0.0, fc_mean=0.0,
            fc_slow=0.0, fc_fast=0.0, fv=0.0, stribeck_drop_nm=0.0, asymmetry_nm=0.0,
            recommended_scale=0.5, valid=False,
            warnings=(f"{JOINTS[joint_index]}: 正反向有效采样不足，跳过摩擦标定",),
        )

    A = np.column_stack([np.ones(mv.sum()), np.sign(dq[mv]), dq[mv]])
    coef, *_ = np.linalg.lstsq(A, res[mv], rcond=None)
    bias_nm, fc_fit, fv = float(coef[0]), float(coef[1]), float(coef[2])

    # Directional estimates after removing viscous slope and mean bias.
    res_no_visc = res - fv * dq
    mean_pos = float(np.median(res_no_visc[pos]))
    mean_neg = float(np.median(res_no_visc[neg]))
    bias_med = 0.5 * (mean_pos + mean_neg)
    fc_mean = max(0.0, 0.5 * (mean_pos - mean_neg))
    fc_pos = max(0.0, mean_pos - bias_nm)
    fc_neg = max(0.0, -(mean_neg - bias_nm))
    asymmetry = abs(mean_pos + mean_neg)  # non-zero means gravity bias or directional cable pull

    # Slow (2–8 deg/s) vs fast (12–30 deg/s) to detect Stribeck drop.
    slow_p = (dq >= np.deg2rad(2.0)) & (dq <= np.deg2rad(8.0))
    slow_n = (dq <= -np.deg2rad(2.0)) & (dq >= -np.deg2rad(8.0))
    fast_p = dq >= np.deg2rad(12.0)
    fast_n = dq <= -np.deg2rad(12.0)
    fc_slow = 0.5 * (float(np.median(res[slow_p])) - float(np.median(res[slow_n]))) if (slow_p.sum() >= 8 and slow_n.sum() >= 8) else fc_mean
    fc_fast = 0.5 * (float(np.median(res[fast_p])) - float(np.median(res[fast_n]))) if (fast_p.sum() >= 8 and fast_n.sum() >= 8) else fc_mean
    stribeck_drop = max(0.0, fc_slow - fc_fast)

    warnings = []
    bias_thresh = 0.55 if effort_limit >= 20.0 else 0.22
    if abs(bias_med) > bias_thresh:
        warnings.append(
            f"{JOINTS[joint_index]}: 实测重力/偏置残差 {bias_med:+.2f} Nm 较大（可能负载变化或走线拉扯）"
        )
    if stribeck_drop > 0.10:
        warnings.append(
            f"{JOINTS[joint_index]}: 检测到 Stribeck 负斜率摩擦（低速 {fc_slow:.2f} → 高速 {fc_fast:.2f} Nm）"
        )

    # Safe feedforward scale: target ~75% of real Coulomb friction, strictly capped below the
    # lower directional sliding value so feedforward never causes reversal runaway. When strong
    # Stribeck negative slope is detected (fc_slow > fc_fast + 0.10 Nm), raise the sliding target
    # toward 0.90 to counter the low-speed stick-slip hump and report a recommended Stribeck boost.
    stribeck_boost = 0.0
    if fc_model > 0.02 and fc_mean > 0.02:
        if stribeck_drop > 0.10 and fc_slow > fc_fast:
            fc_safe_target = min(0.85 * fc_mean, 0.92 * max(0.05, fc_fast))
            stribeck_boost = round(float(np.clip(0.75 * stribeck_drop / fc_model, 0.0, 0.30)), 2)
        else:
            fc_safe_target = min(0.75 * fc_mean, 0.80 * min(fc_mean, max(0.05, fc_fast)))
        scale = float(np.clip(fc_safe_target / fc_model, 0.0, 0.90))
        scale = round(round(scale / 0.05) * 0.05, 2)
    else:
        scale = 0.0

    return FrictionFitResult(
        joint_index=joint_index,
        bias_nm=bias_med,
        fc_pos=fc_pos,
        fc_neg=fc_neg,
        fc_mean=fc_mean,
        fc_slow=max(0.0, fc_slow),
        fc_fast=max(0.0, fc_fast),
        fv=fv,
        stribeck_drop_nm=stribeck_drop,
        asymmetry_nm=asymmetry,
        recommended_scale=scale,
        valid=True,
        warnings=tuple(warnings),
        recommended_stribeck_boost=stribeck_boost,
    )


def check_trial_safety_sample(dq_rad_s, tau_nm, prev_tau_nm, speed_limit_rad_s, effort_limit_nm):
    """Per-sample real-time safety guard during a live autotune excitation trial."""
    if not (isfinite(dq_rad_s) and isfinite(tau_nm)):
        return False, "非有限反馈值"
    if abs(dq_rad_s) > max(np.deg2rad(25.0), 2.8 * speed_limit_rad_s):
        return False, f"瞬时速度超限 ({np.rad2deg(dq_rad_s):+.1f}°/s)"
    if abs(tau_nm) > 0.90 * effort_limit_nm:
        return False, f"力矩接近上限 ({tau_nm:+.2f} Nm)"
    if prev_tau_nm is not None and isfinite(prev_tau_nm):
        if abs(tau_nm - prev_tau_nm) > 0.35 * effort_limit_nm:
            return False, f"高频力矩突变 ({tau_nm - prev_tau_nm:+.2f} Nm)"
    return True, ""


def evaluate_trial_telemetry(t, q_ref, q_meas, dq, tau, lever_m, joint_index, motor_model, *,
                             kp=0.0, kd=0.0, baseline=None):
    """Stage 2B: Score a single-joint excitation trial using 16-bit encoder position wobble.

    Uses encoder position residual (q_meas - q_ref) rather than raw drive velocity feedback so
    high-noise velocity sensors (e.g. RobStride) cannot bias the optimizer toward high-kp / low-kd.
    Torque chatter is enforced purely as a hard safety ceiling, never penalizing healthy damping kd.
    """
    spec = MOTOR_SPECS[motor_model]
    t = np.asarray(t, dtype=float)
    q_ref = np.asarray(q_ref, dtype=float)
    q_meas = np.asarray(q_meas, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if len(t) < 40 or (t[-1] - t[0]) < 0.8:
        return TrialMetrics(kp, kd, 0., 0., 0., 999., 999., 999., 999., 999., 999., 1e6,
                            safe=False, safety_reason="采样时长不足")

    # Resample 16-bit encoder position residual to uniform 100 Hz grid for unbiased FFT.
    dt_u = 0.01
    tu = np.arange(t[0], t[-1], dt_u)
    q_err_u = np.interp(tu, t, q_meas - q_ref)
    freqs = np.fft.rfftfreq(len(tu), dt_u)
    window = np.hanning(len(q_err_u))
    win_norm = float(np.sqrt(np.mean(window ** 2)))
    S_pos = np.fft.rfft((q_err_u - np.mean(q_err_u)) * window) / max(win_norm, 1e-9)

    def band_p_rad(f1, f2):
        m = (freqs >= f1) & (freqs < f2)
        if not np.any(m):
            return 0.0
        return float(np.sqrt(2.0 * np.sum(np.abs(S_pos[m]) ** 2)) / len(q_err_u))

    def band_v_deg(f1, f2):
        m = (freqs >= f1) & (freqs < f2)
        if not np.any(m):
            return 0.0
        V = 2.0 * pi * freqs[m] * np.abs(S_pos[m])
        return float(np.rad2deg(np.sqrt(2.0 * np.sum(V ** 2)) / len(q_err_u)))

    v_lo = band_v_deg(1.5, 6.0)
    v_mid = band_v_deg(6.0, 15.0)
    v_hi = band_v_deg(15.0, 40.0)

    lever_eff_mm = max(float(lever_m), 0.15) * 1000.0
    tcp_lo_mm = band_p_rad(1.5, 6.0) * lever_eff_mm
    tcp_mid_mm = band_p_rad(6.0, 15.0) * lever_eff_mm
    tcp_hi_mm = band_p_rad(15.0, 40.0) * lever_eff_mm
    tcp_total_mm = float(np.sqrt(tcp_lo_mm**2 + tcp_mid_mm**2 + tcp_hi_mm**2))

    track_rms_rad = float(np.sqrt(np.mean((q_ref - q_meas) ** 2)))
    track_rms_deg = float(np.rad2deg(track_rms_rad))
    tau_chatter = float(np.std(np.diff(tau))) if len(tau) > 2 else 0.0

    # High-band (10–35 Hz) motor velocity ripple detects overdamped DM-4310 internal velocity buzz
    # (e.g., 16.7 Hz chatter on small-inertia J5). Only gated on DM motors since RS velocity words
    # carry high quantization noise.
    dv_hi_deg_s = 0.0
    dq_arr = np.asarray(dq, dtype=float)
    if len(dq_arr) == len(t) and np.isfinite(dq_arr).all():
        dq_u = np.interp(tu, t, dq_arr)
        vref_u = np.gradient(np.interp(tu, t, q_ref), dt_u)
        S_dv = np.fft.rfft((dq_u - vref_u) * window) / max(win_norm, 1e-9)
        m_hi = (freqs >= 10.0) & (freqs < 35.0)
        if np.any(m_hi):
            dv_hi_deg_s = float(np.rad2deg(np.sqrt(2.0 * np.sum(np.abs(S_dv[m_hi]) ** 2)) / len(dq_u)))

    # Vibration-first cost: strong weight on both low-band stick-slip (1.5–6 Hz) and high-band
    # buzz (15–40 Hz); gentle tie-breaker on steady tracking lag; no tau_chatter term so healthy
    # damping kd is never punished.
    cost = (
        1.15 * tcp_lo_mm
        + 0.90 * tcp_mid_mm
        + 1.10 * tcp_hi_mm
        + 0.03 * (track_rms_rad * lever_eff_mm)
    )

    safe = True
    reason = ""
    if baseline is not None:
        if tcp_hi_mm > max(0.08, 1.80 * baseline.tcp_hi_mm):
            safe, reason = False, f"高频抖动超阈值 ({tcp_hi_mm:.3f} > 1.8×基线 {baseline.tcp_hi_mm:.3f} mm)"
        elif tau_chatter > max(spec.tau_chatter_ref * 3.0, 2.00 * baseline.tau_chatter_nm):
            safe, reason = False, f"高频力矩颤振超阈值 ({tau_chatter:.3f} Nm)"
        elif (motor_model == "4310" and baseline.dv_hi_deg_s > 0.0
              and dv_hi_deg_s > max(2.2, 1.45 * baseline.dv_hi_deg_s)):
            safe, reason = False, f"小惯量电机高频速度颤振 ({dv_hi_deg_s:.2f} > 1.45×基线 {baseline.dv_hi_deg_s:.2f}°/s)"
    return TrialMetrics(
        kp=kp, kd=kd,
        v_lo=v_lo, v_mid=v_mid, v_hi=v_hi,
        tcp_lo_mm=tcp_lo_mm, tcp_mid_mm=tcp_mid_mm, tcp_hi_mm=tcp_hi_mm,
        tcp_total_mm=tcp_total_mm, track_rms_deg=track_rms_deg,
        tau_chatter_nm=tau_chatter, cost=float(cost),
        safe=safe, safety_reason=reason, dv_hi_deg_s=dv_hi_deg_s,
    )


def combine_trial_metrics(metrics_list, weights=None):
    """Merge multi-speed TrialMetrics (e.g. slow Stribeck + medium dynamic) into one score."""
    if not metrics_list:
        raise ValueError("metrics_list must be non-empty")
    if len(metrics_list) == 1:
        return metrics_list[0]
    w = np.ones(len(metrics_list), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    safe = all(m.safe for m in metrics_list)
    reasons = [m.safety_reason for m in metrics_list if not m.safe and m.safety_reason]
    return TrialMetrics(
        kp=metrics_list[0].kp,
        kd=metrics_list[0].kd,
        v_lo=float(sum(wi * m.v_lo for wi, m in zip(w, metrics_list))),
        v_mid=float(sum(wi * m.v_mid for wi, m in zip(w, metrics_list))),
        v_hi=float(sum(wi * m.v_hi for wi, m in zip(w, metrics_list))),
        tcp_lo_mm=float(sum(wi * m.tcp_lo_mm for wi, m in zip(w, metrics_list))),
        tcp_mid_mm=float(sum(wi * m.tcp_mid_mm for wi, m in zip(w, metrics_list))),
        tcp_hi_mm=float(sum(wi * m.tcp_hi_mm for wi, m in zip(w, metrics_list))),
        tcp_total_mm=float(sum(wi * m.tcp_total_mm for wi, m in zip(w, metrics_list))),
        track_rms_deg=float(sum(wi * m.track_rms_deg for wi, m in zip(w, metrics_list))),
        tau_chatter_nm=float(max(m.tau_chatter_nm for m in metrics_list)),
        cost=float(sum(wi * m.cost for wi, m in zip(w, metrics_list))),
        safe=safe,
        safety_reason="; ".join(reasons),
        dv_hi_deg_s=float(max(m.dv_hi_deg_s for m in metrics_list)),
    )


def _kd_bounds(kp, inertia_eff, spec):
    kd_max_safe = min(spec.kd_max, spec.wire_kd_max + spec.host_kd_extra_max)
    if inertia_eff is None or inertia_eff <= 0.0:
        return spec.kd_min, kd_max_safe
    kd_lo = max(spec.kd_min, 2.0 * spec.min_zeta * sqrt(max(kp, 1e-3) * inertia_eff))
    kd_hi = min(kd_max_safe, 2.0 * spec.max_zeta * sqrt(max(kp, 1e-3) * inertia_eff))
    if kd_lo > kd_hi:
        kd_lo = min(kd_max_safe, kd_lo)
        kd_hi = kd_lo
    return kd_lo, kd_hi


def scale_kd_for_kp(kd, kp_old, kp_new, motor_model, *, inertia_eff=None):
    """Scale kd by sqrt(kp_new / kp_old) when probing kp while respecting [min_zeta, max_zeta]."""
    spec = MOTOR_SPECS[motor_model]
    kd_lo, kd_hi = _kd_bounds(kp_new, inertia_eff, spec)
    step = 0.5 if kd >= 5.0 else 0.2
    ratio = sqrt(max(kp_new, 1e-3) / max(kp_old, 1e-3))
    return _round_gain(np.clip(kd * ratio, kd_lo, kd_hi), step)


def plan_kp_candidates(kp0, motor_model, *, inertia_eff=None):
    """Return symmetric (lows, highs) safe kp candidates around kp0 respecting min_zeta."""
    spec = MOTOR_SPECS[motor_model]
    kd_max_safe = min(spec.kd_max, spec.wire_kd_max + spec.host_kd_extra_max)
    kp_upper = spec.kp_max
    if inertia_eff is not None and inertia_eff > 0.0:
        kp_upper = min(kp_upper, (kd_max_safe / (2.0 * spec.min_zeta)) ** 2 / inertia_eff)
        kp_upper = max(spec.kp_min, kp_upper)
    step = 5.0 if kp0 >= 60.0 else 2.0
    kp0_c = _round_gain(np.clip(kp0, spec.kp_min, kp_upper), step)
    low1 = _round_gain(np.clip(0.82 * kp0_c, spec.kp_min, kp_upper), step)
    low2 = _round_gain(np.clip(0.68 * kp0_c, spec.kp_min, kp_upper), step)
    high1 = _round_gain(np.clip(1.18 * kp0_c, spec.kp_min, kp_upper), step)
    high2 = _round_gain(np.clip(1.35 * kp0_c, spec.kp_min, kp_upper), step)
    lows = []
    for v in (low1, low2):
        if abs(v - kp0_c) >= step and all(abs(v - x) >= step for x in lows):
            lows.append(v)
    highs = []
    for v in (high1, high2):
        if abs(v - kp0_c) >= step and all(abs(v - h) >= step for h in highs):
            highs.append(v)
    return lows, highs


def plan_kd_candidates(kd0, kp_best, inertia_eff, motor_model):
    """Return (lower, higher) safe kd candidates around kd0 inside [min_zeta, max_zeta]."""
    spec = MOTOR_SPECS[motor_model]
    kd_lo, kd_hi = _kd_bounds(kp_best, inertia_eff, spec)
    step = 0.5 if kd0 >= 5.0 else 0.2
    kd0_c = _round_gain(np.clip(kd0, kd_lo, kd_hi), step)
    low1 = _round_gain(np.clip(0.82 * kd0_c, kd_lo, kd_hi), step)
    low2 = _round_gain(np.clip(0.68 * kd0_c, kd_lo, kd_hi), step)
    high1 = _round_gain(np.clip(1.20 * kd0_c, kd_lo, kd_hi), step)
    high2 = _round_gain(np.clip(1.40 * kd0_c, kd_lo, kd_hi), step)
    lows = []
    for v in (low1, low2):
        if v < kd0_c - 0.5 * step and all(abs(v - x) >= step for x in lows):
            lows.append(v)
    highs = []
    for v in (high1, high2):
        if v > kd0_c + 0.5 * step and all(abs(v - h) >= step for h in highs):
            highs.append(v)
    # Include the physics-ideal target_zeta damping if distinct and within bounds.
    if inertia_eff is not None and inertia_eff > 0.0:
        kd_target = _round_gain(np.clip(2.0 * spec.target_zeta * sqrt(kp_best * inertia_eff), kd_lo, kd_hi), step)
        if abs(kd_target - kd0_c) >= step:
            if kd_target < kd0_c and all(abs(kd_target - x) >= step for x in lows):
                lows.append(kd_target)
            elif kd_target > kd0_c and all(abs(kd_target - h) >= step for h in highs):
                highs.append(kd_target)
    return lows, highs


def _format_num(value):
    f = float(value)
    if abs(f - round(f)) < 1e-6:
        return str(int(round(f)))
    return f"{f:.2f}".rstrip("0").rstrip(".")


def update_profile_yaml(yaml_path, *, kp, kd, friction_scale=None, rate=None, backup=True):
    """Surgically update kp, kd, friction_scale, and optional rate in-place while preserving comments."""
    yaml_path = Path(yaml_path).resolve()
    text = yaml_path.read_text(encoding="utf-8")
    if backup:
        bak = yaml_path.with_suffix(yaml_path.suffix + ".bak")
        if not bak.exists():
            copyfile(yaml_path, bak)

    lines = text.splitlines(keepends=True)
    updated_joints = set()
    updated_fscale = False
    updated_rate = False
    new_lines = []
    for line in lines:
        # Match inline joint line: "- {name: joint1, ..., kp: 240, kd: 10.5}"
        m_joint = re.search(r"\bname\s*:\s*(joint[1-6])\b", line)
        if m_joint and "kp:" in line and "kd:" in line:
            jname = m_joint.group(1)
            idx = JOINTS.index(jname)
            line = re.sub(r"(\bkp\s*:\s*)([-+]?\d*\.?\d+)", rf"\g<1>{_format_num(kp[idx])}", line, count=1)
            line = re.sub(r"(\bkd\s*:\s*)([-+]?\d*\.?\d+)", rf"\g<1>{_format_num(kd[idx])}", line, count=1)
            updated_joints.add(jname)
        elif friction_scale is not None and re.match(r"^\s*friction_scale\s*:", line):
            if isinstance(friction_scale, (list, tuple, np.ndarray)):
                val = "[" + ", ".join(f"{float(v):.2f}" for v in friction_scale) + "]"
            else:
                val = f"{float(friction_scale):.2f}"
            indent = re.match(r"^(\s*)", line).group(1)
            line = f"{indent}friction_scale: {val}\n"
            updated_fscale = True
        elif rate is not None and re.match(r"^\s*rate\s*:", line):
            indent = re.match(r"^(\s*)", line).group(1)
            line = f"{indent}rate: {int(round(rate))}\n"
            updated_rate = True
        new_lines.append(line)

    if len(updated_joints) != 6:
        raise RuntimeError(f"Could not locate all 6 inline joint kp/kd entries in {yaml_path}")
    if friction_scale is not None and not updated_fscale:
        val = ("[" + ", ".join(f"{float(v):.2f}" for v in friction_scale) + "]"
               if isinstance(friction_scale, (list, tuple, np.ndarray)) else f"{float(friction_scale):.2f}")
        # Insert right before "joints:"
        inserted = []
        for line in new_lines:
            if re.match(r"^\s*joints\s*:", line):
                inserted.append(f"friction_scale: {val}\n")
            inserted.append(line)
        new_lines = inserted

    new_text = "".join(new_lines)
    # Validate before committing write
    tmp = yaml_path.with_suffix(yaml_path.suffix + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    try:
        # Verify YAML syntax & schema
        parsed = yaml.safe_load(new_text)
        if not isinstance(parsed, dict) or len(parsed.get("joints", [])) != 6:
            raise ValueError("Updated YAML failed structural validation")
        tmp.replace(yaml_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    # Final load_config sanity check
    load_config(yaml_path)
    return yaml_path
