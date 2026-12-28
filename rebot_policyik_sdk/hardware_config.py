"""Project-owned six-axis B601 MIT configuration."""

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

import yaml


RS_CONFIG = "rebotarm_rs.yaml"
SDK = Path(__file__).resolve().parent
# In the checkout, SDK/config links to the editable top-level config directory.
DEFAULT_CONFIG = (SDK / "config/rebotarm.yaml").resolve()
JOINTS = [f"joint{i}" for i in range(1, 7)]


@dataclass(frozen=True)
class MotorConfig:
    name: str
    motor_id: int
    feedback_id: int
    model: str
    kp: float
    kd: float


@dataclass(frozen=True)
class GravityCompensationConfig:
    kp: float
    kd: float
    transition_s: float
    tau_scale: tuple[float, ...] = (1., 1., 1., 1., 1., 1.)


@dataclass(frozen=True)
class ModalShaperConfig:
    """Pose-dependent 1st-mode structural frequency/damping table calibrated offline via IMU."""
    reaches_m: tuple[float, ...]
    freqs_hz: tuple[float, ...]
    zetas: tuple[float, ...]
    shaper_type: str = "ei"
    v_tol: float = 0.05
    min_ramp_s: float = 0.85

    def query(self, reach_m: float) -> tuple[float, float]:
        r = float(reach_m)
        if not isfinite(r):
            r = self.reaches_m[0]
        if len(self.reaches_m) == 1:
            return self.freqs_hz[0], self.zetas[0]
        # Pure-Python linear interpolation with endpoint clamping (avoids numpy import in config).
        if r <= self.reaches_m[0]:
            return self.freqs_hz[0], self.zetas[0]
        if r >= self.reaches_m[-1]:
            return self.freqs_hz[-1], self.zetas[-1]
        for i in range(len(self.reaches_m) - 1):
            r0, r1 = self.reaches_m[i], self.reaches_m[i + 1]
            if r0 <= r <= r1:
                t = (r - r0) / max(r1 - r0, 1e-9)
                fn = self.freqs_hz[i] + t * (self.freqs_hz[i + 1] - self.freqs_hz[i])
                zt = self.zetas[i] + t * (self.zetas[i + 1] - self.zetas[i])
                return fn, zt
        return self.freqs_hz[-1], self.zetas[-1]


@dataclass(frozen=True)
class HardwareConfig:
    arm: str
    channel: str
    rate: float
    urdf: Path
    frame: str
    joints: tuple[MotorConfig, ...]
    home_deg: tuple[float, ...]
    gravity_urdf: Path
    dynamics_yaml: Path | None = None
    gravity_compensation: GravityCompensationConfig | None = None
    rs_tracking: str | None = None
    arm_control_mode: str = "mit"
    j2_positive_zero_tolerance_deg: float = 0.
    home_tolerance_deg: float = 2.
    friction_scale: float | tuple[float, ...] = .5
    ki_scale: float = 1.
    ripple_scale: float | tuple[float | tuple[float, ...], ...] = 1.
    j3_positive_zero_tolerance_deg: float = 0.
    ripple_lead_s: float | tuple[float, ...] = 0.
    modal_shaper: ModalShaperConfig | None = None
    default_max_joint_speed_deg_s: float | None = None

    @property
    def actor(self):
        return SDK / "models" / self.arm / f"b601_{self.arm}.pt"

    @property
    def pose_actor(self):
        return SDK / "models" / self.arm / f"b601_{self.arm}_pose.pt"

    @property
    def collision_model(self):
        return SDK / "models" / self.arm / ("dm_arm.xml" if self.arm == "dm" else "rs_collision.xml")


def config_path(path):
    path = Path(path)
    if path.parent == Path(".") and not path.exists() and (DEFAULT_CONFIG.parent / path).is_file():
        path = DEFAULT_CONFIG.parent / path
    return path.resolve()


def _calibration_file(directory, suffixes):
    matches = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in suffixes)
    if len(matches) != 1:
        found = ", ".join(p.name for p in matches) or "none"
        raise ValueError(f"Expected one {'/'.join(suffixes)} file in {directory}, found {found}")
    return matches[0]


MAX_RIPPLE_LEAD_S = .025


def _is_real_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def parse_ripple_scale(value):
    """Validate scalar, 6-axis scalar, or 6-axis per-harmonic ``ripple_scale`` in ``[0, 1]``."""
    if hasattr(value, "tolist") and not isinstance(value, (int, float, list, tuple)):
        value = value.tolist()
    if _is_real_num(value):
        val = float(value)
        if not isfinite(val) or not 0. <= val <= 1.:
            raise ValueError("ripple_scale must be a finite number in [0, 1]")
        return val
    if isinstance(value, (list, tuple)) and len(value) == len(JOINTS):
        parsed = []
        for item in value:
            if hasattr(item, "tolist") and not isinstance(item, (int, float, list, tuple)):
                item = item.tolist()
            if _is_real_num(item):
                v = float(item)
                if not isfinite(v) or not 0. <= v <= 1.:
                    raise ValueError("Per-axis ripple_scale entries must lie in [0, 1]")
                parsed.append(v)
            elif isinstance(item, (list, tuple)) and len(item) >= 1:
                sub = []
                for h in item:
                    if not _is_real_num(h) or not isfinite(float(h)) or not 0. <= float(h) <= 1.:
                        raise ValueError("Per-harmonic ripple_scale entries must lie in [0, 1]")
                    sub.append(float(h))
                parsed.append(sub[0] if len(sub) == 1 else tuple(sub))
            else:
                raise ValueError("Each ripple_scale axis entry must be a number or non-empty harmonic list in [0, 1]")
        return tuple(parsed)
    raise ValueError("ripple_scale must be a finite number or six axis entries in [0, 1]")


def parse_ripple_lead_s(value):
    """Validate scalar or 6-axis ``ripple_lead_s`` phase lead time in ``[0, 0.025]`` seconds."""
    if hasattr(value, "tolist") and not isinstance(value, (int, float, list, tuple)):
        value = value.tolist()
    if _is_real_num(value):
        val = float(value)
        if not isfinite(val) or not 0. <= val <= MAX_RIPPLE_LEAD_S:
            raise ValueError(f"ripple_lead_s must be a finite number in [0, {MAX_RIPPLE_LEAD_S}]")
        return val
    if isinstance(value, (list, tuple)) and len(value) == len(JOINTS):
        out = []
        for v in value:
            if not _is_real_num(v) or not isfinite(float(v)) or not 0. <= float(v) <= MAX_RIPPLE_LEAD_S:
                raise ValueError(f"Per-axis ripple_lead_s entries must lie in [0, {MAX_RIPPLE_LEAD_S}]")
            out.append(float(v))
        return tuple(out)
    raise ValueError(f"ripple_lead_s must be a finite number or six numbers in [0, {MAX_RIPPLE_LEAD_S}]")


def parse_modal_shaper(raw) -> ModalShaperConfig:
    """Validate an offline-calibrated pose-dependent modal shaper mapping."""
    if not isinstance(raw, dict):
        raise ValueError("modal_shaper must be a mapping")
    points = raw.get("points")
    if not isinstance(points, list) or not points:
        raise ValueError("modal_shaper.points must be a non-empty list")
    parsed_pts = []
    for pt in points:
        if not isinstance(pt, dict):
            raise ValueError("Each modal_shaper point must be a mapping")
        r = pt.get("reach_m")
        fn = pt.get("freq_hz")
        zt = pt.get("zeta", 0.12)
        if not all(_is_real_num(v) and isfinite(float(v)) for v in (r, fn, zt)):
            raise ValueError("modal_shaper point values must be finite numbers")
        r_f, fn_f, zt_f = float(r), float(fn), float(zt)
        if not (0. <= r_f <= 2.0 and 1.5 <= fn_f <= 15.0 and 0.02 <= zt_f <= 0.60):
            raise ValueError("modal_shaper point out of bounds (reach in [0,2], freq in [1.5,15], zeta in [0.02,0.6])")
        parsed_pts.append((r_f, fn_f, zt_f))
    parsed_pts.sort(key=lambda item: item[0])
    shaper_type = str(raw.get("shaper_type", "ei")).lower()
    if shaper_type not in ("ei", "zvd"):
        raise ValueError(f"Unsupported modal_shaper.shaper_type: {shaper_type}")
    v_tol = raw.get("v_tol", 0.05)
    min_ramp_s = raw.get("min_ramp_s", 0.85)
    if not (_is_real_num(v_tol) and isfinite(float(v_tol)) and 0. <= float(v_tol) <= 0.25):
        raise ValueError("modal_shaper.v_tol must be in [0, 0.25]")
    if not (_is_real_num(min_ramp_s) and isfinite(float(min_ramp_s)) and 0. <= float(min_ramp_s) <= 3.0):
        raise ValueError("modal_shaper.min_ramp_s must be in [0, 3.0]")
    return ModalShaperConfig(
        reaches_m=tuple(p[0] for p in parsed_pts),
        freqs_hz=tuple(p[1] for p in parsed_pts),
        zetas=tuple(p[2] for p in parsed_pts),
        shaper_type=shaper_type,
        v_tol=float(v_tol),
        min_ramp_s=float(min_ramp_s),
    )


def _tracking_gains(values):
    for key in ("kp", "kd"):
        gains = values.get(key) if isinstance(values, dict) else None
        if not isinstance(gains, list) or len(gains) != len(JOINTS) or not all(
            type(v) in (int, float) and isfinite(v) and v >= 0 for v in gains
        ):
            raise ValueError(f"tracking_gains.{key} must contain six finite, nonnegative numbers in J1–J6 order")
    return values["kp"], values["kd"]


def load_config(path=DEFAULT_CONFIG):
    path = config_path(path)
    visited = set()
    arm_control_mode = None
    home_tolerance_deg = None
    rs_tracking = None
    tracking_gains = None
    friction_scale = None
    ki_scale = None
    ripple_scale = None
    ripple_lead_s = None
    modal_shaper_raw = None
    default_max_speed = None
    calibration_dir = None
    while True:
        if path in visited:
            raise ValueError(f"Circular hardware_yaml reference at {path}")
        visited.add(path)
        raw = yaml.safe_load(path.read_text())
        if arm_control_mode is None and "arm_control_mode" in raw:
            arm_control_mode = raw["arm_control_mode"]
        if home_tolerance_deg is None and "home_tolerance_deg" in raw:
            home_tolerance_deg = raw["home_tolerance_deg"]
        if rs_tracking is None:
            rs_tracking = raw.get("rs_tracking")
        if tracking_gains is None and "tracking_gains" in raw:
            tracking_gains = _tracking_gains(raw["tracking_gains"])
        if friction_scale is None and "friction_scale" in raw:
            friction_scale = raw["friction_scale"]
        if ki_scale is None and "ki_scale" in raw:
            ki_scale = raw["ki_scale"]
        if ripple_scale is None and "ripple_scale" in raw:
            ripple_scale = raw["ripple_scale"]
        if ripple_lead_s is None and "ripple_lead_s" in raw:
            ripple_lead_s = raw["ripple_lead_s"]
        if modal_shaper_raw is None and "modal_shaper" in raw:
            modal_shaper_raw = raw["modal_shaper"]
        if default_max_speed is None and "default_max_joint_speed_deg_s" in raw:
            default_max_speed = raw["default_max_joint_speed_deg_s"]
        if calibration_dir is None and "calibration_dir" in raw:
            calibration_dir = (path.parent / raw["calibration_dir"]).resolve()
        if "hardware_yaml" not in raw:
            break
        path = (path.parent / raw["hardware_yaml"]).resolve()
    arm = raw.get("arm", "rs")  # Existing RS device profiles predate this key.
    if arm not in ("dm", "rs"):
        raise ValueError(f"Unknown B601 arm: {arm}")
    models = ("4340P", "4310") if arm == "dm" else ("rs-06", "rs-00")
    mode = "mit" if arm_control_mode is None else arm_control_mode
    if mode != "mit":
        raise ValueError(f"Unsupported {arm.upper()} arm_control_mode: {mode}")
    j2_zero = raw.get("j2_positive_zero_tolerance_deg", 0.)
    j3_zero = raw.get("j3_positive_zero_tolerance_deg", 0.)
    for joint, tolerance, maximum in ((2, j2_zero, 2), (3, j3_zero, 3)):
        if type(tolerance) not in (int, float) or not 0 <= tolerance <= maximum or (tolerance and arm != "dm"):
            raise ValueError(f"j{joint}_positive_zero_tolerance_deg must be within 0–{maximum}° for DM")
    motors = tuple(MotorConfig(**values) for values in raw["joints"])
    if [m.name for m in motors] != JOINTS:
        raise ValueError("Expected the six arm joints in J1–J6 order")
    if len({m.motor_id for m in motors}) != 6:
        raise ValueError("Each arm motor needs a unique CAN motor ID")
    if arm == "dm" and len({m.feedback_id for m in motors}) != 6:
        raise ValueError("Each DM axis needs a unique feedback ID")
    for motor in motors:
        if any(type(i) is not int or not 0 <= i <= 255 for i in (motor.motor_id, motor.feedback_id)):
            raise ValueError(f"Invalid CAN ID for {motor.name}")
        if motor.model not in models:
            raise ValueError(f"Unknown {arm} motor model for {motor.name}")
        if any(not isfinite(gain) or gain < 0 for gain in (motor.kp, motor.kd)):
            raise ValueError(f"Invalid MIT gains for {motor.name}")
    rate = float(raw["rate"])
    if not isfinite(rate) or rate <= 0 or not isinstance(raw["channel"], str) or not raw["channel"].strip():
        raise ValueError("Expected a hardware channel and positive MIT send rate")
    urdf = path.parent / raw["urdf"]
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    home = tuple(float(v) for v in raw.get("home_deg", [0.] * 6))
    if len(home) != 6 or any(not isfinite(v) or abs(v) > (2. if arm == "dm" else 0.) for v in home):
        raise ValueError("Expected six bounded parking angles (RS zero, DM within ±2 degrees)")
    home_tol = 2. if home_tolerance_deg is None else home_tolerance_deg
    if type(home_tol) not in (int, float) or not isfinite(home_tol) or not 0 < home_tol <= 10.:
        raise ValueError("home_tolerance_deg must be within (0, 10] degrees")
    home_tol = float(home_tol)
    guide = None
    if "gravity_compensation" in raw:
        gc = dict(raw["gravity_compensation"])
        scale = gc.pop("tau_scale", 1.)
        if type(scale) in (int, float):
            scale = (float(scale),) * len(JOINTS)
        elif isinstance(scale, list) and len(scale) == len(JOINTS) and all(type(v) in (int, float) for v in scale):
            scale = tuple(float(v) for v in scale)
        else:
            raise ValueError("gravity_compensation.tau_scale must be a finite number or six numbers in J1–J6 order")
        if not all(isfinite(v) and v >= 0 for v in scale):
            raise ValueError("gravity_compensation.tau_scale values must be finite and nonnegative")
        guide = GravityCompensationConfig(**gc, tau_scale=scale)
        if not all(isfinite(v) and v > 0 for v in (guide.kp, guide.kd, guide.transition_s)):
            raise ValueError("Gravity compensation gains and transition_s must be finite and positive")
    if calibration_dir is None:
        raise ValueError("Hardware profile must specify calibration_dir with calibrated URDF")
    if not calibration_dir.is_dir():
        raise FileNotFoundError(calibration_dir)
    gravity_urdf = _calibration_file(calibration_dir, (".urdf",))
    dynamics_yaml = None
    if arm == "rs":
        rs_tracking = "auto" if rs_tracking is None else rs_tracking
        if rs_tracking not in ("auto", "full_dynamic", "full_dynamic_ripple"):
            raise ValueError(f"Unsupported RS tracking mode: {rs_tracking}")
        from .rs_tracking import resolve_tracking_mode
        rs_tracking = resolve_tracking_mode(gravity_urdf, rs_tracking)
    elif rs_tracking is not None:
        raise ValueError("rs_tracking is only supported for B601-RS profiles")
    if tracking_gains is not None:
        motors = tuple(replace(m, kp=kp, kd=kd) for m, kp, kd in zip(motors, *tracking_gains))
    if friction_scale is None:
        friction_scale = .5
    if type(friction_scale) in (int, float):
        if not isfinite(friction_scale) or not 0. <= friction_scale <= 1.:
            raise ValueError("friction_scale must be a finite number in [0, 1]")
        friction_scale = float(friction_scale)
    elif (isinstance(friction_scale, list) and len(friction_scale) == len(JOINTS)
          and all(type(v) in (int, float) and isfinite(v) and 0. <= v <= 1. for v in friction_scale)):
        friction_scale = tuple(float(v) for v in friction_scale)
    else:
        raise ValueError("friction_scale must be a finite number or six numbers in [0, 1]")
    if ki_scale is None:
        ki_scale = 1.
    if type(ki_scale) not in (int, float) or not isfinite(ki_scale) or not 0. <= ki_scale <= 2.:
        raise ValueError("ki_scale must be a finite number in [0, 2]")
    ripple_scale = 1. if ripple_scale is None else parse_ripple_scale(ripple_scale)
    ripple_lead_s = 0. if ripple_lead_s is None else parse_ripple_lead_s(ripple_lead_s)
    if modal_shaper_raw is None:
        modal_file = calibration_dir / "modal_shaper.yaml"
        if modal_file.is_file():
            modal_shaper_raw = yaml.safe_load(modal_file.read_text())
    modal_shaper = None if modal_shaper_raw in (None, False) else parse_modal_shaper(modal_shaper_raw)
    if default_max_speed is not None:
        if not (_is_real_num(default_max_speed) and isfinite(float(default_max_speed))
                and 0. < float(default_max_speed) <= 90.):
            raise ValueError("default_max_joint_speed_deg_s must be within (0, 90] deg/s")
        default_max_speed = float(default_max_speed)
    return HardwareConfig(arm, raw["channel"], rate, urdf, raw["end_effector_frame"], motors, home,
                          gravity_urdf, dynamics_yaml, guide, rs_tracking, mode, j2_zero, home_tol,
                          friction_scale, float(ki_scale), ripple_scale,
                          j3_positive_zero_tolerance_deg=float(j3_zero),
                          ripple_lead_s=ripple_lead_s,
                          modal_shaper=modal_shaper,
                          default_max_joint_speed_deg_s=default_max_speed)
