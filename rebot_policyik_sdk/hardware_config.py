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
class PositionVelocityConfig:
    vel_kp: float
    vel_ki: float
    pos_kp: float
    pos_ki: float
    vlim: float


@dataclass(frozen=True)
class MotorConfig:
    name: str
    motor_id: int
    feedback_id: int
    model: str
    kp: float
    kd: float
    pos_vel: PositionVelocityConfig | None = None


@dataclass(frozen=True)
class GravityCompensationConfig:
    kp: float
    kd: float
    transition_s: float
    tau_scale: tuple[float, ...] = (1., 1., 1., 1., 1., 1.)


@dataclass(frozen=True)
class HardwareConfig:
    arm: str
    channel: str
    rate: float
    urdf: Path
    frame: str
    joints: tuple[MotorConfig, ...]
    home_deg: tuple[float, ...]
    gravity_compensation: GravityCompensationConfig | None = None
    gravity_urdf: Path | None = None
    rs_tracking: str | None = None
    dynamics_yaml: Path | None = None
    arm_control_mode: str = "mit"
    j2_positive_zero_tolerance_deg: float = 0.
    home_tolerance_deg: float = 2.
    friction_scale: float = .5
    ki_scale: float = 1.
    ripple_scale: float = 1.

    @property
    def actor(self):
        return SDK / "models" / self.arm / f"b601_{self.arm}.pt"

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
    gravity_urdf = None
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
        if gravity_urdf is None and "gravity_urdf" in raw:
            gravity_urdf = (path.parent / raw["gravity_urdf"]).resolve()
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
    if mode != "mit" and (arm, mode) != ("dm", "posvel"):
        raise ValueError(f"Unsupported {arm.upper()} arm_control_mode: {mode}")
    j2_zero = raw.get("j2_positive_zero_tolerance_deg", 0.)
    if type(j2_zero) not in (int, float) or not 0 <= j2_zero <= 2 or (j2_zero and arm != "dm"):
        raise ValueError("j2_positive_zero_tolerance_deg must be within 0–2° for DM")
    motors = []
    for values in raw["joints"]:
        joint = dict(values)
        params = joint.pop("pos_vel", None)
        if params is not None:
            params = PositionVelocityConfig(**params)
        motors.append(MotorConfig(**joint, pos_vel=params))
    motors = tuple(motors)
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
        if mode == "posvel":
            pv = motor.pos_vel
            if (pv is None or not all(isfinite(v) and v >= 0 for v in (pv.vel_kp, pv.vel_ki, pv.pos_kp, pv.pos_ki))
                    or not isfinite(pv.vlim) or pv.vlim <= 0):
                raise ValueError(f"Invalid POS_VEL parameters for {motor.name}")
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
    dynamics_yaml = None
    # Existing custom selectors may name the previous bundled RS gravity file.
    bundled_rs_urdf = (SDK / "models/rs/gravity.urdf").resolve()
    if calibration_dir is None and gravity_urdf == bundled_rs_urdf and not bundled_rs_urdf.exists():
        calibration_dir = DEFAULT_CONFIG.parent / "rs_calibration"
        gravity_urdf = None
    if calibration_dir is not None:
        if gravity_urdf is not None:
            raise ValueError("calibration_dir supplies both files and cannot be combined with gravity_urdf")
        gravity_urdf = _calibration_file(calibration_dir, (".urdf",))
        dynamics_yaml = _calibration_file(calibration_dir, (".yaml", ".yml"))
    if gravity_urdf is not None and not gravity_urdf.is_file():
        raise FileNotFoundError(gravity_urdf)
    if rs_tracking is not None:
        if arm != "rs" or gravity_urdf is None or rs_tracking not in ("auto", "full_dynamic", "full_dynamic_ripple"):
            raise ValueError("Expected an RS gravity URDF and a supported RS tracking mode")
        if dynamics_yaml is None:
            # Explicit gravity_urdf profiles predate calibration_dir.
            dynamics_yaml = _calibration_file(DEFAULT_CONFIG.parent / "rs_calibration", (".yaml", ".yml"))
        from .rs_tracking import resolve_tracking_mode
        rs_tracking = resolve_tracking_mode(dynamics_yaml, rs_tracking)
        if tracking_gains is None:
            # Older custom RS tracking profiles inherit the bundled rectangle preset.
            preset = DEFAULT_CONFIG.parent / "rebotarm_rs_dynamics.yaml"
            tracking_gains = _tracking_gains(yaml.safe_load(preset.read_text()).get("tracking_gains"))
    if tracking_gains is not None:
        motors = tuple(replace(m, kp=kp, kd=kd) for m, kp, kd in zip(motors, *tracking_gains))
    if friction_scale is None:
        friction_scale = .5
    if type(friction_scale) not in (int, float) or not isfinite(friction_scale) or not 0. <= friction_scale <= 1.:
        raise ValueError("friction_scale must be a finite number in [0, 1]")
    if ki_scale is None:
        ki_scale = 1.
    if type(ki_scale) not in (int, float) or not isfinite(ki_scale) or not 0. <= ki_scale <= 2.:
        raise ValueError("ki_scale must be a finite number in [0, 2]")
    if ripple_scale is None:
        ripple_scale = 1.
    if type(ripple_scale) not in (int, float) or not isfinite(ripple_scale) or not 0. <= ripple_scale <= 1.:
        raise ValueError("ripple_scale must be a finite number in [0, 1]")
    return HardwareConfig(arm, raw["channel"], rate, urdf, raw["end_effector_frame"], motors, home, guide,
                          gravity_urdf, rs_tracking, dynamics_yaml, mode, j2_zero, home_tol,
                          float(friction_scale), float(ki_scale), float(ripple_scale))
