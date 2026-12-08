"""Project-owned six-axis B601 MIT configuration."""

from dataclasses import dataclass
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

    @property
    def actor(self):
        return SDK / "models" / self.arm / f"b601_{self.arm}.pt"

    @property
    def collision_model(self):
        return SDK / "models" / self.arm / ("dm_arm.xml" if self.arm == "dm" else "rs_collision.xml")


def config_path(path):
    path = Path(path)
    if not path.exists() and path.name == str(path) and path.name in (RS_CONFIG, "rebotarm_dm.yaml", DEFAULT_CONFIG.name):
        path = DEFAULT_CONFIG.parent / path
    return path.resolve()


def load_config(path=DEFAULT_CONFIG):
    path = config_path(path)
    raw = yaml.safe_load(path.read_text())
    if "hardware_yaml" in raw:
        path = path.parent / raw["hardware_yaml"]
        raw = yaml.safe_load(path.read_text())
    arm = raw.get("arm", "rs")  # Existing RS device profiles predate this key.
    if arm not in ("dm", "rs"):
        raise ValueError(f"Unknown B601 arm: {arm}")
    models = ("4340P", "4310") if arm == "dm" else ("rs-06", "rs-00")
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
    guide = None
    if "gravity_compensation" in raw:
        guide = GravityCompensationConfig(**raw["gravity_compensation"])
        if not all(isfinite(v) and v > 0 for v in (guide.kp, guide.kd, guide.transition_s)):
            raise ValueError("Gravity compensation gains and transition_s must be finite and positive")
    return HardwareConfig(arm, raw["channel"], rate, urdf, raw["end_effector_frame"], motors, home, guide)
