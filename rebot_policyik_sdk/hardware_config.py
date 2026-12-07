"""Project-owned six-axis RobStride MIT configuration."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import yaml


RS_CONFIG = "rebotarm_rs.yaml"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "config" / RS_CONFIG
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
class HardwareConfig:
    channel: str
    rate: float
    urdf: Path
    frame: str
    joints: tuple[MotorConfig, ...]


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    motors = tuple(MotorConfig(**values) for values in raw["joints"])
    if [m.name for m in motors] != JOINTS:
        raise ValueError("Expected the six RS arm joints in J1–J6 order")
    if len({m.motor_id for m in motors}) != 6:
        raise ValueError("Each arm motor needs a unique CAN motor ID")
    for motor in motors:
        if any(type(i) is not int or not 0 <= i <= 255 for i in (motor.motor_id, motor.feedback_id)):
            raise ValueError(f"Invalid RS CAN ID for {motor.name}")
        if motor.model not in ("rs-06", "rs-00"):
            raise ValueError(f"Unknown B601-RS motor model for {motor.name}")
        if any(not isfinite(gain) or gain < 0 for gain in (motor.kp, motor.kd)):
            raise ValueError(f"Invalid MIT gains for {motor.name}")
    rate = float(raw["rate"])
    if not isfinite(rate) or rate <= 0 or not isinstance(raw["channel"], str) or not raw["channel"].strip():
        raise ValueError("Expected a SocketCAN channel and positive MIT send rate")
    urdf = path.parent / raw["urdf"]
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    return HardwareConfig(raw["channel"], rate, urdf, raw["end_effector_frame"], motors)
