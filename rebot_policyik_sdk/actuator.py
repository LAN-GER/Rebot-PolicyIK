"""Six-axis RebotArm interface for the PolicyIK hardware controller."""

from math import radians
from pathlib import Path
from types import SimpleNamespace

from .controller import PolicyIK
from .hardware_config import DEFAULT_CONFIG
from .servo_io import FINE_SPEED_DEG_S


class RebotArm:
    """One B601 control session. Construction does not open the CAN bus."""

    has_gripper = False

    def __init__(self, hw_yaml=None, **policy_options):
        config = DEFAULT_CONFIG if hw_yaml is None else Path(hw_yaml)
        policy_options.setdefault("max_joint_speed", radians(20))
        policy_options.setdefault("max_fine_speed", radians(FINE_SPEED_DEG_S))
        policy_options.setdefault("max_home_speed", radians(45))
        self.policy = PolicyIK(config_path=config, **policy_options)
        self.arm = SimpleNamespace(num_joints=6)

    def get_state(self, request_feedback=True):
        """Return copies of (q, dq, torque) from the streamed six-axis feedback."""
        return self.policy.get_joint_state()

    @property
    def arm_control_mode(self):
        return self.policy.arm_control_mode
