"""Verify that installed hardware control consumes the specified project config."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG


class HardwareConfiguration(unittest.TestCase):
    def test_device_profile_and_relative_model_are_used_before_connect(self):
        profile = yaml.safe_load(DEFAULT_CONFIG.read_text())
        with TemporaryDirectory() as tmp, patch("rebot_policyik_sdk.rs_bus.Controller") as driver:
            folder = Path(tmp)
            (folder / "arm.urdf").write_bytes((DEFAULT_CONFIG.parent / profile["urdf"]).read_bytes())
            profile.update(channel="can1", urdf="arm.urdf", rate=450)
            profile["joints"][0].update(motor_id=10, kp=43, kd=2.5)
            path = folder / "arm.yaml"
            path.write_text(yaml.safe_dump(profile))
            arm = PolicyIK(config_path=path)
            self.assertEqual((arm._bus.channel, arm._bus.rate), ("can1", 450))
            motor = arm._bus.joints[0]
            self.assertEqual((motor.motor_id, motor.kp, motor.kd), (10, 43, 2.5))

            profile["joints"][1]["motor_id"] = 10
            path.write_text(yaml.safe_dump(profile))
            with self.assertRaisesRegex(ValueError, "unique CAN motor ID"):
                PolicyIK(config_path=path)
            driver.assert_not_called()
