"""Verify that installed hardware control consumes the specified project config."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG


class HardwareConfiguration(unittest.TestCase):
    def test_selector_resolves_profiles_relative_to_its_location(self):
        from rebot_policyik_sdk.hardware_config import load_config
        with TemporaryDirectory() as tmp:
            selector = Path(tmp) / "rebotarm.yaml"
            for arm in ("rs", "dm"):
                profile = DEFAULT_CONFIG.parent / f"rebotarm_{arm}.yaml"
                nested = Path(tmp) / f"device_{arm}.yaml"
                raw = yaml.safe_load(profile.read_text())
                raw["urdf"] = str(profile.parent / raw["urdf"])
                nested.write_text(yaml.safe_dump(raw))
                selector.write_text(f"hardware_yaml: {nested.name}")
                cfg = load_config(selector)
                self.assertEqual(cfg.arm, arm)
                self.assertTrue(cfg.actor.is_file())
                self.assertTrue(cfg.collision_model.is_file())

    def test_device_profile_and_relative_model_are_used_before_connect(self):
        profile = yaml.safe_load((DEFAULT_CONFIG.parent / "rebotarm_rs.yaml").read_text())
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
