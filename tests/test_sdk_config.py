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

    def test_dm_dynamics_profile_uses_pos_vel_and_allows_wrapper_override(self):
        from rebot_policyik_sdk.hardware_config import load_config

        cfg = load_config("rebotarm_dm_dynamics.yaml")
        self.assertEqual((cfg.arm, cfg.arm_control_mode), ("dm", "posvel"))
        self.assertEqual(cfg.gravity_urdf, (DEFAULT_CONFIG.parent / "dm_calibration/rebot_dm.urdf").resolve())
        self.assertEqual(cfg.dynamics_yaml, (DEFAULT_CONFIG.parent / "dm_calibration/joint_dynamics.yaml").resolve())
        arm = PolicyIK(config_path="rebotarm_dm_dynamics.yaml")
        self.assertEqual(arm.arm_control_mode, "posvel")
        self.assertIsNotNone(arm._bus.pos_vel_speed)

        guided = PolicyIK(config_path="rebotarm_dm_dynamics.yaml", hand_guiding=True)
        self.assertEqual(guided.arm_control_mode, "mit")
        self.assertEqual(guided._policy.feedforward.urdf_path, cfg.gravity_urdf)

        profile = DEFAULT_CONFIG.parent / "rebotarm_dm_dynamics.yaml"
        with TemporaryDirectory() as tmp:
            selector = Path(tmp) / "dm_mit.yaml"
            selector.write_text(yaml.safe_dump(dict(hardware_yaml=str(profile), arm_control_mode="mit")))
            self.assertEqual(load_config(selector).arm_control_mode, "mit")

            bad = Path(tmp) / "rs_posvel.yaml"
            bad.write_text(yaml.safe_dump(dict(hardware_yaml=str(DEFAULT_CONFIG.parent / "rebotarm_rs.yaml"),
                                               arm_control_mode="posvel")))
            with self.assertRaisesRegex(ValueError, "Unsupported RS arm_control_mode"):
                load_config(bad)

    def test_dm_tracking_gains_reach_mit_packets(self):
        from time import monotonic
        from unittest.mock import Mock
        from rebot_policyik_sdk.hardware_config import load_config
        from rebot_policyik_sdk.rs_bus import DMBus

        profile = DEFAULT_CONFIG.parent / "rebotarm_dm_dynamics.yaml"
        with TemporaryDirectory() as tmp:
            selector = Path(tmp) / "dm.yaml"
            kp = [118, 119, 120, 17, 18, 19]
            kd = [7, 8, 9, 1.5, 2, 2.5]
            selector.write_text(yaml.safe_dump(dict(hardware_yaml=str(profile), tracking_gains=dict(kp=kp, kd=kd))))
            bus = DMBus(load_config(selector))
            bus.enabled = [Mock() for _ in range(6)]
            bus.send([0.] * 6, [0.] * 6, monotonic())
            for motor, p, d in zip(bus.enabled, kp, kd):
                motor.send_mit.assert_called_once_with(0., 0., p, d, 0.)

    def test_calibration_directory_uses_the_current_pair(self):
        from rebot_policyik_sdk.hardware_config import load_config
        from shutil import copyfile

        profile = DEFAULT_CONFIG.parent / "rebotarm_rs.yaml"
        source = load_config("rebotarm_rs_dynamics.yaml")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "exports"
            folder.mkdir()
            selector = root / "device.yaml"
            selector.write_text(yaml.safe_dump(dict(hardware_yaml=str(profile), calibration_dir="exports",
                                                    rs_tracking="auto")))
            urdf = folder / "latest.urdf"
            copyfile(source.gravity_urdf, urdf)
            params = folder / "rs_joint_dynamics.yml"
            with self.assertRaisesRegex(ValueError, "found none"):
                load_config(selector)
            copyfile(source.dynamics_yaml, params)
            cfg = load_config(selector)
            self.assertEqual((cfg.gravity_urdf, cfg.dynamics_yaml), (urdf, params))
            self.assertEqual(cfg.rs_tracking, source.rs_tracking)

            raw = yaml.safe_load(params.read_text())
            for row in raw["joints"]:
                row["torque_offset_nm"] = 0.01
                row["torque_ripple"] = dict(harmonic_order=126.0, cos_nm=0.1, sin_nm=0.2)
            params.write_text(yaml.safe_dump(raw))
            self.assertEqual(load_config(selector).rs_tracking, "full_dynamic_ripple")

            del raw["joints"][0]["torque_ripple"]
            params.write_text(yaml.safe_dump(raw))
            with self.assertRaisesRegex(ValueError, "Incomplete.*joint1"):
                load_config(selector)
            for row in raw["joints"]:
                row.pop("torque_ripple", None)
                row.pop("torque_offset_nm")
            params.write_text(yaml.safe_dump(raw))
            self.assertEqual(load_config(selector).rs_tracking, "full_dynamic")
            copyfile(params, folder / "old.yaml")
            with self.assertRaisesRegex(ValueError, "old.yaml"):
                load_config(selector)
