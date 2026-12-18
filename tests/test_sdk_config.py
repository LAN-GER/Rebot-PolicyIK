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
                raw["calibration_dir"] = str(profile.parent / raw["calibration_dir"])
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
            profile.update(channel="can1", urdf="arm.urdf", rate=450,
                           calibration_dir=str(DEFAULT_CONFIG.parent / profile["calibration_dir"]))
            profile["joints"][0].update(motor_id=10, kp=43, kd=2.5)
            path = folder / "arm.yaml"
            path.write_text(yaml.safe_dump(profile))
            arm = PolicyIK(config_path=path)
            self.assertEqual((arm._bus.channel, arm._bus.rate), ("can1", 450))
            motor = arm._bus.joints[0]
            self.assertEqual((motor.motor_id, motor.kp, motor.kd), (10, 43, 2.5))

            no_cal = dict(profile)
            no_cal.pop("calibration_dir")
            path.write_text(yaml.safe_dump(no_cal))
            with self.assertRaisesRegex(ValueError, "calibration_dir"):
                PolicyIK(config_path=path)

            profile["joints"][1]["motor_id"] = 10
            path.write_text(yaml.safe_dump(profile))
            with self.assertRaisesRegex(ValueError, "unique CAN motor ID"):
                PolicyIK(config_path=path)
            driver.assert_not_called()

    def test_dm_profile_uses_mit_and_rejects_pos_vel(self):
        from rebot_policyik_sdk.hardware_config import load_config

        cfg = load_config("rebotarm_dm.yaml")
        self.assertEqual((cfg.arm, cfg.arm_control_mode), ("dm", "mit"))
        self.assertEqual(cfg.gravity_urdf, (DEFAULT_CONFIG.parent / "dm_calibration/reBot-DevArm_identified.urdf").resolve())
        self.assertIsNone(cfg.dynamics_yaml)
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        self.assertEqual(arm.arm_control_mode, "mit")
        self.assertEqual(arm._policy.feedforward.urdf_path, cfg.gravity_urdf)

        guided = PolicyIK(config_path="rebotarm_dm.yaml", hand_guiding=True)
        self.assertEqual(guided.arm_control_mode, "mit")
        self.assertEqual(guided._policy.feedforward.urdf_path, cfg.gravity_urdf)

        with TemporaryDirectory() as tmp:
            for arm_name in ("dm", "rs"):
                bad = Path(tmp) / f"{arm_name}_posvel.yaml"
                bad.write_text(yaml.safe_dump(dict(hardware_yaml=str(DEFAULT_CONFIG.parent / f"rebotarm_{arm_name}.yaml"),
                                                   arm_control_mode="posvel")))
                with self.assertRaisesRegex(ValueError, f"Unsupported {arm_name.upper()} arm_control_mode"):
                    load_config(bad)

    def test_dm_positive_zero_tolerance_limits_are_joint_specific(self):
        from rebot_policyik_sdk.hardware_config import load_config

        profile = yaml.safe_load((DEFAULT_CONFIG.parent / "rebotarm_dm.yaml").read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dm.yaml"
            for joint, maximum in ((2, 2), (3, 3)):
                key = f"j{joint}_positive_zero_tolerance_deg"
                path.write_text(yaml.safe_dump({**profile, key: maximum + .001}))
                with self.subTest(joint=joint), self.assertRaisesRegex(ValueError, key):
                    load_config(path)

    def test_dm_tracking_gains_reach_mit_packets(self):
        from time import monotonic
        from unittest.mock import Mock
        from rebot_policyik_sdk.hardware_config import load_config
        from rebot_policyik_sdk.rs_bus import DMBus

        profile = DEFAULT_CONFIG.parent / "rebotarm_dm.yaml"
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

    def test_calibration_directory_uses_single_urdf_for_rs(self):
        import xml.etree.ElementTree as ET
        from shutil import copyfile
        from rebot_policyik_sdk.hardware_config import load_config

        profile = DEFAULT_CONFIG.parent / "rebotarm_rs.yaml"
        source = load_config("rebotarm_rs.yaml")
        self.assertIsNone(source.dynamics_yaml)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "exports"
            folder.mkdir()
            selector = root / "device.yaml"
            selector.write_text(yaml.safe_dump(dict(hardware_yaml=str(profile), calibration_dir="exports",
                                                    rs_tracking="auto")))
            with self.assertRaisesRegex(ValueError, "found none"):
                load_config(selector)
            urdf = folder / "latest.urdf"
            copyfile(source.gravity_urdf, urdf)
            cfg = load_config(selector)
            self.assertEqual((cfg.gravity_urdf, cfg.dynamics_yaml), (urdf, None))
            self.assertEqual(cfg.rs_tracking, "full_dynamic_ripple")

            # Strip all <torque_ripple> tags -> auto falls back to full_dynamic, explicit ripple errors.
            tree = ET.fromstring(urdf.read_text(encoding="utf-8"))
            for jnode in tree.findall("joint"):
                for old in list(jnode.findall("torque_ripple")):
                    jnode.remove(old)
            urdf.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(tree, encoding="unicode") + "\n",
                            encoding="utf-8")
            self.assertEqual(load_config(selector).rs_tracking, "full_dynamic")
            selector_rip = root / "device_ripple.yaml"
            selector_rip.write_text(yaml.safe_dump(dict(hardware_yaml=str(profile), calibration_dir="exports",
                                                        rs_tracking="full_dynamic_ripple")))
            with self.assertRaisesRegex(ValueError, "torque_ripple"):
                load_config(selector_rip)

            # Malformed <harmonic> attribute is rejected.
            j1 = next(j for j in tree.findall("joint") if j.attrib.get("name") == "joint1")
            node = ET.SubElement(j1, "torque_ripple", offset_nm="0.0")
            ET.SubElement(node, "harmonic", order="126", cos_nm="0.1")
            urdf.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(tree, encoding="unicode") + "\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete.*joint1"):
                load_config(selector)

            # A second URDF in calibration_dir is rejected.
            copyfile(source.gravity_urdf, urdf)
            copyfile(urdf, folder / "old.urdf")
            with self.assertRaisesRegex(ValueError, "old.urdf"):
                load_config(selector)
