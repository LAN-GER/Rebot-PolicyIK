"""Offline checks for two-stage RS fits, including the 13 -> 14 handoff."""

from pathlib import Path
import runpy
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from rs_fixture import BIAS, WEIGHTS, fitted_model, synthetic_profile

from rebot_policyik_sdk.dynamics import CalibratedDynamics, identification_digest
from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.mit_autotune import estimate_initial_mit
from rebot_policyik_sdk.rs_tracking import load_urdf_ripple


class RSIdentification(unittest.TestCase):
    def setUp(self):
        self.profile = synthetic_profile(self)
        self.cfg = load_config(self.profile)
        self.path = self.cfg.gravity_urdf

    def test_preflight_reports_small_j2_excess_without_changing_limits(self):
        from rebot_policyik.hardware_shadow import _format_limit_failure
        from rebot_policyik.sdk_shadow_plant import replay

        q = np.zeros(6)
        q[1] = np.deg2rad(-.2)
        samples = [dict(q_rad=q.tolist()) for _ in range(120)]
        for index in (41, 69, 86):
            samples[index]["q_rad"][1] = np.deg2rad(-.200195886)
        setup, trace, fault = replay(samples, self.cfg.actor, config_path=self.profile)
        self.assertEqual(fault, "measured_joints_outside_limits")
        self.assertFalse(trace)
        axis, = setup["outside_joint_details"]
        self.assertEqual((axis["joint"], axis["outside_frames"]), (2, 3))
        message = _format_limit_failure(axis, len(samples))
        for part in ("-0.200196", "-0.200000", "3/120", "0.000196°"):
            self.assertIn(part, message)

    def test_two_stage_feedforward(self):
        dynamics = CalibratedDynamics(self.path)
        base = np.deg2rad([0., 45., 60., 0., 0., 0.])
        neutral = np.zeros(6)
        model = fitted_model(self.path)
        data = model.createData()
        v = np.array([.25, -.3, .4, .06, -.1, .3])
        a = np.array([.6, -.2, -.45, .65, -.3, .8])
        # Evaluate the reference dynamics with gravity disabled independently.
        motion = model.copy()
        motion.gravity.linear[:] = 0.
        expected = pin.rnea(motion, motion.createData(), base, v, a).copy()
        for q in (base, neutral):
            reg = pin.computeJointTorqueRegressor(model, data, q, neutral, neutral)
            gravity = reg[:, [11, 12, 21, 22, 31, 32, 41, 42, 51, 52]] @ WEIGHTS + BIAS
            np.testing.assert_allclose(dynamics.gravity(q), gravity, atol=1e-10, rtol=0)
            np.testing.assert_allclose(dynamics.compute(q, base, v, a), gravity + expected,
                                       atol=1e-10, rtol=0)
        self.assertTrue(all(j.armature == 0 for j in estimate_initial_mit(self.cfg).joints))

    def _set_gravity_columns(self, columns, frame="step"):
        tree = ET.parse(self.path)
        ext = tree.find("rebot_identification")
        if frame is None:
            ext.attrib.pop("static_frame", None)
        else:
            ext.set("static_frame", frame)
        ext.find("static_idx_g").text = " ".join(map(str, columns))
        ext.set("sha256", identification_digest(tree.getroot(), ext))
        tree.write(self.path, encoding="utf-8")

    def test_step_gravity_keeps_exported_column_and_weight_order(self):
        q = np.deg2rad([12., 45., 65., -20., 15., 30.])
        zero = np.zeros(6)
        model = fitted_model(self.path)
        reg = pin.computeJointTorqueRegressor(model, model.createData(), q, zero, zero).copy()
        # Use Hopcan's non-sorted pivot order and the corresponding Pinocchio columns.
        expected = reg[:, [51, 31, 52, 21, 12, 41, 22, 32, 42, 11]] @ WEIGHTS + BIAS
        for a, pin_a in ((14, 32), (19, 43)):
            for b, pin_b in ((17, 41), (23, 53)):
                with self.subTest(pivots=(a, b)):
                    self._set_gravity_columns([21, 13, 22, 9, 6, b, 10, a, 18, 5])
                    dyn = CalibratedDynamics(self.path)
                    np.testing.assert_array_equal(dyn.static_fit[0],
                                                  [51, 31, 52, 21, 12, pin_b, 22, pin_a, 42, 11])
                    np.testing.assert_allclose(dyn.gravity(q), expected, atol=1e-12, rtol=0)

    def test_invalid_gravity_columns_are_rejected_even_with_valid_checksum(self):
        for a, b, frame in ((14, 14, "step"), (14, 19, "step"), (17, 23, "step"),
                            (14, 24, "step"), (19, 23, None), (14, 17, "unknown")):
            with self.subTest(pivots=(a, b), frame=frame):
                self._set_gravity_columns([5, 6, 9, 10, 13, a, b, 18, 21, 22], frame)
                with self.assertRaisesRegex(ValueError, "Unexpected RS"):
                    CalibratedDynamics(self.path)

    def test_ripple_write_preserves_fit_and_detects_later_corruption(self):
        example = Path(__file__).resolve().parents[1] / "examples/13_ripple_calibrate.py"
        write = runpy.run_path(str(example))["_write_ripple_urdf"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "arm.urdf"
            copyfile(self.path, path)
            q = np.deg2rad([10., 45., 65., 5., 20., 30.])
            expected = CalibratedDynamics(path).gravity(q)
            write(path, {0: dict(order=126, cos_nm=.25, sin_nm=.1)})
            np.testing.assert_array_equal(CalibratedDynamics(path).gravity(q), expected)
            self.assertEqual(load_urdf_ripple(path).joint_harmonics(0), [(126., .25, .1)])
            self.assertEqual(path.with_suffix(".urdf.bak").read_bytes(), self.path.read_bytes())
            tree = ET.parse(path)
            tree.find("rebot_identification/static_offset").text = "0 0 0 0 0 0"
            tree.write(path)
            with self.assertRaisesRegex(ValueError, "checksum"):
                CalibratedDynamics(path)

    def test_shadow_uses_fitted_gravity_without_canceling_motion_or_payload(self):
        import mujoco
        from rebot_policyik.sdk_shadow_plant import Plant

        q0 = np.zeros(6)
        empty = Plant(q0, q0, self.cfg.rate, self.cfg)
        loaded = Plant(q0, q0, self.cfg.rate, self.cfg, payload_kg=.1)
        dyn = CalibratedDynamics(self.path)
        for q in (q0, np.deg2rad([0., 45., 60., 0., 0., 0.])):
            for velocity in (q0, np.array([.25, -.3, .4, .06, -.1, .3])):
                for plant in (empty, loaded):
                    plant.data.qpos[:] = q
                    plant.data.qvel[:] = velocity
                    mujoco.mj_forward(plant.model, plant.data)
                    plant._motor_load()
                ripple = empty.ripple(q) if empty.ripple is not None else 0.
                np.testing.assert_allclose(
                    empty.data.qfrc_bias - empty.data.qfrc_applied,
                    dyn.compute(q, q, velocity, q0) + ripple, atol=1e-9, rtol=0)
                np.testing.assert_allclose(loaded.data.qfrc_applied, empty.data.qfrc_applied, atol=1e-10)
                self.assertGreater(np.linalg.norm(loaded.data.qfrc_bias - empty.data.qfrc_bias), .01)
        # The fused correction is also needed before Example 13 has written any harmonics.
        empty.ripple = None
        empty.data.qpos[:] = q0
        empty.data.qvel[:] = 0.
        mujoco.mj_forward(empty.model, empty.data)
        empty._motor_load()
        np.testing.assert_allclose(empty.data.qfrc_bias - empty.data.qfrc_applied,
                                   dyn.gravity(q0), atol=1e-9, rtol=0)
