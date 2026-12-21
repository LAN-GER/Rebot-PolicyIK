"""Offline validation of the identified, six-joint SDK plant."""

import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import pinocchio as pin

from rebot_policyik.sdk_shadow_plant import Plant
from rebot_policyik.sim_pose import simulate
from rebot_policyik_sdk.hardware_config import load_config


class IdentifiedPlant(unittest.TestCase):
    def test_mass_matrix_and_gravity_match_calibration_including_tool(self):
        for name, sign in (("rs", 1), ("dm", -1)):
            with self.subTest(arm=name):
                cfg = load_config(f"rebotarm_{name}.yaml")
                plant = Plant(np.zeros(6), np.zeros(6), cfg.rate, cfg)
                dynamics = plant.dynamics
                rigid = pin.buildModelFromUrdf(str(cfg.gravity_urdf))
                data = rigid.createData()
                self.assertEqual(plant.model.nv, 6)
                self.assertAlmostEqual(plant.model.opt.timestep * plant.substeps, 1. / cfg.rate)
                for q in (np.deg2rad(cfg.home_deg), sign * np.array([-.72, 1.2, .67, .3, -.6, .1])):
                    plant.data.qpos[:] = q
                    mujoco.mj_forward(plant.model, plant.data)
                    inertia = np.empty((6, 6))
                    mujoco.mj_fullM(plant.model, inertia, plant.data.qM)
                    expected = pin.crba(rigid, data, q) + np.diag(dynamics.armature)
                    np.testing.assert_allclose(inertia, expected, atol=1e-10)
                    np.testing.assert_allclose(plant.data.qfrc_bias,
                                               pin.computeGeneralizedGravity(rigid, data, q), atol=1e-10)

    def test_physical_friction_and_cogging_are_independent_of_feedforward_scales(self):
        from dataclasses import replace

        for name in ("rs", "dm"):
            with self.subTest(arm=name):
                cfg = replace(load_config(f"rebotarm_{name}.yaml"), ripple_scale=0., friction_scale=0.)
                q = np.deg2rad(cfg.home_deg)
                plant = Plant(q, np.zeros(6), cfg.rate, cfg)
                v = np.array([.01, -.05, .07, -.12, .3, -.6])
                plant.data.qvel[:] = v
                plant._motor_load()
                self.assertGreater(np.linalg.norm(plant.data.qfrc_applied), .01)
                np.testing.assert_allclose(plant.data.qfrc_applied, -plant.ripple(q))
                dyn = plant.dynamics
                np.testing.assert_allclose(plant.model.dof_frictionloss, dyn.model.friction)
                np.testing.assert_allclose(plant.model.dof_damping, dyn.model.damping)

    def test_rs_blend_on_loaded_pose_does_not_restart_the_reference(self):
        with patch("rebot_policyik_sdk.rs_bus.RSBus.connect", side_effect=AssertionError("real bus")):
            staged, blended = [simulate("rebotarm_rs.yaml", [.3] * 3, .1, blend=enabled)
                               for enabled in (False, True)]
        self.assertEqual(staged["blend_updates"], 0)
        self.assertGreater(staged["reference_restarts"], 0)
        self.assertGreater(blended["blend_updates"], 0)
        self.assertEqual(blended["reference_restarts"], 0)
        self.assertLess(blended["post_path_peak_command_step_deg_s"], staged["post_path_peak_command_step_deg_s"])
        self.assertLessEqual(blended["position_mm"], 1.)
        self.assertLessEqual(blended["rotation_deg"], 1.)

    def test_dm_blend_on_loaded_pose_does_not_restart_the_reference(self):
        with patch("rebot_policyik_sdk.rs_bus.DMBus.connect", side_effect=AssertionError("real bus")):
            staged, blended = [simulate("rebotarm_dm.yaml", [.3] * 3, .25, blend=enabled)
                               for enabled in (False, True)]
        self.assertEqual(staged["blend_updates"], 0)
        self.assertGreater(staged["reference_restarts"], 0)
        self.assertGreater(blended["blend_updates"], 0)
        self.assertEqual(blended["reference_restarts"], 0)
        self.assertLess(blended["post_path_peak_command_step_deg_s"], staged["post_path_peak_command_step_deg_s"])
        self.assertLessEqual(blended["position_mm"], 1.)
        self.assertLessEqual(blended["rotation_deg"], 1.)
