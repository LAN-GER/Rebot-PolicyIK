"""Compare the packaged swept geometry with the original RS meshes in world coordinates."""
from pathlib import Path
import unittest

import numpy as np


class PackagedCollisionModel(unittest.TestCase):
    def test_step_revision_and_pre_step_actor_use_distinct_frames(self):
        import pinocchio as pin
        from rebot_policyik_sdk.hardware_config import load_config
        from rebot_policyik_sdk.kinematics import arm_model, legacy_dm_reference, legacy_rs_reference, matches_training_fk
        from rebot_policyik_sdk.weights import load_actor

        for arm in ("rs", "dm"):
            config = load_config(f"rebotarm_{arm}.yaml")
            model = arm_model(config.urdf)
            self.assertEqual((model.nq, model.nv), (8, 8))
            self.assertFalse(model.existJointName("pinion_joint"))
            _, metadata = load_actor(config.actor, arm)
            checks = metadata["fk_checks"]
            if arm == "dm":
                self.assertIsNone(legacy_rs_reference(model))
                legacy_dm = legacy_dm_reference(model)
                self.assertTrue(matches_training_fk(legacy_dm, config.frame, checks))
                self.assertFalse(matches_training_fk(model, config.frame, checks))
                np.testing.assert_allclose(model.jointPlacements[6].rotation,
                                           pin.rpy.rpyToMatrix(0., np.pi/2, 0.), atol=1e-14)
                model.jointPlacements[5].translation[0] += 1e-4
                self.assertIsNone(legacy_dm_reference(model))
                continue
            legacy = legacy_rs_reference(model)
            self.assertIsNotNone(legacy)
            self.assertTrue(matches_training_fk(legacy, config.frame, checks))
            self.assertFalse(matches_training_fk(model, config.frame, checks))
            np.testing.assert_array_equal(model.jointPlacements[1].translation, [0, 0, .075])
            np.testing.assert_array_equal(model.lowerPositionLimit[1:3], [0, 0])
            data = model.createData()
            pin.framesForwardKinematics(model, data, pin.neutral(model))
            frame = data.oMf[model.getFrameId(config.frame)]
            np.testing.assert_allclose(frame.translation, [.30171, 0., .2177461339178548], atol=1e-12)
            model.jointPlacements[1].translation[0] += 1e-4
            self.assertIsNone(legacy_rs_reference(model))

    def test_bundled_rs_calibration_matches_arm_frames_and_limits(self):
        import pinocchio as pin
        from rebot_policyik_sdk.hardware_config import load_config
        from rebot_policyik_sdk.kinematics import arm_model
        from rebot_policyik_sdk.rs_tracking import load_urdf_ripple

        config = load_config("rebotarm_rs.yaml")
        kin = arm_model(config.urdf)
        fit = pin.buildModelFromUrdf(str(config.gravity_urdf))
        self.assertEqual(list(fit.names)[1:], list(kin.names)[1:7])
        np.testing.assert_array_equal(fit.lowerPositionLimit, kin.lowerPositionLimit[:6])
        np.testing.assert_array_equal(fit.upperPositionLimit, kin.upperPositionLimit[:6])
        for i in range(1, 7):
            np.testing.assert_allclose(fit.jointPlacements[i].homogeneous,
                                       kin.jointPlacements[i].homogeneous, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fit.frames[fit.getFrameId("end_link")].placement.homogeneous,
                                   kin.frames[kin.getFrameId(config.frame)].placement.homogeneous,
                                   atol=1e-12, rtol=0)
        ripple = load_urdf_ripple(config.gravity_urdf)
        for i, scale in enumerate(config.ripple_scale):
            if isinstance(scale, tuple):
                self.assertEqual(len(scale), len(ripple.joint_harmonics(i)), f"RS J{i + 1}")

    def test_links_and_full_finger_travel(self):
        import mujoco
        import rebot_policyik_sdk

        root = Path(__file__).resolve().parents[1]
        source = mujoco.MjModel.from_xml_path(str(root / "models/rs/reach.xml"))
        packed = mujoco.MjModel.from_xml_path(str(Path(rebot_policyik_sdk.__file__).parent / "models/rs/rs_collision.xml"))
        ref, test = mujoco.MjData(source), mujoco.MjData(packed)
        q = [.42409, 2.39131, 1.89535, -.93546, 1.20349, -.27032]
        ref.qpos[:6] = test.qpos[:6] = q
        directions = np.vstack([np.eye(3), -np.eye(3), np.random.default_rng(231).normal(size=(24, 3))])
        directions /= np.linalg.norm(directions, axis=1)[:, None]

        def supports(model, data):
            result = {}
            for g in range(model.ngeom):
                mesh = model.geom_dataid[g]
                if mesh < 0 or not model.geom_contype[g]:
                    continue
                i = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[i:i + model.mesh_vertnum[mesh]]
                rotation = data.geom_xmat[g].reshape(3, 3)
                name = model.geom(g).name or model.body(model.geom_bodyid[g]).name
                result[name] = np.max(vertices @ (rotation.T @ directions.T), axis=0) + directions @ data.geom_xpos[g]
            return result

        mujoco.mj_kinematics(packed, test)
        bounds = supports(packed, test)
        for fraction in (0., .5, 1.):
            for j in ("joint_left", "joint_right"):
                ref.joint(j).qpos[0] = fraction * source.joint(j).range[1]
            mujoco.mj_kinematics(source, ref)
            reference = supports(source, ref)
            self.assertEqual(reference.keys(), bounds.keys())
            for name, original in reference.items():
                if name.startswith(("gripper_left_", "gripper_right_")):
                    self.assertTrue(np.all(original <= bounds[name] + 1e-6), name)
                else:
                    np.testing.assert_allclose(bounds[name], original, atol=1e-6, rtol=0, err_msg=name)

    def test_urdf_and_simulation_share_frames_gravity_and_joint_limits(self):
        import mujoco
        import pinocchio as pin
        from rebot_policyik_sdk.hardware_config import load_config

        for arm in ("rs", "dm"):
            with self.subTest(arm=arm):
                config = load_config(f"rebotarm_{arm}.yaml")
                urdf = config.urdf.resolve()
                robot = pin.buildModelFromUrdf(str(urdf))
                kin = robot.createData()
                scene = urdf.with_name("reach.xml" if arm == "rs" else "dm_arm.xml")
                model = mujoco.MjModel.from_xml_path(str(scene))
                data = mujoco.MjData(model)
                for kind in (pin.GeometryType.VISUAL, pin.GeometryType.COLLISION):
                    geometry = pin.buildGeomFromUrdf(robot, str(urdf), kind, package_dirs=[str(urdf.parent)])
                    self.assertTrue(all(Path(obj.meshPath).is_file() for obj in geometry.geometryObjects))
                    self.assertGreaterEqual(len(geometry.geometryObjects), 10)
                limits = model.jnt_range[:6].T
                np.testing.assert_allclose(limits, [robot.lowerPositionLimit[:6], robot.upperPositionLimit[:6]])
                for fraction in (.0, .25, .75):
                    q = pin.neutral(robot)
                    q[:6] = (1 - fraction) * limits[0] + fraction * limits[1]
                    data.qpos[:6] = q[:6]
                    mujoco.mj_forward(model, data)
                    pin.framesForwardKinematics(robot, kin, q)
                    frame = kin.oMf[robot.getFrameId(config.frame)]
                    np.testing.assert_allclose(data.site("tcp").xpos, frame.translation, atol=1e-9)
                    np.testing.assert_allclose(data.site("tcp").xmat.reshape(3, 3), frame.rotation, atol=1e-9)
                    gravity = pin.computeGeneralizedGravity(robot, kin, q)
                    np.testing.assert_allclose(data.qfrc_bias[:6], gravity[:6], atol=1e-6)
