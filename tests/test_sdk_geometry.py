"""Compare the packaged swept geometry with the original RS meshes in world coordinates."""
from pathlib import Path
import unittest

import numpy as np


class PackagedCollisionModel(unittest.TestCase):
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
