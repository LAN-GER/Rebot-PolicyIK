"""Offline gripper assembly, swept-envelope and contact regressions."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.motion_planner import GEOM_PADDING

MODELS = Path(__file__).resolve().parents[1] / "models"


class GripperModels(unittest.TestCase):
    def test_dm_racks_and_floor_clearance(self):
        folder = MODELS / "dm"
        robot = ET.parse(folder / "b601_dm.urdf")
        for side in ("left", "right"):
            finger = robot.find(f"link[@name='finger_{side}_link']")
            meshes = [folder / m.get("filename") for m in finger.findall("visual/geometry/mesh")]
            self.assertIn(folder / f"meshes/visual/colored_{side}_finger_rack_metal.stl", meshes)
            surface = folder / finger.find("collision/geometry/mesh").get("filename")
            self.assertTrue(surface.read_bytes()[84:] == b"".join(m.read_bytes()[84:] for m in meshes))

        q = np.deg2rad([0, -117.415, -35.983, -62.36, 63.301, -71.598])
        geometry = PolicyIK(config_path="rebotarm_dm.yaml")._geometry
        for planner in (geometry.planner, geometry.guard):
            planner.sync()
            self.assertTrue(planner.valid(q))
            self.assertEqual(GEOM_PADDING, .00075)
            # A nearby posture with actual palm-floor contact must still fail.
            lower = q.copy()
            lower[1] = np.deg2rad(-119.)
            self.assertFalse(planner.valid(lower))
            self.assertTrue(any(planner.model.geom("floor").id in c.geom
                                for c in planner.blocking_contacts()))

    def test_rs_closed_wordmarks_and_step_hulls(self):
        m = mj.MjModel.from_xml_path(str(MODELS / "rs/reach.xml"))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        self.assertEqual(sum(1 for i in range(m.ngeom) if m.geom_contype[i]
                             and m.geom(i).name.startswith("gripper_")), 113)
        palm = d.body("gripper_end")
        for side, sign in (("left", -1), ("right", 1)):
            mesh = m.mesh(f"step_gripper_{side}_wordmark_black")
            g, = np.flatnonzero(m.geom_dataid == mesh.id)
            start = mesh.vertadr[0]
            local = m.mesh_vert[start:start + mesh.vertnum[0]]
            world = local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            distances = sign * ((world - palm.xpos) @ palm.xmat.reshape(3, 3)[:, 1])
            self.assertGreater(distances.min(), 0)
            self.assertLess(distances.min(), .00005)
            for part in ("front", "rear"):
                pad = m.geom(f"gripper_{side}_{part}_pad_collision")
                self.assertEqual(pad.margin[0], .00015)

    def test_motion_tracks_both_slides_without_independent_gear_control(self):
        for file, sign in (("rs/reach.xml", 1), ("dm/dm_reach.xml", -1)):
            with self.subTest(scene=file):
                m = mj.MjModel.from_xml_path(str(MODELS / file))
                d = mj.MjData(m)
                self.assertEqual(m.nu, 7)
                d.qpos[:6] = np.deg2rad([0, sign*45, sign*60, 0, 0, 0])
                d.ctrl[:6] = d.qpos[:6]
                mj.mj_forward(m, d)
                for opening in (.05, 0., .025):
                    d.ctrl[-1] = opening
                    for _ in range(600):
                        d.qfrc_applied[:6] = d.qfrc_bias[:6]
                        mj.mj_step(m, d)
                        self.assertEqual(d.ncon, 0)
                        if sign == 1:
                            slides = [*d.qpos[6:9], d.qpos[9]/118.110641345]
                        else:
                            slides = [d.qpos[6], -d.qpos[7]]
                        self.assertLess(max(slides) - min(slides), .00015)
                    np.testing.assert_allclose(slides, opening, atol=.00005)
                    self.assertFalse(d.warning.number.any())

    def test_grasp_and_release_45_mm_cube(self):
        for file, sign in (("rs/reach.xml", 1), ("dm/dm_reach.xml", -1)):
            with self.subTest(scene=file):
                spec = mj.MjSpec.from_file(str(MODELS / file))
                cube = spec.worldbody.add_body(name="cube")
                cube.add_freejoint(name="cube_joint")
                cube.add_geom(name="cube_surface", type=mj.mjtGeom.mjGEOM_BOX, size=[.0225]*3,
                              mass=.045, friction=[3.5, .08, .01], solref=[.002, 1],
                              solimp=[.99, .995, .0005, .5, 2])
                m = spec.compile()
                m.opt.timestep = .001
                d = mj.MjData(m)
                d.ctrl[:6] = d.qpos[:6] = np.deg2rad([0, sign*45, sign*60, 0, 0, 0])
                if sign == 1:
                    fingers = ("joint_left", "joint_right")
                    d.joint("joint7").qpos[0] = .028
                    d.joint("pinion_joint").qpos[0] = .028 * m.equality("rack_pinion").data[1]
                else:
                    fingers = ("finger_left", "finger_right")
                left, right = (d.joint(j).qpos for j in fingers)
                left[0], right[0] = .028, sign * .028
                mj.mj_forward(m, d)
                palm = d.body("gripper_end" if sign == 1 else "end_link")
                pose = d.joint("cube_joint").qpos
                pose[:3] = palm.xpos + palm.xmat.reshape(3, 3) @ [-.032, 0, 0]
                pose[3:] = palm.xquat
                mj.mj_forward(m, d)

                def advance(target, steps):
                    d.ctrl[-1] = target
                    for _ in range(steps):
                        d.qfrc_applied[:6] = d.qfrc_bias[:6]
                        mj.mj_step(m, d)

                advance(0., 1400)
                self.assertAlmostEqual(left[0] + sign * right[0], .045, delta=.0005)
                self.assertLess(np.linalg.norm((pose[:3] - palm.xpos) @ palm.xmat.reshape(3, 3)
                                               - [-.032, 0, 0]), .004)
                height = pose[2]
                advance(.05, 180)
                self.assertLess(pose[2], height - .10)
