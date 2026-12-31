"""Offline gripper assembly, swept-envelope and contact regressions."""
from importlib.util import find_spec
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.motion_planner import GEOM_PADDING

MODELS = Path(__file__).resolve().parents[1] / "models"
RAD_PER_M = 118.110641345


class GripperModels(unittest.TestCase):
    def test_dm_finger_and_pinion_limits(self):
        folder = MODELS / "dm"
        robot = ET.parse(folder / "b601_dm.urdf")
        for side, travel in (("left", [0., .05]), ("right", [-.05, 0.])):
            limit = robot.find(f"joint[@name='finger_{side}']/limit")
            self.assertEqual([float(limit.get(k)) for k in ("lower", "upper", "effort", "velocity")],
                             [*travel, 32., .024])
        pinion = robot.find("joint[@name='pinion_joint']/limit")
        self.assertEqual(float(pinion.get("effort")), 0.)
        self.assertAlmostEqual(float(pinion.get("velocity")), .024 * RAD_PER_M)

        for scene in ("dm_arm.xml", "dm_reach.xml"):
            m = mj.MjModel.from_xml_path(str(folder / scene))
            self.assertEqual(m.numeric("finger_force_limit").data[0], 32.)
            self.assertEqual(m.numeric("finger_speed_limit").data[0], .024)
            if scene == "dm_reach.xml":
                servo = m.actuator("finger_servo")
                np.testing.assert_array_equal(servo.ctrlrange, [0., .05])
                np.testing.assert_array_equal(servo.forcerange, [-64., 64.])
            else:
                self.assertEqual(m.nu, 6)

    @unittest.skipUnless(find_spec("gymnasium"), "simulation dependencies")
    def test_reset_sets_pinion_phase_before_the_first_step(self):
        from rebot_policyik.env import GRIPPER_OPENING, ReachEnv

        for arm in ("dm", "rs"):
            with self.subTest(arm=arm):
                env = ReachEnv(arm=arm)
                self.addCleanup(env.close)
                env.reset(seed=0)
                self.assertEqual(env.data.time, 0.)
                self.assertAlmostEqual(env.data.joint("pinion_joint").qpos[0], GRIPPER_OPENING * RAD_PER_M)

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

    def test_pinion_teeth_mesh_with_both_racks(self):
        import coal
        import pinocchio as pin

        for arm in ("dm", "rs"):
            with self.subTest(arm=arm):
                path = MODELS / arm / f"b601_{arm}.urdf"
                joint = ET.parse(path).find("joint[@name='pinion_joint']")
                slide = "finger_left" if arm == "dm" else "gripper_joint1"
                self.assertEqual(joint.find("mimic").get("joint"), slide)
                self.assertEqual(float(joint.find("mimic").get("multiplier")), RAD_PER_M)
                self.assertEqual(float(joint.find("mimic").get("offset")), 0.)
                self.assertAlmostEqual(float(joint.find("limit").get("upper")), .05 * RAD_PER_M)
                robot = pin.buildModelFromUrdf(str(path))
                visual = pin.buildGeomFromUrdf(robot, str(path), pin.GeometryType.VISUAL,
                                               package_dirs=[str(path.parent)])
                data, placed = robot.createData(), pin.GeometryData(visual)
                q = pin.neutral(robot)
                indices = {Path(obj.meshPath).stem: i for i, obj in enumerate(visual.geometryObjects)}

                def shape(stem):
                    i = indices[stem]
                    pose = placed.oMg[i]
                    return visual.geometryObjects[i].geometry, coal.Transform3s(pose.rotation, pose.translation)

                gear = "colored_gripper_pinion_seeed_yellow" if arm == "dm" else "step_gripper_pinion_fastener_steel"
                rack = "colored_{}_finger_rack_metal" if arm == "dm" else "step_gripper_{}_anodized_silver"
                # Check the real STL surfaces. The enclosed gear has no collision hull.
                request = coal.DistanceRequest()
                request.gjk_tolerance = 1e-12
                for travel in np.linspace(0, .05, 81):
                    q[6:] = travel, -travel if arm == "dm" else travel, travel * RAD_PER_M
                    pin.updateGeometryPlacements(robot, data, visual, placed, q)
                    for side in ("left", "right"):
                        gap = coal.distance(*shape(gear), *shape(rack.format(side)), request, coal.DistanceResult())
                        self.assertGreater(gap, 0, (side, travel))
                        self.assertLess(gap, .00015, (side, travel))

    def test_motion_tracks_both_slides_without_independent_gear_control(self):
        for file, sign in (("rs/reach.xml", 1), ("dm/dm_reach.xml", -1)):
            with self.subTest(scene=file):
                m = mj.MjModel.from_xml_path(str(MODELS / file))
                d = mj.MjData(m)
                self.assertEqual(m.nu, 7)
                pinion = m.joint("pinion_joint")
                np.testing.assert_array_equal(pinion.axis, [-1, 0, 0])
                self.assertNotIn(pinion.id, m.actuator_trnid[:, 0])
                self.assertEqual(m.equality("rack_pinion").data[1], RAD_PER_M)
                angle = d.joint("pinion_joint").qpos
                d.qpos[:6] = np.deg2rad([0, sign*45, sign*60, 0, 0, 0])
                d.ctrl[:6] = d.qpos[:6]
                mj.mj_forward(m, d)
                for opening in (.05, 0., .025):
                    d.ctrl[-1] = opening
                    for _ in range(600):
                        d.qfrc_applied[:6] = d.qfrc_bias[:6]
                        mj.mj_step(m, d)
                        self.assertEqual(d.ncon, 0)
                        slides = list(d.qpos[6:9]) if sign == 1 else [d.qpos[6], -d.qpos[7]]
                        # The two racks must stay phased even on a full-speed reversal.
                        self.assertLess(max(abs(x - angle[0] / RAD_PER_M) for x in slides[-2:]), 1e-5)
                        slides.append(angle[0] / RAD_PER_M)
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
                else:
                    fingers = ("finger_left", "finger_right")
                d.joint("pinion_joint").qpos[0] = .028 * m.equality("rack_pinion").data[1]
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
