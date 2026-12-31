"""Offline B601-RS collision regressions with the Seeed STEP parts."""

from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from rebot_policyik_sdk import MotionRejected, PolicyIK
from rebot_policyik_sdk.motion_planner import GEOM_PADDING
from rebot_policyik_sdk.servo_io import CONTROL_DT


class RSClearance(unittest.TestCase):
    def setUp(self):
        self.arm = PolicyIK(config_path="rebotarm_rs.yaml")
        self.g = self.arm._geometry

    def test_rs_models_match_finger_limits_and_step_parts(self):
        folder = Path(__file__).resolve().parents[1] / "models/rs"
        urdf = ET.parse(folder / "b601_rs.urdf")
        for name in ("gripper_joint1", "gripper_joint2"):
            limits = urdf.find(f"joint[@name='{name}']/limit")
            self.assertEqual([float(limits.get(k)) for k in ("lower", "upper", "effort", "velocity")],
                             [0., .05, 32., .024])
        pinion = urdf.find("joint[@name='pinion_joint']")
        self.assertAlmostEqual(float(pinion.find("limit").get("velocity")),
                               .024 * float(pinion.find("mimic").get("multiplier")))
        for entry in ("rs_arm.xml", "reach.xml", "rs_collision.xml"):
            m = mj.MjModel.from_xml_path(str(folder / entry))
            self.assertEqual(m.numeric("finger_force_limit").data[0], 32.)
            self.assertEqual(m.numeric("finger_speed_limit").data[0], .024)
            if entry != "rs_collision.xml":
                np.testing.assert_array_equal(m.actuator("joint7_servo").forcerange, [-64., 64.])
            for name, count in (("link2", 110), ("link5", 25)):
                idx = np.flatnonzero((m.geom_bodyid == m.body(name).id) & (m.geom_contype != 0))
                self.assertEqual(len(idx), count)
                self.assertTrue(all(m.geom(i).name.startswith(name + "_") for i in idx))
            d = mj.MjData(m)
            d.qpos[:6] = np.deg2rad([1, 1.5, 1, -.7, .4, 1.7])
            d.qpos[3] -= .0403  # A wrist lag that intersects the motor housing.
            mj.mj_forward(m, d)
            self.assertTrue(any({m.body(i).name for i in m.geom_bodyid[c.geom]} == {"link2", "link5"}
                                and c.dist < 0 for c in d.contact))

    def test_zero_stays_clear_but_a_small_wrist_rotation_can_block(self):
        g = self.g
        q = np.zeros(6)
        np.testing.assert_array_equal(g.home, q)
        g.check_hold(q, q)
        for p in (g.guard, g.planner):
            self.assertTrue(p.valid(q))
            self.assertAlmostEqual(min(c.dist for c in p.probe.contact) * 1000, .793, delta=.002)
            self.assertTrue(all(p.contact_margin(c) == .0005 for c in p.probe.contact))
            self.assertFalse(list(p.blocking_contacts()))
            self.assertTrue(p.valid(np.deg2rad([0, 0, 0, -.269, 0, 0])))
            self.assertFalse(p.valid(np.deg2rad([0, 0, 0, -.270, 0, 0])))
            self.assertTrue(all(0 < c.dist < .0005 for c in p.blocking_contacts()))
        near = np.deg2rad([0, 0, 0, -.28, 0, 0])
        with self.assertRaisesRegex(RuntimeError, r"link2 ↔ link5 .*margin=0\.500 mm"):
            g.check_hold(near, q)
        with self.assertRaisesRegex(MotionRejected, "velocity projection"):
            g.check_step(q, q, q, near / CONTROL_DT)

    def test_previous_misses_and_other_body_pairs(self):
        g = self.g
        self.assertEqual(GEOM_PADDING, .00075)
        # Zero-based rows of a 30k scan within the SDK command range.
        # The Seeed 6c41810 visual triangles confirmed all 53 intersections.
        rows = np.random.default_rng(31337).uniform(np.r_[g.command_low, 0.],
                                                    np.r_[g.command_high, .05], (30000, 7))
        intersections = (
            267, 523, 568, 924, 2550, 2845, 2977, 4093, 4788, 5345, 5713, 6263, 6381, 6760,
            7063, 7258, 7357, 7654, 7818, 7854, 9107, 9138, 14380, 14520, 14963, 15914, 16060,
            16340, 16380, 16786, 17136, 17955, 18122, 18676, 19139, 19414, 19666, 20173, 21161,
            21290, 21740, 22885, 23114, 24052, 24873, 26653, 26831, 27030, 27156, 27237, 27327,
            27738, 29692,
        )
        for p in (g.guard, g.planner):
            for i in intersections + (1233, 5942, 7611, 10754, 12568, 27901, 29875):
                self.assertFalse(p.valid(rows[i, :6]), i)
                gaps = [c.dist for c in p.blocking_contacts() if p.contact_margin(c) == .0005]
                self.assertTrue(gaps, i)
                self.assertLess(min(gaps), 0 if i in intersections else .0005, i)
            # Between 0.5 and 1.5 mm, including a Link2 fastener at row 6416.
            for i in (4125, 6416, 10520, 14454, 22936, 24915, 25238, 27419, 28804):
                self.assertTrue(p.valid(rows[i, :6]), i)
            # Palm/Link2, wrist, finger/floor and Link5/floor retain all padding.
            for i, margin in ((89, .0015), (98, .0015), (271, .00165), (22323, .0015)):
                self.assertFalse(p.valid(rows[i, :6]), i)
                c = min(p.blocking_contacts(), key=lambda contact: contact.dist)
                self.assertTrue(.0005 < c.dist < margin, i)
                self.assertAlmostEqual(p.contact_margin(c), margin)
