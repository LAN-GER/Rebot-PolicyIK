"""Regressions for the actual B601-RS collision geometry and staged controller."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("mujoco", "ompl", "gymnasium")), "simulation dependencies")
class MotionTests(unittest.TestCase):
    def setUp(self):
        from rebot_policyik.env import ReachEnv
        from rebot_policyik.hybrid import HybridMotion

        self.env = ReachEnv(precision=True, servo_feedback=True, comparison_servo=True, tolerance=.001)
        self.env.reset(seed=0)
        self.motion = HybridMotion(self.env, lambda obs: np.zeros(6), seed=91000)
        self.addCleanup(self.env.close)

    def test_rrt_detours_around_a_blocked_joint_segment(self):
        p = self.motion.planner
        p.sync()
        start = np.array([.42409, 2.39131, 1.89535, -.93546, 1.20349, -.27032])
        end = np.array([2.09681, 1.86974, .64547, .89035, -1.21837, .35188])
        self.assertTrue(p.valid(start) and p.valid(end))
        self.assertFalse(p.edge_valid(start, end))
        path = p.path_to(start, [end])
        self.assertIsNotNone(path)
        self.assertGreater(len(path), 2)
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], end)
        for a, b in zip(path, path[1:]):
            self.assertTrue(p.edge_valid(a, b))

    def test_rejection_sends_no_motion_and_accepts_next_goal(self):
        env, motion = self.env, self.motion
        q = env.data.qpos.copy()
        with patch.object(motion.planner, "path_to") as solve:
            self.assertFalse(motion.begin([0, 0, .3]))
            self.assertEqual(motion.failure, "unreachable")
            solve.assert_not_called()
            solve.return_value = None
            self.assertFalse(motion.begin([.46, .03, .36]))
            self.assertEqual(motion.failure, "no_exact_path")
        self.assertEqual(env.data.time, 0.)
        np.testing.assert_array_equal(env.data.qpos, q)
        self.assertTrue(motion.begin([.46, .03, .36]))
        with patch.object(motion, "safe_action", return_value=False):
            self.assertIsNone(motion.step())
        self.assertEqual(motion.failure, "motion_guard")
        self.assertEqual(env.data.time, 0.)
        np.testing.assert_array_equal(env.data.qpos, q)

    def test_continuous_goals_use_the_actor_then_hold(self):
        import torch
        from rebot_policyik.sim_xyz import ACTOR

        env, motion = self.env, self.motion
        actor = torch.jit.load(str(ACTOR)).eval()
        motion.actor = lambda obs: actor(torch.from_numpy(obs[None])).numpy()[0]
        with torch.inference_mode():
            for xyz in ([.46, .03, .36], [-.1679559, -.012525, .3996063]):
                before = env.data.qpos.copy()
                self.assertTrue(motion.begin(xyz), motion.failure)
                np.testing.assert_array_equal(env.data.qpos, before)
                for _ in range(450):
                    result = motion.step()
                    self.assertIsNone(motion.failure)
                    if result is not None:
                        self.assertFalse(result[2])
                    if motion.phase == "hold":
                        break
                self.assertEqual(motion.phase, "hold")
                self.assertGreater(motion.handoff_mm, 1.)
                self.assertGreater(motion.fine_steps, 0)
                for _ in range(30):
                    self.assertIsNotNone(motion.step())
                    self.assertLessEqual(env.error, .001)
