"""Joint-limit workspace checks for the simulated TCP."""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("mujoco") and find_spec("gymnasium"), "requires the simulation environment")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        from rebot_policyik.env import ReachEnv
        from rebot_policyik.workspace import workspace_excludes

        self.env = ReachEnv()
        self.env.reset(seed=3)
        self.addCleanup(self.env.close)
        self.excludes = workspace_excludes

    def test_target_above_base_is_outside_even_with_seven_cm_tolerance(self):
        env = self.env
        before = [a.copy() for a in (env.data.qpos, env.data.qvel, env.reference, env.tcp.xpos, env.goal)]
        self.assertTrue(self.excludes(env, [0., 0., .3], .07, max_cells=12000))
        for initial, actual in zip(before, (env.data.qpos, env.data.qvel, env.reference, env.tcp.xpos, env.goal)):
            np.testing.assert_array_equal(initial, actual)

    def test_known_fk_targets_and_inconclusive_checks_are_allowed(self):
        import mujoco

        env = self.env
        probe = mujoco.MjData(env.model)
        rng = np.random.default_rng(401)
        for _ in range(8):
            probe.qpos[env.q_idx] = rng.uniform(env.command_low, env.command_high)
            mujoco.mj_kinematics(env.model, probe)
            self.assertFalse(self.excludes(env, probe.site("tcp").xpos, .001))
        self.assertFalse(self.excludes(env, [0., 0., .3], .001, max_cells=1))
