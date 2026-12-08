"""Example 7's import and lifecycle contract on memory-backed RS motors."""

import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from rebot_policyik_sdk.actuator import RebotArm
from rebot_policyik_sdk.controllers import RebotArmEndPose
from rebot_policyik_sdk.kinematics import joint_to_pose
from test_policyik_sdk import Motor


class ExampleSeven(unittest.TestCase):
    def test_state_pose_rejection_reach_and_exit(self):
        class FeedbackMotor(Motor):
            def get_state(self):
                st = super().get_state()
                st.vel, st.torq = 0., .25
                return st

        arm = RebotArm("rebotarm_rs.yaml")
        arm.policy._bus.channel = f"compat-{uuid4().hex}"
        motors = [FeedbackMotor(x) for x in np.deg2rad([1., 1.5, 1., -.7, .4, 1.7])]
        ctrl = RebotArmEndPose(arm)
        with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
            bus.return_value.add_robstride_motor.side_effect = lambda i, *_: motors[i - 1]
            self.assertFalse(ctrl.move_to_ik(0., 0., 0.))
            with ctrl:
                ctrl.start()
                q, dq, tau = arm.get_state()
                self.assertEqual(q.size, arm.arm.num_joints)
                np.testing.assert_array_equal(dq, np.zeros(6))
                np.testing.assert_array_equal(tau, np.full(6, .25))
                pos, rpy = joint_to_pose(q, config_path="rebotarm_rs.yaml")
                np.testing.assert_allclose(arm.policy.get_pose(), [*pos, *rpy], atol=1e-10)
                self.assertFalse(ctrl.move_to_ik(5., 0., 0.))
                self.assertTrue(all(m.enabled and not m.disabled for m in motors))
                # A new pose with nonzero wrist rotation, reachable from this start.
                q[0] += np.deg2rad(3.)
                pos, rpy = joint_to_pose(q, config_path="rebotarm_rs.yaml")
                self.assertTrue(ctrl.move_to_ik(*pos, *rpy))
                self.assertIsNone(ctrl.last_error)
            self.assertTrue(arm.policy.homed_and_disabled)
            self.assertTrue(all(m.disabled for m in motors))
