"""Offline contract checks for both bundled six-dimensional PPO policies."""

import unittest
from unittest.mock import patch

import numpy as np
import pinocchio as pin
import torch

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import load_config
from rebot_policyik_sdk.motion import PlannedMotion
from rebot_policyik_sdk.motion_planner import rotation_error


class PosePolicy(unittest.TestCase):
    def test_rejects_position_and_cross_arm_models_before_connecting(self):
        dm = load_config("rebotarm_dm.yaml")
        rs = load_config("rebotarm_rs.yaml")
        with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
            for path in (dm.actor, rs.pose_actor):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "metadata"):
                    PolicyIK(config_path="rebotarm_dm.yaml", pose_actor_path=path)
            bus.from_dm_serial.assert_not_called()

    def test_all_six_error_directions_and_zero(self):
        for name, sign in (("dm", 1), ("rs", -1)):
            arm = PolicyIK(config_path=f"rebotarm_{name}.yaml")
            q = sign * np.deg2rad([68.71, -89.28, -52.49, -36.95, 68.71, -.15])
            p, guard = arm._policy, arm._geometry.guard
            p.reset(q)
            guard.tcp_at(q)
            jac = guard.task_jacobian(True)
            np.testing.assert_array_equal(p.pose_step(jac, np.zeros(6), np.zeros(6)), np.zeros(6))
            for axis, direction in enumerate(np.eye(6)):
                with self.subTest(arm=name, axis=axis):
                    error = direction * .003
                    plus = p.pose_step(jac, error, np.zeros(6))
                    minus = p.pose_step(jac, -error, np.zeros(6))
                    self.assertLess(np.linalg.norm(error - jac @ plus), np.linalg.norm(error))
                    np.testing.assert_allclose(minus, -plus, atol=1e-8)
                    np.testing.assert_array_equal(p.reference, q)

    def test_pose_actor_output_controls_the_reference_without_dls_fallback(self):
        arm = PolicyIK(config_path="rebotarm_dm.yaml")
        p = arm._policy
        q = np.deg2rad([68.71, -89.28, -52.49, -36.95, 68.71, -.15])
        p.reset(q)
        xyz, rot, _ = p.fk(q)
        target = pin.exp3(np.array([.03, 0., 0.])) @ rot
        m = PlannedMotion(arm._geometry, p, [q, q], .2, xyz, target)
        m.fine = True
        with patch.object(p, "pose_actor", return_value=torch.zeros(1, 6)) as actor, \
                patch.object(p, "advance", side_effect=AssertionError("position policy called")), \
                patch("numpy.linalg.solve", side_effect=AssertionError("DLS called")):
            m.advance(.01, 1., q, np.zeros(6), xyz, rot, .001, interpolate_fine=True)
            actor.assert_called_once()
            obs = actor.call_args.args[0]
            self.assertEqual(tuple(obs.shape), (1, 60))
            self.assertFalse(m.fine_streaming)
            np.testing.assert_array_equal(p.reference, q)
            actor.return_value = torch.full((1, 6), float("nan"))
            with self.assertRaises(ValueError):
                m.advance(.01, 1.04, q, np.zeros(6), xyz, rot, .001, interpolate_fine=True)
            np.testing.assert_array_equal(p.reference, q)

    def test_orientation_only_and_combined_pose_with_lag(self):
        for name, sign in (("dm", 1), ("rs", -1)):
            arm = PolicyIK(config_path=f"rebotarm_{name}.yaml")
            p = arm._policy
            for offset in ([0., 0., 0.], [.0015, -.0015, .0015]):
                with self.subTest(arm=name, offset=offset):
                    q = sign * np.deg2rad([68.71, -89.28, -52.49, -36.95, 68.71, -.15])
                    p.reset(q)
                    xyz, rot, _ = p.fk(q)
                    goal = xyz + offset
                    target = pin.exp3(np.deg2rad([1.5, .5, -.5])) @ rot
                    m = PlannedMotion(arm._geometry, p, [q, q], .2, goal, target, fine_speed=np.deg2rad(5.))
                    m.segment.elapsed = m.segment.duration
                    v = np.zeros(6)
                    for tick in range(600):
                        xyz, rot, _ = p.fk(q)
                        m.advance(.01, tick * .01, q, v, xyz, rot, .001, interpolate_fine=True)
                        if m.done:
                            break
                        for _ in range(2):
                            m.stream_fine(.005, q, v)
                            v = 22 * (p.reference - q)
                            q += .005 * v
                    self.assertTrue(m.done)
                    self.assertGreater(m.policy_evaluations, 0)
                    self.assertLessEqual(np.linalg.norm(xyz - goal), .001)
                    self.assertLessEqual(np.linalg.norm(rotation_error(target, rot)), np.deg2rad(1.))


class DMPoseBlend(unittest.TestCase):
    """Exercise the two clocks without opening a serial connection."""

    def setUp(self):
        self.arm = PolicyIK(config_path="rebotarm_dm.yaml")
        self.p = self.arm._policy
        self.end = np.deg2rad([68.71, -89.28, -52.49, -36.95, 68.71, -.15])
        self.start = self.end.copy()
        self.start[0] -= .02
        self.goal, self.rot, _ = self.p.fk(self.end)
        self.lag = np.array([.005, 0., 0., 0., 0., 0.])

    def tail(self, *, enabled=True, intermediate=False, xyz_only=False):
        self.p.reset(self.start)
        path = [self.start, self.end]
        if intermediate:
            path.append(self.end)
        motion = PlannedMotion(self.arm._geometry, self.p, path, .08, self.goal,
                               None if xyz_only else self.rot, pose_blend=enabled)
        for _ in range(67):
            motion.stream_path(.005, self.p.reference, np.zeros(6))
        self.arm._motion = motion
        self.arm._goal = self.goal
        self.arm._tolerance = .001
        self.arm._deadline = np.inf
        return motion

    def feedback(self, m, tick, lag, speed=0.):
        arm = self.arm
        arm._previous_q = m.segment.reference - lag
        arm._velocity = np.full(6, speed)
        arm._xyz, arm._rotation, _ = self.p.fk(arm._previous_q)
        arm._advance_motion(.01, tick * .01, sending=False)

    def test_nominal_travel_is_excluded_and_trimmed_endpoint_bias_preserved(self):
        m = self.tail()
        self.goal[2] += .0002
        nominal, rot, _ = self.p.fk(m.segment.reference)
        with patch.object(self.p, "pose_step", wraps=self.p.pose_step) as actor:
            for i in range(6):
                self.feedback(m, i, self.lag)
            actor.assert_called_once()
            expected = np.r_[nominal - self.arm._xyz + [0., 0., .0002],
                             .1 * rotation_error(rot, self.arm._rotation)]
            np.testing.assert_allclose(actor.call_args.args[1], expected, atol=1e-8)
        self.assertTrue(m.traversing and m.fine_streaming)
        self.assertGreater(m.blend_lead, 0.)
        np.testing.assert_array_equal(self.p.reference, m.segment.reference)

    def test_fusion_gates_and_fallback(self):
        for opts, lag, speed in [
            (dict(enabled=False), self.lag, 0.), (dict(xyz_only=True), self.lag, 0.),
            (dict(intermediate=True), self.lag, 0.), ({}, self.lag, .08),
            ({}, np.zeros(6), 0.), ({}, 4 * self.lag, 0.), ({}, .5 * self.lag, 0.)
        ]:
            with self.subTest(opts=opts, speed=speed, lag=lag):
                m = self.tail(**opts)
                for i in range(10):
                    self.feedback(m, i, lag, speed)
                self.assertFalse(m.fine_streaming)
                self.assertEqual(m.policy_evaluations, 0)

    def test_pose_and_derivatives_flow_through_the_last_path_send(self):
        from rebot_policyik_sdk.motion import MAX_JOINT_ACCEL
        m = self.tail()
        arm = self.arm
        old_v, _ = arm._tracking_derivatives()
        tick = 0
        while m.traversing:
            if tick % 2 == 0:
                self.feedback(m, tick // 2, self.lag)
            previous = self.p.reference.copy()
            arm._advance_motion(.005, tick * .005, sending=True)
            v, a = arm._tracking_derivatives()
            path_v, path_a = m.segment.derivatives()
            np.testing.assert_allclose(v, path_v + m.ramp.velocity, atol=1e-12)
            np.testing.assert_allclose(a, path_a + m.ramp.acceleration, atol=1e-12)
            self.assertLessEqual(np.max(abs(self.p.reference - previous)), .005 * m.speed)
            self.assertLessEqual(np.max(abs(v)), m.speed)
            self.assertLessEqual(np.max(abs(a)), MAX_JOINT_ACCEL)
            self.assertLessEqual(np.max(abs(v - old_v)), MAX_JOINT_ACCEL * .005)
            old_v = v.copy()
            tick += 1
            self.assertLess(tick, 100)
        self.assertTrue(m.fine and m.fine_streaming)
        self.assertGreater(m.blend_updates, 1)
        self.assertGreater(np.linalg.norm(old_v), 0.)
        self.assertGreater(self.p.reference[0], self.end[0])
        self.assertGreater(np.linalg.norm(self.p.last_action), 0.)
        updates = m.policy_evaluations
        for i in range(5):
            self.feedback(m, tick // 2 + i, self.lag)
        self.assertGreater(m.policy_evaluations, updates)  # no second settle interval

    def test_fused_sample_blocked_before_reference_commit(self):
        from rebot_policyik_sdk.motion import MotionRejected
        m = self.tail()
        for i in range(6):
            self.feedback(m, i, self.lag)
        self.assertTrue(m.fine_streaming)
        previous = self.p.reference.copy()
        with patch.object(m.geometry, "check_step", side_effect=MotionRejected("blocked")):
            with self.assertRaisesRegex(MotionRejected, "blocked"):
                m.stream_path(.005, self.arm._previous_q, np.zeros(6))
        np.testing.assert_array_equal(self.p.reference, previous)

    def test_rotational_lag_only_and_blend_trace(self):
        from rebot_policyik_sdk.controller import _MoveTrace
        m = self.tail()
        lag = np.zeros(6)
        lag[5] = np.deg2rad(1.8)
        with patch.object(self.p, "pose_step", wraps=self.p.pose_step) as actor:
            for i in range(6):
                self.feedback(m, i, lag)
            actor.assert_called_once()
            error = actor.call_args.args[1]
            self.assertLess(np.linalg.norm(error[:3]), .001)
            self.assertAlmostEqual(np.linalg.norm(error[3:]), .1 * lag[5], places=7)
        q = self.arm._previous_q
        trace = _MoveTrace(q, self.p.reference, self.arm._xyz, self.arm._rotation, np.zeros(6), None)
        trace.motion = m
        m.stream_path(.005, q, np.zeros(6))
        trace.record_send(1., self.p.reference, q, self.arm._tracking_derivatives()[0], np.zeros(6), None)
        report = trace.report(self.goal, self.rot)
        self.assertEqual(report["blend_updates"], 1)
        self.assertAlmostEqual(report["blend_lead_ms"], 1000 * m.blend_lead)
        self.assertEqual(report["fine_handoff"][0]["phase"], "blend")

    def test_dwell_cannot_start_while_blended_ramp_is_moving(self):
        m = self.tail()
        for i in range(6):
            self.feedback(m, i, self.lag)
        for i in range(27):
            if i % 2 == 0:
                self.feedback(m, 6 + i // 2, self.lag)
            m.stream_path(.005, self.arm._previous_q, np.zeros(6))
        self.assertTrue(m.fine and m.fine_streaming)
        q = self.end
        for i in range(40):
            m.advance(.01, 1. + i * .01, q, np.zeros(6), self.goal, self.rot, .001, interpolate_fine=True)
            if m.fine_streaming:
                self.assertIsNone(m.goal_hold_since)
            if m.done:
                break
            for _ in range(2):
                m.stream_fine(.005, q, np.zeros(6))
        self.assertTrue(m.done)
        self.assertGreater(i, 20)
        self.assertLess(np.linalg.norm(self.p.fk(self.p.reference)[0] - self.goal), .001)
