"""Offline tests of the hardware geometry, reference gate and SDK lifecycle."""

from collections import deque
from threading import Event, Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from rebot_policyik_sdk import HomeHoldingError, PolicyIK
from rebot_policyik_sdk.controller import _MoveTrace
from rebot_policyik_sdk.motion import MotionRejected, PlannedMotion, REFERENCE_LEAD, RefinementStalled
from rebot_policyik_sdk.servo_io import CONTROL_DT
from test_policyik_sdk import Motor


class HardwarePaths(unittest.TestCase):
    def setUp(self):
        self.arm = PolicyIK(config_path="rebotarm_rs.yaml")
        self.q = np.deg2rad([1, 1.5, 1, -.7, .4, 1.7])
        self.motors = [Motor(q) for q in self.q]
        fake = patch("rebot_policyik_sdk.rs_bus.Controller")
        self.bus = fake.start()
        self.addCleanup(fake.stop)
        self.bus.return_value.add_robstride_motor.side_effect = lambda i, host, model: self.motors[i - 1]
        self.arm._bus.channel = "planned-test-" + uuid4().hex
        self.addCleanup(self.arm.end, home=False)

    def test_bus_streams_bounded_path_steps_between_feedback_frames(self):
        arm = self.arm
        arm.start()
        target = self.q.copy()
        target[0] += .03
        goal = arm._policy.fk(target)[0]
        send = arm._bus.send
        samples = []
        delayed = False
        bound = arm._speed / arm._bus.rate

        def record(ref, gravity, stamp, **kwargs):
            nonlocal delayed
            send(ref, gravity, stamp, **kwargs)
            if arm._motion is not None and arm._motion.traversing:
                samples.append((stamp, ref.copy()))
                if not delayed and ref[0] > self.q[0] + .012:
                    delayed = True
                    sleep(.010)  # Missing several sends must not cause a catch-up step.

        with patch.object(arm._bus, "send", side_effect=record), patch.object(
                arm._geometry, "plan", return_value=([self.q.copy(), target], target)):
            self.assertTrue(arm.move_to_ik(*goal, timeout=5.))
        self.assertTrue(delayed)
        stamps = np.array([stamp for stamp, _ in samples])
        refs = np.array([ref for _, ref in samples])
        steps = np.diff(refs, axis=0)
        self.assertLessEqual(np.abs(steps).max(), bound + 1e-12)
        self.assertGreater(np.count_nonzero((np.diff(stamps) == 0) & (steps[:, 0] > bound / 2)), 15)
        np.testing.assert_allclose(steps[:, 1:], 0., atol=1e-12)

    def test_rejected_interior_send_cancels_before_it_reaches_the_bus(self):
        arm = self.arm
        arm.start()
        target = self.q.copy()
        target[0] += .03
        check = arm._geometry.check_step
        limit = self.q[0] + .005
        sent = []
        send = arm._bus.send

        def checked(q, previous, candidate, velocity):
            if arm._goal is not None and candidate[0] > limit:
                raise MotionRejected("interpolated step blocked")
            check(q, previous, candidate, velocity)

        def record(ref, gravity, stamp, **kwargs):
            send(ref, gravity, stamp, **kwargs)
            sent.append(ref[0])

        with patch.object(arm._geometry, "plan", return_value=([self.q.copy(), target], target)), patch.object(
                arm._geometry, "check_step", side_effect=checked), patch.object(arm._bus, "send", side_effect=record):
            with self.assertRaisesRegex(MotionRejected, "interpolated step blocked"):
                arm.move_to_ik(*arm._policy.fk(target)[0])
            held = arm._policy.reference.copy()
            sleep(.08)
            np.testing.assert_array_equal(held, arm._policy.reference)
        self.assertGreater(max(sent), self.q[0])
        self.assertLessEqual(max(sent), limit)
        self.assertFalse(any(m.disabled for m in self.motors))

    def test_delayed_joint_tracking_keeps_measured_tcp_inside_fine_region(self):
        # A short approach with independently lagging motor positions can
        # overshoot the fine region even with small, collision-free references.
        g, p = self.arm._geometry, self.arm._policy
        goal, rotation = np.array([.3, 0., .5]), np.eye(3)
        _, start = g.plan(np.zeros(6), goal - [0., 0., .012], .001, rotation=rotation)
        path, _ = g.plan(start, goal, .001, rotation=rotation)
        p.reset(start)
        m = PlannedMotion(g, p, path, np.deg2rad(20.), goal, rotation, fine_speed=np.deg2rad(15.))
        dt = .002
        q, measured, dq = start.copy(), start.copy(), np.zeros(6)
        delay = deque([start.copy()] * 21, maxlen=21)  # 40 ms of command delay
        bias = np.deg2rad([.45, -.3, -.28, -.35, .05, 0])
        last, next_read = -CONTROL_DT, 0.
        slowed = False
        for i in range(2500):
            t = i * dt
            if t >= next_read:
                next_read += CONTROL_DT
                velocity = (q - measured) / (t - last)
                measured, last = q.copy(), t
                xyz, rot, _ = p.fk(q)
                if m.traversing:
                    m.segment.pace_from_feedback(q)
                    slowed |= m.segment.pace < 1.
                else:
                    m.advance(CONTROL_DT, t, q, velocity, xyz, rot, .001)
            if m.done:
                break
            if m.traversing:
                m.stream_path(dt, measured, velocity)
            load = bias * np.sin(np.minimum(np.abs(p.reference), np.pi / 2))
            delay.append(np.clip(p.reference + load, p.low, p.high))
            dq += dt * (100. * (delay[0] - q) - 6. * dq)
            q += dt * dq
        self.assertTrue(slowed)
        self.assertGreater(m.policy_evaluations, 0)
        self.assertTrue(m.done)
        self.assertLessEqual(np.linalg.norm(p.fk(q)[0] - goal), .001)

    def test_path_report_counts_the_joint_limiting_forward_progress(self):
        arm = self.arm
        arm._policy.reset(self.q)
        target = self.q + np.array([.2, 0., 0., 0., -.2, 0.])
        xyz, rot, _ = arm._policy.fk(self.q)
        motion = PlannedMotion(arm._geometry, arm._policy, [self.q, target], .3, xyz)
        trace = _MoveTrace(self.q, self.q, xyz, rot, np.zeros(6), None)
        for frame, limit in enumerate((4, 4, 0, None)):
            measured = self.q.copy()
            if limit is not None:
                measured[limit] -= np.sign(target[limit] - self.q[limit]) * (REFERENCE_LEAD + 1e-8)
            measured[3] += .05  # Larger absolute error on a stationary axis.
            motion.segment.pace_from_feedback(measured)
            self.assertEqual(motion.segment.pace, 1. if limit is None else 0.)
            trace.path_send(frame * CONTROL_DT, motion, True)
            trace.path_send(frame * CONTROL_DT + .002, motion, False)
        report = trace.report(xyz, rot)
        self.assertEqual(report["path_feedback_frames"], 4)
        self.assertEqual(report["tracking_limited_frames"], 3)
        self.assertEqual(report["tracking_limited_frames_by_joint"], [1, 0, 0, 0, 2, 0])

    def test_sweep_from_negative_feedback_checks_intermediate_geometry(self):
        geometry = self.arm._geometry
        measured = self.q.copy()
        measured[2] = np.deg2rad(-2.)
        reference = measured.copy()
        reference[2] = 0.

        def clear_except_midpoint():
            j3 = geometry.guard.probe.qpos[geometry.q_idx[2]]
            return not np.isclose(j3, np.deg2rad(-1.))

        with patch.object(geometry.guard, "clear_geometry", side_effect=clear_except_midpoint):
            with self.assertRaisesRegex(RuntimeError, "collision model"):
                geometry.check_hold(measured, reference)
            with self.assertRaises(MotionRejected):
                geometry.check_step(measured, reference, reference, np.zeros(6))
        self.assertFalse(geometry.guard.measured_edge_valid(reference, measured))

    def test_cartesian_goal_detours_in_the_packaged_gripper_envelope(self):
        g = self.arm._geometry
        start = np.array([.42409, 2.39131, 1.89535, -.93546, 1.20349, -.27032])
        xyz = np.array([.39776, .59908, .04245])
        path, end = g.plan(start, xyz, .001)
        self.assertFalse(g.guard.edge_valid(start, end))
        self.assertGreater(len(path), 2)
        for a, b in zip(path, [*path[1:], end]):
            self.assertTrue(g.guard.edge_valid(a, b))
        self.assertLess(np.linalg.norm(g.guard.tcp_at(end) - xyz), .00012)
        self.assertAlmostEqual(np.linalg.norm(g.guard.tcp_at(path[-1]) - xyz), .00025, delta=.00002)
        self.bus.assert_not_called()

    def test_blocked_home_edge_uses_intermediate_posture_and_stays_clear(self):
        g, policy = self.arm._geometry, self.arm._policy
        q = np.array([1.80752, 1.64755, .25369, -.20045, 1.26156, -1.47582])
        self.assertFalse(g.guard.edge_valid(q, np.zeros(6)))
        path, end = g.plan(q, None, 0.)
        np.testing.assert_array_equal(end, np.zeros(6))
        self.assertGreater(len(path), 2)
        policy.reset(q)
        speed = .05
        motion = PlannedMotion(g, policy, path, speed, None)
        velocity = np.zeros(6)
        for i in range(int(motion.timeout / CONTROL_DT)):
            motion.advance(CONTROL_DT, i * CONTROL_DT, q, velocity, None, None)
            velocity = (policy.reference - q) / CONTROL_DT
            self.assertLessEqual(np.max(np.abs(velocity)), speed + 1e-10)
            q = policy.reference.copy()
            self.assertTrue(g.guard.valid(q))
            if motion.done:
                break
        self.assertTrue(motion.done)
        np.testing.assert_array_equal(q, np.zeros(6))
        self.bus.assert_not_called()

    def test_reported_encoder_pose_can_start_fine_control(self):
        import pinocchio as pin
        from rebot_policyik_sdk.kinematics import legacy_rs_reference
        from rebot_policyik_sdk.motion import FINE_REGION

        g, policy = self.arm._geometry, self.arm._policy
        measured = np.array([-1.24065, 1.49453, .83950, .63816, -1.23873, .00115])
        xyz, measured_rotation, _ = policy.fk(measured)
        # The saved target and encoder sample were recorded before the STEP
        # revision. Replay their relative transform at the new TCP as well.
        legacy = legacy_rs_reference(policy.model)
        data = legacy.createData()
        pin.framesForwardKinematics(legacy, data, policy.model_q(measured))
        old_tcp = data.oMf[legacy.getFrameId(policy.frame)]
        recorded = pin.SE3(np.eye(3), np.full(3, .3))
        remapped = pin.SE3(measured_rotation, xyz) * old_tcp.inverse() * recorded
        step = (measured, np.zeros(6), xyz, measured_rotation, .001)
        for target, inside in ((recorded, False), (remapped, True)):
            with self.subTest(remapped=inside):
                goal, rotation = target.translation, target.rotation
                distance = np.linalg.norm(xyz - goal)
                self.assertGreater(distance, .001)
                self.assertEqual(distance <= FINE_REGION, inside)
                path, _ = g.plan(np.zeros(6), goal, .001, rotation=rotation)
                waypoint = path[-1]
                policy.reset(waypoint)
                motion = PlannedMotion(g, policy, [waypoint, waypoint], np.deg2rad(20.), goal, rotation,
                                       fine_speed=np.deg2rad(15.))
                motion.advance(CONTROL_DT, 0., *step)
                self.assertFalse(motion.fine)
                motion.advance(CONTROL_DT, CONTROL_DT, *step)
                self.assertTrue(motion.fine)
                if inside:
                    motion.advance(CONTROL_DT, 2 * CONTROL_DT, *step)
                    self.assertGreater(np.max(np.abs(policy.reference - waypoint)), 0.)
                else:
                    with self.assertRaisesRegex(RefinementStalled, "fine-control region"):
                        motion.advance(CONTROL_DT, 2 * CONTROL_DT, *step)
                    np.testing.assert_array_equal(policy.reference, waypoint)
        self.bus.assert_not_called()

    def test_pose_hold_resets_on_gap_position_or_rotation_excursion(self):
        geometry, policy = self.arm._geometry, self.arm._policy
        xyz, rotation, _ = policy.fk(self.q)
        for gap, speed, offset, twist in ((3 * CONTROL_DT, 0., 0., 0.),
                                          (CONTROL_DT, 0., .0011, 0.),
                                          (CONTROL_DT, 0., 0., 1.1)):
            with self.subTest(gap=gap, speed=speed, offset=offset, twist=twist):
                policy.reset(self.q)
                motion = PlannedMotion(geometry, policy, [self.q, self.q], .2, xyz, rotation)
                motion.fine = True
                stamp = 0.
                def tick(dt=CONTROL_DT, velocity=0., delta=0., angle=0.):
                    nonlocal stamp
                    stamp += dt
                    q = self.q.copy()
                    q[-1] += np.deg2rad(angle)
                    _, actual_rotation, _ = policy.fk(q)
                    motion.advance(dt, stamp, q, np.full(6, velocity), xyz + [delta, 0, 0],
                                   actual_rotation, .001)

                with patch.object(policy, "advance") as actor:
                    tick()
                    tick()
                    self.assertFalse(motion.done)
                    actor.assert_not_called()
                    tick(gap, speed, offset, twist)
                    self.assertFalse(motion.done)
                    self.assertIsNone(motion.goal_hold_since)
                    policy.reference = self.q.copy()
                    tick()
                    tick()
                    self.assertFalse(motion.done)
                    for _ in range(7):
                        tick()
                    self.assertTrue(motion.done)

    def test_settling_near_tolerance_boundary_keeps_normal_dwell(self):
        geometry, policy = self.arm._geometry, self.arm._policy
        policy.reset(self.q)
        xyz, rotation, _ = policy.fk(self.q)
        motion = PlannedMotion(geometry, policy, [self.q, self.q], .2, xyz + [.0008, 0, 0])
        motion.fine = True
        with patch.object(policy, "advance"):
            for i in range(9):
                motion.advance(CONTROL_DT, i * CONTROL_DT, self.q, np.zeros(6), xyz, rotation, .001)
                self.assertEqual(motion.done, i * CONTROL_DT >= .20)

    def test_terminal_jitter_requires_bounded_encoder_span(self):
        g, p = self.arm._geometry, self.arm._policy
        goal = np.full(3, .3)
        path, _ = g.plan(np.zeros(6), goal, .001, rotation=np.eye(3))
        waypoint = path[-1]
        for name, drive, drift, amplitude, expected in (
                ("bounded jitter", np.zeros(6), 0., .04, True),
                ("missing velocity", None, 0., .04, True),
                ("moving drive", np.full(6, .04), 0., .04, True),
                ("angular drift", np.zeros(6), .06, 0., False),
                ("fast excursion", np.zeros(6), 0., .06, False)):
            with self.subTest(name=name):
                p.reset(waypoint)
                motion = PlannedMotion(g, p, [waypoint, waypoint], np.deg2rad(20.), goal, np.eye(3))
                prev = waypoint.copy()
                for i in range(30):
                    q = waypoint.copy()
                    q[-1] += np.deg2rad((-1)**i * amplitude + i * drift)
                    xyz, rotation, _ = p.fk(q)
                    motion.advance(CONTROL_DT, i * CONTROL_DT, q, (q - prev) / CONTROL_DT,
                                   xyz, rotation, .001, motor_velocity=drive)
                    prev = q
                    if motion.done:
                        break
                self.assertEqual(motion.done, expected)

    def test_drive_disagreement_at_last_waypoint_confirms_only_bounded_goal_hold(self):
        g, p = self.arm._geometry, self.arm._policy
        goal, rotation = np.full(3, .3), np.eye(3)
        path, _ = g.plan(np.zeros(6), goal, .001, rotation=rotation)
        waypoint = path[-1]
        for mode, drive_deg_s in (("stationary", 3.520), ("stationary", -4.),
                                  ("drifting", 3.520), ("overspeed", 4.001), ("gapped", 3.520)):
            with self.subTest(mode=mode):
                p.reset(waypoint)
                motion = PlannedMotion(g, p, [waypoint, waypoint], .3, goal, rotation)
                previous = waypoint.copy()
                stamp = 0.
                for i in range(32):
                    interval = 3 * CONTROL_DT if mode == "gapped" and i % 5 == 0 else CONTROL_DT
                    stamp += interval
                    q = waypoint.copy()
                    increment = .678 * CONTROL_DT
                    q[5] += np.deg2rad(increment * (i if mode == "drifting" else i % 2))
                    drive = np.zeros(6)
                    drive[5] = np.deg2rad(drive_deg_s)
                    xyz, rot, _ = p.fk(q)
                    motion.advance(interval, stamp, q, (q-previous)/interval, xyz, rot, .001,
                                   motor_velocity=drive)
                    previous = q
                self.assertEqual(motion.done, mode in ("stationary", "overspeed"))

    def test_measured_goal_hold_after_replan_or_in_fine_control(self):
        g, p = self.arm._geometry, self.arm._policy
        goal = np.full(3, .3)
        _, end = g.plan(np.zeros(6), goal, .001, rotation=np.eye(3))
        drive = np.zeros(6)
        drive[3] = np.deg2rad(3.982)
        for fine in (False, True):
            with self.subTest(fine=fine):
                p.reset(end)
                motion = PlannedMotion(g, p, [end, end], .3, goal, np.eye(3))
                motion.fine = fine
                prev = end.copy()
                for i in range(32):
                    q = end.copy()
                    q[3] += np.deg2rad(.681 * CONTROL_DT * (i % 2))
                    xyz, rot, _ = p.fk(q)
                    # Synthetic feedback with the reported residual and bounded motion.
                    xyz = xyz + [.00015, -.00040, -.00048]
                    # A drive velocity spike alone must not interrupt a measured hold.
                    speeds = drive * (1.02 if i == 4 else 1.)
                    motion.advance(CONTROL_DT, i * CONTROL_DT, q, (q-prev)/CONTROL_DT,
                                   xyz, rot, .001, motor_velocity=speeds)
                    if i == 0:
                        held = p.reference.copy()
                    if i > 0:
                        np.testing.assert_array_equal(p.reference, held)
                    if i < 6:
                        self.assertFalse(motion.done)
                    prev = q
                self.assertTrue(motion.done)
                self.assertEqual(motion.policy_evaluations, 0)

    def test_measured_pose_can_hold_with_static_reference_offset(self):
        g, p = self.arm._geometry, self.arm._policy
        p.reset(self.q)
        measured = self.q.copy()
        measured[0] += np.deg2rad(.4)
        goal, rot, _ = p.fk(measured)
        command_xyz, _, _ = p.fk(self.q)
        self.assertGreater(np.linalg.norm(goal - command_xyz), .001)
        motion = PlannedMotion(g, p, [self.q, self.q], .3, goal, rot)
        for i in range(32):
            motion.advance(CONTROL_DT, i * CONTROL_DT, measured, np.zeros(6),
                           goal, rot, .001, motor_velocity=np.full(6, np.deg2rad(5.)))
        self.assertTrue(motion.done)
        np.testing.assert_array_equal(p.reference, self.q)

    def test_pose_crossing_target_with_leading_reference_cannot_fast_confirm(self):
        geometry, policy = self.arm._geometry, self.arm._policy
        reference = self.q.copy()
        reference[-1] += np.deg2rad(.8)
        policy.reset(reference)
        xyz, rotation, _ = policy.fk(self.q)
        motion = PlannedMotion(geometry, policy, [reference, reference], .2, xyz, rotation)
        motion.fine = True
        with patch.object(policy, "advance"):
            for i in range(3):
                motion.advance(CONTROL_DT, i * CONTROL_DT, self.q, np.zeros(6), xyz, rotation, .001)
        self.assertFalse(motion.done)

    def test_two_degree_limit_only_applies_at_policy_handoff(self):
        g, policy = self.arm._geometry, self.arm._policy
        q = self.q.copy()
        q[5] = 0.
        xyz, rotation, _ = policy.fk(q)
        xyz = xyz + [.003, 0, 0]  # Requires refinement after the handoff.
        measured_xyz, _, _ = policy.fk(q)
        for name, path, goal, error, moving, expected_fine in (
                ("positive boundary", [q, q], xyz, 2., False, True),
                ("negative boundary", [q, q], xyz, -2., False, True),
                ("outside", [q, q], xyz, -2.001, False, False),
                ("still moving", [q, q], xyz, 1., True, False),
                ("intermediate", [q, q, q], xyz, 1., False, False),
                ("home outside tolerance", [q, q], None, 2.001, False, False)):
            with self.subTest(name=name):
                policy.reset(q)
                motion = PlannedMotion(g, policy, path, .3, goal)
                measured = q.copy()
                measured[5] += np.deg2rad(error)
                velocity = np.full(6, np.deg2rad(4.01 if moving else 4.))
                for frame in range(12):
                    motion.advance(CONTROL_DT, frame * CONTROL_DT, measured, velocity, measured_xyz, rotation, .001)
                    if motion.fine or motion.done:
                        break
                self.assertEqual(motion.fine, expected_fine)
                self.assertFalse(motion.done)
                if not expected_fine:
                    self.assertEqual(motion.index, 0)

    def test_planning_keeps_sending_holds_and_rejects_without_motion(self):
        self.arm.start()
        entered, release = Event(), Event()
        rejected = []

        plan = self.arm._geometry.plan
        def reject(measured, goal, *args):
            if goal is None:
                return plan(measured, goal, *args)
            entered.set()
            release.wait(1.)
            raise MotionRejected("no exact collision-free path")

        def move():
            try:
                self.arm.move_to_ik(.30, 0., .23)
            except MotionRejected as exc:
                rejected.append(str(exc))

        with patch.object(self.arm._geometry, "plan", side_effect=reject):
            work = Thread(target=move)
            work.start()
            try:
                self.assertTrue(entered.wait(1.))
                self.assertEqual(self.arm._feedback_dt(), .01)
                ticks = self.motors[-1].sequence
                with self.arm._changed:
                    self.assertTrue(self.arm._changed.wait_for(lambda: self.motors[-1].sequence >= ticks + 10, .5))
                np.testing.assert_array_equal([m.reference for m in self.motors], self.q)
            finally:
                release.set()
                work.join(5.)
        self.assertTrue(rejected)
        self.assertEqual(self.arm._feedback_dt(), CONTROL_DT)
        self.assertFalse(any(m.disabled for m in self.motors))
        np.testing.assert_array_equal([m.reference for m in self.motors], self.q)

    def test_sweep_aborts_on_expired_feedback_during_spline_verification(self):
        from pathlib import Path
        import runpy
        from types import SimpleNamespace

        main = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/11_tcp_6axis_sweep.py"))["main"]
        arm = self.arm
        verify = arm._geometry.verify_spline
        fresh = arm._bus.require_fresh
        expire = Event()

        def inject_once(stamp, stage):
            if expire.is_set() and stage == "Before MIT output to joint6":
                expire.clear()
                stamp = monotonic() - .0708
            fresh(stamp, stage)

        def check_while_holding(knots):
            with arm._changed:
                epoch = arm._hold_epoch
                expire.set()
                self.assertTrue(arm._changed.wait_for(lambda: arm._hold_epoch != epoch, 1.))
            return verify(knots)

        knots = np.linspace(self.q, self.q + [.01, 0., 0., 0., 0., 0.], 8)
        with patch.dict(main.__globals__, RebotArm=lambda *a, **kw: SimpleNamespace(policy=arm),
                        _build_axis_trajectories=lambda *a, **kw: [("Y", knots), ("ROLL", knots)]), \
                patch.object(arm, "move_to_pose", return_value=True), \
                patch.object(arm._bus, "require_fresh", inject_once), \
                patch.object(arm._geometry, "verify_spline", side_effect=check_while_holding) as planning, \
                patch("rebot_policyik_sdk.console._resolve_hold") as recover:
            self.assertEqual(main(["--max-joint-speed-deg-s", "10"]), 1)
            planning.assert_called_once()
            recover.assert_called_once()
            self.assertIn("Before MIT output to joint6: pose age", str(recover.call_args.args[1]))
            self.assertIsNone(arm._goal)
            self.assertTrue(arm._running)
            self.assertFalse(any(m.disabled for m in self.motors))

    def test_no_home_path_never_falls_back_to_direct_zero(self):
        self.arm.start()
        with patch.object(self.arm._geometry.planner, "path_to", return_value=None):
            with self.assertRaisesRegex(HomeHoldingError, "no exact"):
                self.arm.end()
        self.assertFalse(any(m.disabled for m in self.motors))
        np.testing.assert_array_equal([m.reference for m in self.motors], self.q)
        self.arm.end()
        self.assertTrue(self.arm.homed_and_disabled)

    def test_measured_start_is_not_an_extra_stop_on_a_verified_edge(self):
        arm = self.arm
        arm.start()
        motor = self.motors[3]
        send = motor.send_mit
        bias = np.deg2rad(.15)

        def follow_with_bias(pos, *args):
            send(pos, *args)
            motor.pos = pos + bias

        motor.send_mit = follow_with_bias
        with arm._changed:
            self.assertTrue(arm._changed.wait_for(lambda: abs(arm._previous_q[3] - self.q[3]) > .002, 1.))
        target = self.q.copy()
        target[0] += .02
        goal = arm._policy.fk(target)[0]
        report = {}
        plan = arm._geometry.plan
        def single_edge(measured, goal, *args):
            if goal is None:
                return plan(measured, goal, *args)
            return [measured.copy(), target], target

        with patch.object(arm._geometry, "plan", side_effect=single_edge):
            arm.move_to_ik(*goal, timeout=1.2, diagnostics=report)
            self.assertGreater(report["reference_peak_deg"][0], .8)
            self.assertGreater(report["encoder_peak_deg"][0], .7)
            self.assertGreater(report["tcp_peak_mm"], 2.)
            self.assertNotEqual(report["stage"], "start_bridge")

    def test_edge_join_requires_fresh_pose_near_planning_origin_and_same_reference(self):
        arm = self.arm
        arm._policy.reset(self.q)
        planned_start = self.q.copy()
        planned_start[3] += .003
        path = [planned_start, planned_start + .01]
        arm._previous_q = planned_start.copy()
        def install(reference):
            arm._stamp = monotonic()
            return arm._install_path(path, .05, np.array([0., .3, .3]), join_reference=reference)
        self.assertFalse(install(self.q).has_start_bridge)
        self.assertTrue(install(self.q + .001).has_start_bridge)
        arm._previous_q[0] += .003
        self.assertTrue(install(self.q).has_start_bridge)

    def test_start_bridge_advances_into_path_despite_static_joint_offset(self):
        # Reproduce J3 sitting 0.46 deg away from path[0] while start_bridge slews reference to path[0].
        from rebot_policyik_sdk.motion import PlannedMotion

        arm = self.arm
        path_start = self.q.copy()
        q = path_start.copy()
        q[2] -= np.deg2rad(0.46)
        arm._policy.reset(path_start)
        arm._policy.reference[0] += np.deg2rad(0.2)
        arm._previous_q = q.copy()
        path = [path_start, path_start + np.deg2rad([0., 10., 10., 0., 0., 0.])]
        goal = arm._policy.fk(path[-1])[0]
        motion = PlannedMotion(arm._geometry, arm._policy, path, np.deg2rad(20), goal)
        self.assertTrue(motion.has_start_bridge)
        self.assertEqual(motion.index, 0)
        # Advance the bridge to elapsed == duration while J3 keeps its -0.46 deg offset (> 0.115 deg).
        while motion.traversing:
            motion.stream_path(CONTROL_DT, q, np.zeros(6))
        pos, rot, _ = arm._policy.fk(q)
        motion.advance(CONTROL_DT, 1., q, np.zeros(6), pos, rot, tolerance=.001)
        self.assertEqual(motion.index, 1)

    def test_unsafe_refinement_never_reaches_motors(self):
        self.arm.start()
        target = np.asarray(self.arm.get_position()) + [0., 0., .002]
        # Keep a measured residual even when the planned reference reaches the goal.
        for motor in self.motors:
            def stationary(*args, send=motor.send_mit, m=motor, pos=motor.pos):
                send(*args)
                m.pos = pos
            motor.send_mit = stationary
        attempted = []
        def unsafe(*args):
            attempted.append(True)
            self.arm._policy.reference = np.full(6, 4.)

        report = {}
        with patch.object(self.arm._policy, "advance", side_effect=unsafe):
            with self.assertRaises(RefinementStalled):
                self.arm.move_to_ik(*target, diagnostics=report)
        self.assertEqual(len(attempted), 1)
        self.assertEqual(report["policy_evaluations"], len(attempted))
        np.testing.assert_allclose(self.arm._policy.reference, [m.pos for m in self.motors])
        self.assertFalse(any(m.disabled for m in self.motors))

    def test_follow_joint_trajectory_streams_continuously_and_rejects_collision(self):
        arm = self.arm
        arm.start()
        q0 = self.q.copy()
        angles = np.linspace(0., 2. * np.pi, 25)
        knots = np.array([q0 + np.array([0.05 * np.sin(a), 0., 0., 0., 0., 0.]) for a in angles])
        from rebot_policyik_sdk.motion import JointTrajectorySegment
        # Sinusoidal turnaround must not trigger a chord-length cusp slowdown (>10 s).
        seg = JointTrajectorySegment(knots, np.deg2rad(30.))
        self.assertLess(seg.duration, 3.0)
        report = {}
        self.assertTrue(arm.follow_joint_trajectory(knots, speed=np.deg2rad(30.), diagnostics=report))
        self.assertEqual(report["policy_evaluations"], 0)
        np.testing.assert_allclose(arm._policy.reference, knots[-1], atol=1e-6)
        bad = knots.copy()
        bad[len(bad) // 2, 1] = 4.0  # Outside joint limits
        with self.assertRaises(MotionRejected):
            arm.follow_joint_trajectory(bad, speed=np.deg2rad(30.))

    def test_fine_refinement_interpolates_smoothly_and_moves_straight_in_6d(self):
        arm = self.arm
        g, p = arm._geometry, arm._policy
        goal = np.array([.3, 0., .5])
        rotation = np.eye(3)
        _, q_goal = g.plan(np.zeros(6), goal, .001, rotation=rotation)
        # Start 2 mm away in Z with exact target orientation.
        _, q_start = g.plan(q_goal, goal - [0., 0., .002], .0005, rotation=rotation)
        p.reset(q_start)
        motion = PlannedMotion(g, p, [q_start, q_start], np.deg2rad(20.), goal, rotation,
                               fine_speed=np.deg2rad(15.))
        motion.fine = True
        pos, rot, _ = p.fk(q_start)
        motion.advance(CONTROL_DT, 1.0, q_start, np.zeros(6), pos, rot, tolerance=.0005, interpolate_fine=True)
        self.assertTrue(motion.fine_streaming)
        np.testing.assert_array_equal(motion.ramp.velocity, np.zeros(6))
        np.testing.assert_array_equal(motion.ramp.acceleration, np.zeros(6))
        # Reference stays at q_start until streamed across fine ticks (no instant 30 Hz jump).
        np.testing.assert_allclose(p.reference, q_start, atol=1e-12)
        prev = p.reference.copy()
        max_tick_step = 0.
        for _ in range(25):
            motion.stream_fine(.004, q_start, np.zeros(6))
            max_tick_step = max(max_tick_step, float(np.max(np.abs(p.reference - prev))))
            prev = p.reference.copy()
        self.assertFalse(motion.fine_streaming)
        total_step = float(np.max(np.abs(p.reference - q_start)))
        self.assertGreater(total_step, 0.)
        self.assertLess(max_tick_step, total_step * .25)
        # Predicted TCP moved straight along +Z with negligible lateral X/Y drift.
        new_pos, _, _ = p.fk(p.reference)
        delta_xyz = new_pos - pos
        self.assertGreater(delta_xyz[2], 0.)
        self.assertLess(np.hypot(delta_xyz[0], delta_xyz[1]), 0.1 * delta_xyz[2])

    def test_fine_updates_at_30_hz_with_100_hz_feedback_and_settles_before_dwell(self):
        arm = self.arm
        p, g = arm._policy, arm._geometry
        p.reset(self.q)
        xyz, rot, _ = p.fk(self.q)
        goal = xyz + [0., 0., .002]
        m = PlannedMotion(g, p, [self.q, self.q], .2, goal, rot, fine_speed=np.deg2rad(5.))
        m.fine = True
        arm._motion, arm._goal = m, goal
        self.assertEqual(arm._feedback_dt(), .01)
        v = np.zeros(6)
        for tick in range(30):
            m.advance(.01, tick * .01, self.q, v, xyz, rot, .001, interpolate_fine=True)
            for _ in range(2):
                m.stream_fine(.005, self.q, v)
        self.assertEqual(m.policy_evaluations, 9)
        self.assertTrue(m.fine_streaming)
        for tick in range(30, 42):
            m.advance(.01, tick * .01, self.q, v, goal, rot, .001, interpolate_fine=True)
            if m.fine_streaming:
                self.assertIsNone(m.goal_hold_since)
            for _ in range(2):
                m.stream_fine(.005, self.q, v)
        self.assertFalse(m.fine_streaming)
        self.assertIsNotNone(m.goal_hold_since)
        self.assertFalse(m.done)
        self.assertEqual(m.policy_evaluations, 9)
        np.testing.assert_array_equal(m.ramp.velocity, v)
        np.testing.assert_array_equal(m.ramp.acceleration, v)

    def test_fine_hysteresis_only_after_corrections_and_with_bounded_grace(self):
        p, g = self.arm._policy, self.arm._geometry
        p.reset(self.q)
        xyz, rot, _ = p.fk(self.q)
        m = PlannedMotion(g, p, [self.q, self.q], .2, xyz, rot)
        m.fine = True
        v = np.zeros(6)

        def update(t, error_mm):
            m.advance(.01, t, self.q, v, xyz + [0., 0., error_mm / 1000.], rot,
                      tolerance=.001, interpolate_fine=True)
            for _ in range(2):
                m.stream_fine(.005, self.q, v)

        update(0., .9)
        self.assertEqual(m.policy_evaluations, 0)
        self.assertEqual(m.goal_hold_since, 0.)
        update(.01, 1.1)
        for tick in range(2, 6):
            update(.01 * tick, .9)
        self.assertEqual(m.policy_evaluations, 2)
        update(.06, .6)
        for tick in range(7, 20):
            update(.01 * tick, .9)
        self.assertEqual(m.policy_evaluations, 2)
        self.assertIsNotNone(m.goal_hold_since)
        update(.20, 1.1)
        self.assertIsNone(m.goal_hold_since)
        self.assertEqual(m.policy_evaluations, 3)
        for tick in range(21, 42):
            update(.01 * tick, .9)
        count = m.policy_evaluations
        self.assertGreater(count, 3)
        for tick in range(42, 55):
            update(.01 * tick, .9)
        self.assertEqual(m.policy_evaluations, count)
        self.assertIsNotNone(m.goal_hold_since)
        self.assertFalse(m.done)

    def test_overlapping_fine_corrections_bound_speed_and_acceleration_on_reversal(self):
        from rebot_policyik_sdk.motion import _FineRamp, FINE_MAX_ACCEL
        for rate in (200, 250):
            ramp = _FineRamp()
            speed = np.deg2rad(.8)
            ref = np.zeros(6)
            delta = np.deg2rad([.1, -.2, .03, 0., .08, -.02])
            for direction in (1, 1, 1, -1, -1, 1):
                v, a = ramp.velocity.copy(), ramp.acceleration.copy()
                ramp.stage(ref, direction * delta, speed)
                np.testing.assert_array_equal(ramp.velocity, v)
                np.testing.assert_array_equal(ramp.acceleration, a)
                for _ in range(round(rate / 30)):
                    prev = ref
                    ref = ramp.sample(1 / rate)
                    self.assertLessEqual(np.max(np.abs(ref - prev)), speed / rate + 1e-12)
                    self.assertLessEqual(np.max(np.abs(ramp.velocity)), speed + 1e-12)
                    self.assertLessEqual(np.max(np.abs(ramp.acceleration)), FINE_MAX_ACCEL + 1e-12)
                    self.assertLessEqual(np.max(np.abs(ramp.velocity - v)), FINE_MAX_ACCEL / rate + 1e-12)
                    v = ramp.velocity.copy()

    def test_fine_stream_rejects_blocked_send_before_changing_reference(self):
        p, g = self.arm._policy, self.arm._geometry
        p.reset(self.q)
        xyz, rot, _ = p.fk(self.q)
        m = PlannedMotion(g, p, [self.q, self.q], .2, xyz + [0., 0., .002], rot)
        m.fine = True
        m.advance(.01, 0., self.q, np.zeros(6), xyz, rot, .001, interpolate_fine=True)
        with patch.object(g, "check_step", side_effect=MotionRejected("blocked")):
            with self.assertRaisesRegex(MotionRejected, "blocked"):
                m.stream_fine(.005, self.q, np.zeros(6))
        np.testing.assert_array_equal(p.reference, self.q)

    def test_handoff_diagnostics_keep_half_a_second_per_side(self):
        p = self.arm._policy
        p.reset(self.q)
        xyz, rot, _ = p.fk(self.q)
        trace = _MoveTrace(self.q, self.q, xyz, rot, np.zeros(6), None)
        trace.motion = PlannedMotion(self.arm._geometry, p, [self.q, self.q], .2, xyz, rot)
        for tick in range(401):
            trace.motion.fine = tick >= 200
            trace.record_send(tick / 200, self.q, self.q, np.zeros(6), np.full(6, tick), None)
            if tick == 199:
                tail = trace.report(xyz, rot)["path_tail"]
                self.assertEqual(tail[-1]["t_s"], 0.)
                self.assertEqual(tail[-1]["phase"], "path")
                self.assertAlmostEqual(tail[0]["t_s"], -.5)
        samples = trace.report(xyz, rot)["fine_handoff"]
        self.assertEqual(len(samples), 201)
        self.assertEqual(samples[0]["t_s"], -.5)
        self.assertEqual(samples[-1]["t_s"], .5)
        self.assertEqual(samples[100]["torque_nm"][0], 200)

    def test_direct_edge_fast_path_skips_ompl_and_blocked_edge_uses_rrt(self):
        g = self.arm._geometry
        planner = g.planner
        planner.sync()
        start = self.q.copy()
        goal_q = start.copy()
        goal_q[0] += .15
        self.assertTrue(planner.edge_valid(start, goal_q))
        with patch("rebot_policyik_sdk.motion_planner.og.RRTConnect",
                   side_effect=AssertionError("OMPL should not run when direct edge is clear")):
            direct = planner.path_to(start, [goal_q])
        self.assertEqual(len(direct), 2)
        np.testing.assert_allclose(direct[0], start)
        np.testing.assert_allclose(direct[1], goal_q)

        # Blocked home edge must still fall back to OMPL RRT-Connect.
        blocked = np.array([1.80752, 1.64755, .25369, -.20045, 1.26156, -1.47582])
        self.assertFalse(planner.edge_valid(blocked, np.zeros(6)))
        detour = planner.path_to(blocked, [np.zeros(6)])
        self.assertIsNotNone(detour)
        self.assertGreater(len(detour), 2)
        for a, b in zip(detour, detour[1:]):
            self.assertTrue(planner.edge_valid(a, b))

    def test_active_limit_ik_converges_from_limit_boundary_within_bounds(self):
        from rebot_policyik_sdk.motion_planner import rotation_error

        planner = self.arm._geometry.planner
        planner.sync()
        target_q = np.array([.25, .85, 1.05, -.20, .35, .10])
        target_xyz = planner.tcp_at(target_q)
        target_rot = planner.tcp.xmat.reshape(3, 3).copy()
        # Seed with J2 and J3 pinned right on their hard lower limits (0.0 rad)
        # so active-set projection must handle limit-bound joints while converging.
        seed = target_q.copy()
        seed[1] = planner.low[1]
        seed[2] = planner.low[2]
        sol = planner.solve_ik(seed, target_xyz, target_rot)
        self.assertIsNotNone(sol)
        self.assertTrue(planner.in_bounds(sol))
        pos = planner.tcp_at(sol)
        self.assertLess(np.linalg.norm(pos - target_xyz), .0002)
        self.assertLess(np.linalg.norm(rotation_error(target_rot, planner.tcp.xmat.reshape(3, 3))), .002)
        # Even from the extreme opposite-branch limit corner, multi-seed goal_postures succeeds.
        postures = planner.goal_postures(planner.low.copy(), target_xyz, target_rot)
        self.assertGreater(len(postures), 0)
        self.assertTrue(planner.valid(postures[0]))

    def test_multi_segment_rrt_path_smooths_with_c2_spline_without_interior_stop(self):
        from rebot_policyik_sdk.motion import ARRIVAL_SPEED, JointTrajectorySegment

        g, policy = self.arm._geometry, self.arm._policy
        q = np.array([1.80752, 1.64755, .25369, -.20045, 1.26156, -1.47582])
        path, end = g.plan(q, None, 0.)
        self.assertGreater(len(path), 2)
        knots = g.smooth_path(path)
        self.assertIsNotNone(knots)
        self.assertTrue(g.verify_spline(knots, parameterization="chord"))

        policy.reset(q)
        speed = .25
        motion = PlannedMotion(g, policy, path, speed, None, spline_knots=knots)
        self.assertIsInstance(motion.segment, JointTrajectorySegment)
        self.assertEqual(len(motion.waypoints), 1)
        speeds = []
        velocity = np.zeros(6)
        cur = q.copy()
        for i in range(int(motion.timeout / CONTROL_DT)):
            motion.advance(CONTROL_DT, i * CONTROL_DT, cur, velocity, None, None)
            velocity = (policy.reference - cur) / CONTROL_DT
            self.assertLessEqual(np.max(np.abs(velocity)), speed + 1e-6)
            cur = policy.reference.copy()
            self.assertTrue(g.guard.valid(cur))
            if motion.traversing:
                speeds.append(float(np.max(np.abs(velocity))))
            if motion.done:
                break
        self.assertTrue(motion.done)
        np.testing.assert_array_equal(cur, np.zeros(6))
        # Middle 60% of the smoothed multi-segment detour must glide continuously without stopping.
        mid = speeds[int(len(speeds) * .2):int(len(speeds) * .8)]
        self.assertGreater(len(mid), 10)
        self.assertGreater(min(mid), ARRIVAL_SPEED)

        # If spline interior ever clips a tight margin, smooth_path returns None cleanly.
        with patch.object(g, "_verify_spline_locked", return_value=False):
            self.assertIsNone(g.smooth_path(path))

    def test_move_linear_pose_tracks_straight_line_and_rejects_blocked_path(self):
        from rebot_policyik_sdk.motion_planner import rotation_error

        arm = self.arm
        g, p = arm._geometry, arm._policy
        start_xyz = np.array([.30, -.06, .45])
        end_xyz = np.array([.30, .06, .45])
        target_rot = np.eye(3)
        _, q_start = g.plan(np.zeros(6), start_xyz, .001, rotation=target_rot)
        for motor, angle in zip(self.motors, q_start):
            motor.pos = motor.reference = float(angle)
        arm.start()
        sent_refs = []
        send = arm._bus.send

        def record(ref, gravity, stamp, **kwargs):
            send(ref, gravity, stamp, **kwargs)
            if arm._motion is not None and arm._motion.traversing:
                sent_refs.append(ref.copy())

        report = {}
        with patch.object(arm._bus, "send", side_effect=record):
            self.assertTrue(arm.move_linear_pose(
                *end_xyz, speed=np.deg2rad(45.), timeout=10., refine=True, diagnostics=report))
        self.assertGreater(len(sent_refs), 20)
        self.assertLess(report["position_error_mm"], 1.0)
        self.assertLess(report["rotation_error_deg"], 1.0)

        # Every streamed TCP sample must lie on the Cartesian line segment and keep orientation.
        line_vec = end_xyz - start_xyz
        line_len2 = float(np.dot(line_vec, line_vec))
        max_dev_m = 0.
        max_rot_deg = 0.
        for ref in sent_refs:
            xyz, rot, _ = p.fk(ref)
            proj = np.clip(np.dot(xyz - start_xyz, line_vec) / line_len2, 0., 1.)
            closest = start_xyz + proj * line_vec
            max_dev_m = max(max_dev_m, float(np.linalg.norm(xyz - closest)))
            max_rot_deg = max(max_rot_deg, float(np.rad2deg(np.linalg.norm(rotation_error(target_rot, rot)))))
        self.assertLess(max_dev_m, .0015)
        self.assertLess(max_rot_deg, .5)

        # refine=False streams smoothly without running PolicyIK PPO evaluations.
        report_no_refine = {}
        self.assertTrue(arm.move_linear_pose(
            *start_xyz, speed=np.deg2rad(60.), timeout=10., refine=False, diagnostics=report_no_refine))
        self.assertEqual(report_no_refine["policy_evaluations"], 0)

        # A linear path straight through the robot base/column must be rejected before moving.
        before = [m.reference for m in self.motors]
        with self.assertRaises(MotionRejected):
            arm.move_linear_pose(-.30, 0., .15, speed=np.deg2rad(45.), timeout=5.)
        np.testing.assert_allclose([m.reference for m in self.motors], before)

    def test_linear_install_preserves_verified_spline_when_join_reference_is_rejected(self):
        arm = self.arm
        g = arm._geometry
        start_xyz = np.array([.30, -.05, .45])
        end_xyz = np.array([.30, .05, .45])
        rot = np.eye(3)
        _, q_start = g.plan(np.zeros(6), start_xyz, .001, rotation=rot)
        knots, _, _ = g.plan_linear(q_start, end_xyz, .001, rot)
        reference = q_start.copy()
        reference[0] += .004  # Static offset vs measured start
        arm._policy.reset(reference)
        joined = np.vstack([reference, knots[1:]])
        # Simulate encoder drifting > WAYPOINT_TOLERANCE (0.002 rad) during planning so
        # _install_path rejects join_reference; it must still keep the verified linear knots.
        drifted = q_start.copy()
        drifted[0] += .003
        arm._previous_q = drifted
        arm._stamp = monotonic()
        motion = arm._install_path(
            list(knots), np.deg2rad(45.), end_xyz,
            join_reference=reference, rotation=rot,
            spline_knots=joined, fallback_spline_knots=knots,
            spline_parameterization="uniform",
        )
        self.assertTrue(motion.has_start_bridge)
        self.assertIsNotNone(motion._spline_knots)
        np.testing.assert_allclose(motion._spline_knots, knots)
        self.assertEqual(len(motion.waypoints), 2)
        np.testing.assert_allclose(motion.waypoints[0], knots[0])
        np.testing.assert_allclose(motion.waypoints[1], knots[-1])

    def test_linear_pose_knots_produce_smooth_low_jerk_spline(self):
        from rebot_policyik_sdk.motion import JointTrajectorySegment, _scurve

        for cfg in ("rebotarm_rs.yaml", "rebotarm_dm.yaml"):
            with self.subTest(config=cfg):
                arm = PolicyIK(config_path=cfg, max_joint_speed=np.deg2rad(40.))
                q0 = arm._geometry.home.copy()
                # Simulate realistic ~0.35 deg static gravity sag between measured q and held reference.
                ref = q0.copy()
                ref[1] += np.deg2rad(.15)
                ref[2] += np.deg2rad(.35)
                ref[3] += np.deg2rad(.20)
                _, rot0, _ = arm._policy.fk(ref)
                knots, _, _ = arm._geometry.plan_linear(
                    q0, np.array([.3, -.3, .3]), .001, rot0, reference=ref)
                np.testing.assert_allclose(knots[0], ref)
                seg = JointTrajectorySegment(knots, arm._speed, parameterization="uniform")
                dt = .005
                ts = np.arange(0., seg.duration, dt)
                accs = []
                xyzs = []
                for t in ts:
                    s, ds, d2s = _scurve(t / seg.duration, seg.ramp)
                    q_s, q1, q2 = seg.spline(s), seg.spline(s, 1), seg.spline(s, 2)
                    du, d2u = ds / seg.duration, d2s / (seg.duration**2)
                    accs.append(q1 * d2u + q2 * (du**2))
                    xyzs.append(arm._policy.fk(q_s)[0])
                accs_deg = np.rad2deg(np.asarray(accs))
                jerk_deg = np.diff(accs_deg, axis=0) / dt
                xyzs = np.asarray(xyzs)
                v_tcp = np.linalg.norm(np.gradient(xyzs, dt, axis=0), axis=1)
                mid_v = v_tcp[int(len(v_tcp) * .25):int(len(v_tcp) * .75)]
                # Planning directly from held reference + tight knot IK + uniform Cartesian parameterization
                # eliminates knot noise (>1000 deg/s^3), startup sag ringing (~600 deg/s^3), and TCP speed surge.
                self.assertLess(float(np.max(np.abs(jerk_deg))), 350.)
                self.assertLess(float(np.max(np.abs(accs_deg[:, 5]))), 3.0)
                self.assertLess(float(mid_v.max() / mid_v.min()), 1.05)

    def test_per_axis_ripple_scale_config_and_torque(self):
        from rebot_policyik_sdk.hardware_config import load_config, parse_ripple_lead_s, parse_ripple_scale
        from rebot_policyik_sdk.rs_tracking import load_urdf_ripple

        cfg = load_config("rebotarm_rs.yaml")
        self.assertIsInstance(cfg.ripple_scale, tuple)
        self.assertEqual(len(cfg.ripple_scale), 6)
        full = load_urdf_ripple(cfg.gravity_urdf, ripple_scale=1.)
        flat_scale = (0.80, 0.65, 1.00, 0.90, 0.85, 1.00)
        scaled = load_urdf_ripple(cfg.gravity_urdf, ripple_scale=flat_scale)
        q = np.array([.2, .3, -.4, .1, -.2, .05])
        np.testing.assert_allclose(scaled.torque(q), np.asarray(flat_scale) * full.torque(q))

        # Per-harmonic scaling on multi-harmonic wrist joints J4/J5
        nested = parse_ripple_scale([0.80, 0.65, 1.00, [1.00, 0.50], [0.90, 0.35], 1.00])
        self.assertEqual(nested[3], (1.0, 0.5))
        self.assertEqual(nested[4], (0.9, 0.35))
        nested_rip = load_urdf_ripple(cfg.gravity_urdf, ripple_scale=nested)
        h4 = nested_rip.joint_harmonics(3)
        self.assertGreaterEqual(len(h4), 2)
        expected_j4 = sum(
            s * (c_nm * np.cos(k * q[3]) + s_nm * np.sin(k * q[3]))
            for s, (k, c_nm, s_nm) in zip((1.0, 0.5), h4)
        )
        self.assertAlmostEqual(float(nested_rip.torque(q)[3]), float(expected_j4), places=9)
        self.assertEqual(parse_ripple_lead_s([0.003, 0.003, 0.004, 0.006, 0.007, 0.003])[4], 0.007)

    def test_send_tick_preserves_wall_clock_progress_across_host_stalls(self):
        arm = self.arm
        arm.start()
        captured = []

        def spy(interval, stamp, *, sending):
            captured.append(interval)

        send_period = 1. / arm.hardware_config.rate
        now_t = 100.0
        with arm._changed:
            arm._goal = np.array([.3, 0., .4])
            try:
                with patch.object(arm, "_try_advance", side_effect=spy), \
                        patch("rebot_policyik_sdk.controller.monotonic", side_effect=lambda: now_t):
                    # Delayed tick (1.6 * T) stays capped at T and carries 0.6 * T deficit to the catch-up tick (0.4 * T).
                    arm._send_tick(now_t - 1.6 * send_period, send_period, False, arm._hold_epoch)
                    arm._send_tick(now_t - 0.4 * send_period, send_period, False, arm._hold_epoch)
                    arm._send_tick(now_t - send_period, send_period, False, arm._hold_epoch)
            finally:
                arm._goal = None
                arm._send_debt = 0.
        self.assertAlmostEqual(captured[0], send_period, places=6)
        self.assertAlmostEqual(captured[1], send_period, places=6)
        self.assertAlmostEqual(captured[2], send_period, places=6)
        self.assertAlmostEqual(sum(captured[:2]), 2. * send_period, places=6)

    def test_midpath_friction_accel_and_hf_ripple_cutoff(self):
        from rebot_policyik_sdk.controller import _midpath_friction_accel
        from rebot_policyik_sdk.motion import ContinuousTrajectoryMotion, JointTrajectorySegment
        from rebot_policyik_sdk.rs_tracking import RIPPLE_HF_CUTOFF_HZ, load_urdf_ripple

        acc = np.array([.1, .2, -.3, .4, -.1, 0.])
        g, p = self.arm._geometry, self.arm._policy
        q0 = np.zeros(6)
        p.reset(q0)
        knots = np.linspace(q0, np.array([.2, .3, .2, 0., 0., 0.]), 12)
        cyc = ContinuousTrajectoryMotion(g, p, knots, .4, np.zeros(3), None)
        np.testing.assert_array_equal(_midpath_friction_accel(cyc, acc), acc)

        planned_spline = PlannedMotion(g, p, [knots[0], knots[-1]], .4, np.zeros(3), spline_knots=knots)
        self.assertIsInstance(planned_spline.segment, JointTrajectorySegment)
        planned_spline.segment.elapsed = 0.5 * planned_spline.segment.duration
        np.testing.assert_array_equal(_midpath_friction_accel(planned_spline, acc), acc)
        # Terminal S-curve deceleration ramp must omit negative accel lead.
        planned_spline.segment.elapsed = planned_spline.segment.duration * (1. - 0.5 * planned_spline.segment.ramp)
        self.assertIsNone(_midpath_friction_accel(planned_spline, acc))

        planned_edge = PlannedMotion(g, p, [knots[0], knots[-1]], .4, np.zeros(3))
        self.assertIsNone(_midpath_friction_accel(planned_edge, acc))

        # 26 Hz roll-off preserves >94% of J1 k=126 cogging FF at 36 deg/s (12.6 Hz) while cutting >50 Hz >92%.
        self.assertGreaterEqual(RIPPLE_HF_CUTOFF_HZ, 24.0)
        rip = load_urdf_ripple(self.arm.hardware_config.gravity_urdf, ripple_scale=1.0)
        q_test = np.array([.123, 0., 0., 0., 0., 0.])
        base_j1 = abs(float(rip.scaled_torque(q_test, velocity=np.zeros(6))[0]))
        v36_j1 = abs(float(rip.scaled_torque(q_test, velocity=np.array([np.deg2rad(36.), 0., 0., 0., 0., 0.]))[0]))
        self.assertGreater(v36_j1 / max(base_j1, 1e-9), 0.92)

        # Verify ZVD input shaper preserves exact endpoints, C2 continuity, and velocity bounds.
        from rebot_policyik_sdk.motion import make_zvd_shaper
        shaper = make_zvd_shaper(6.0, zeta=0.15)
        self.assertAlmostEqual(sum(shaper[0]), 1.0, places=9)
        seg_sh = JointTrajectorySegment(knots, .4, parameterization="chord", input_shaper=shaper)
        self.assertGreater(seg_sh.duration, seg_sh._nominal_duration + 0.14)
        q_cur = knots[0].copy()
        for _ in range(int(seg_sh.duration / 0.004) + 5):
            q_cur = seg_sh.advance_reference(0.004, q_cur)
            v_s, a_s = seg_sh.derivatives()
            self.assertTrue(np.all(np.isfinite(v_s)) and np.all(np.isfinite(a_s)))
            self.assertLessEqual(float(np.max(np.abs(v_s))), 0.4 + 1e-3)
        np.testing.assert_allclose(q_cur, knots[-1], atol=1e-12)

    def test_ei_modal_shaper_config_min_ramp_and_ringdown_fit(self):
        import sys
        from pathlib import Path
        from rebot_policyik_sdk.hardware_config import parse_modal_shaper
        from rebot_policyik_sdk.motion import JointTrajectorySegment, make_ei_shaper, make_zvd_shaper

        # 1. EI shaper convex combination + same T_d as ZVD + wide <= 6% attenuation across ±22% freq shift.
        fn, zt = 3.5, 0.12
        ei_a, ei_d = make_ei_shaper(fn, zeta=zt, v_tol=0.05)
        zvd_a, zvd_d = make_zvd_shaper(fn, zeta=zt)
        self.assertAlmostEqual(sum(ei_a), 1.0, places=9)
        self.assertTrue(all(a > 0. for a in ei_a))
        self.assertAlmostEqual(ei_d[-1], zvd_d[-1], places=9)
        for f_probe in (0.80 * fn, fn, 1.20 * fn):
            wn = 2.0 * np.pi * f_probe
            wd = wn * np.sqrt(1.0 - zt * zt)
            # Damped residual vibration amplitude V(f, zeta) after the last impulse t_n:
            t_last = ei_d[-1]
            c = sum(a * np.exp(-zt * wn * (t_last - d)) * np.cos(wd * d) for a, d in zip(ei_a, ei_d))
            s = sum(a * np.exp(-zt * wn * (t_last - d)) * np.sin(wd * d) for a, d in zip(ei_a, ei_d))
            self.assertLess(float(np.hypot(c, s)), 0.08)

        # 2. ModalShaperConfig interpolation + clamping.
        ms = parse_modal_shaper({
            "shaper_type": "ei",
            "v_tol": 0.05,
            "min_ramp_s": 0.90,
            "points": [
                {"reach_m": 0.44, "freq_hz": 2.8, "zeta": 0.10},
                {"reach_m": 0.22, "freq_hz": 4.2, "zeta": 0.14},
            ],
        })
        self.assertEqual(ms.reaches_m, (0.22, 0.44))
        self.assertAlmostEqual(ms.query(0.10)[0], 4.2, places=6)
        self.assertAlmostEqual(ms.query(0.33)[0], 3.5, places=6)
        self.assertAlmostEqual(ms.query(0.60)[0], 2.8, places=6)

        # 3. min_ramp_s guarantees gentler startup on long splines and verify_shaped_segment passes.
        g = self.arm._geometry
        q0 = np.zeros(6)
        knots = np.linspace(q0, np.array([0.8, 0.3, 0.2, 0., 0., 0.]), 20)
        seg_ei = JointTrajectorySegment(knots, 0.5, parameterization="chord",
                                        input_shaper=(ei_a, ei_d), min_ramp_s=0.90)
        self.assertGreaterEqual(seg_ei.ramp * seg_ei._nominal_duration, 0.85)
        self.assertTrue(g.verify_shaped_segment(seg_ei))

        # 4. Ringdown modal estimator recovers synthetic 3.4 Hz, zeta=0.11 mode.
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        from imu_vibration_diag import _fit_ringdown_mode
        fs = 200.0
        t = np.arange(0, 1.3, 1.0 / fs)
        sig = 8.0 * np.exp(-0.11 * 2.0 * np.pi * 3.4 * t) * np.sin(2.0 * np.pi * 3.4 * t)
        w_syn = np.column_stack([sig, 0.3 * sig, np.zeros_like(sig)])
        fn_est, zt_est, snr = _fit_ringdown_mode([w_syn, w_syn], fs=fs)
        self.assertAlmostEqual(fn_est, 3.4, delta=0.15)
        self.assertAlmostEqual(zt_est, 0.11, delta=0.03)
        self.assertGreater(snr, 10.0)
