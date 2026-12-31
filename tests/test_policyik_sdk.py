"""Public SDK/transport integration tests using six memory-backed RobStride handles."""

from types import SimpleNamespace
from threading import Event, Thread
from time import sleep
from unittest import TestCase, mock
from uuid import uuid4
import unittest

import numpy as np

from rebot_policyik_sdk import ControlFault, HomeHoldingError, MotionRejected, PolicyIK, PositionHoldingError
from rebot_policyik_sdk.motion import JointSegment
from rebot_policyik_sdk.servo_io import CONTROL_DT


class Motor:
    def __init__(self, q):
        self.pos = self.reference = q
        self.enabled = self.disabled = self.in_mode = False
        self.sequence = 0
        self.fail_send = self.stale = False

    def robstride_get_param_f32(self, register, timeout):
        assert register == 0x7019
        return self.pos

    def robstride_get_fault_report(self):
        return 0, 0

    def get_state(self):
        return SimpleNamespace(pos=self.pos, fault_code=0)

    def get_state_snapshot(self):
        return SimpleNamespace(state=self.get_state(), feedback_age_s=1. if self.stale else 0.,
                               feedback_sequence=self.sequence)

    def ensure_mode(self, mode, timeout):
        self.in_mode = True

    def enable(self):
        assert self.in_mode
        self.enabled = True

    def send_mit(self, pos, vel, kp, kd, tau):
        assert self.enabled and np.isfinite(vel) and abs(vel) <= 1.5 and kp > 0 and kd > 0 and np.isfinite(tau)
        if self.fail_send:
            raise OSError("MIT transport error")
        self.sequence += 1
        self.reference = pos
        self.pos += .02 * (pos - self.pos)

    def disable(self):
        self.disabled = True

    def close(self):
        pass


class PolicyIKTest(TestCase):
    def setUp(self):
        self.q = np.deg2rad([1., 1.5, 1., -.7, .4, 1.7])
        self.motors = [Motor(q) for q in self.q]
        fake = mock.Mock()
        fake.add_robstride_motor.side_effect = lambda i, host, model: self.motors[i-1]
        self.transport = self.enter_patch(mock.patch("rebot_policyik_sdk.rs_bus.Controller", return_value=fake))
        self.ctrl = PolicyIK(config_path="rebotarm_rs.yaml")
        self.ctrl._bus.channel = f"memory-{uuid4().hex}"
        self.addCleanup(self.cleanup_controller)

    def enter_patch(self, patch):
        self.addCleanup(patch.stop)
        return patch.start()

    def cleanup_controller(self):
        try:
            self.ctrl.end(home=False)
        except RuntimeError:
            pass

    def test_sweep_guard_interrupts_active_trajectory_and_holds(self):
        self.ctrl.start()
        start = self.ctrl._policy.reference.copy()
        points = np.linspace(start, start + [.05, 0., 0., 0., 0., 0.], 24)
        feedback = []

        def guard(stamp, ref, q, vel, tau, gravity):
            feedback.append(stamp)
            if len(feedback) == 3:
                raise RuntimeError("sweep limit")

        with self.assertRaisesRegex(MotionRejected, "sweep limit"):
            self.ctrl.follow_joint_trajectory(points, speed=.1, timeout=3., _on_feedback=guard)
        self.assertEqual(len(feedback), 3)
        self.assertTrue(np.all(np.diff(feedback) > 0))
        self.assertEqual(self.ctrl._hold_reason, "sweep limit")
        self.assertIsNone(self.ctrl._motion)
        self.assertIsNone(self.ctrl._goal)
        self.assertTrue(self.ctrl._running)
        self.assertFalse(any(m.disabled for m in self.motors))

    def test_two_targets_and_timeout(self):
        self.ctrl = PolicyIK(config_path="rebotarm_rs.yaml", max_joint_speed=np.deg2rad(15.), max_home_speed=np.deg2rad(15.))
        self.ctrl._bus.channel = f"memory-{uuid4().hex}"
        self.motors[1].pos, self.motors[2].pos = np.deg2rad([80., 75.])
        self.transport.assert_not_called()
        with self.ctrl as ctrl:
            start = np.array(ctrl.get_position())
            for delta in ([.001, -.002, .004], [-.002, .002, .001]):
                target = start + delta
                self.assertTrue(ctrl.move_to_ik(*target, tolerance=.0008, timeout=6))
                self.assertLess(np.linalg.norm(ctrl.get_position() - target), .0008)
            self.assertFalse(ctrl.move_to_ik(*(start+[.02, 0, 0]), timeout=.04))
            self.assertFalse(ctrl.homed_and_disabled)
            self.assertFalse(any(m.disabled for m in self.motors))
            self.assertTrue(ctrl.move_to_ik(*ctrl.get_position(), timeout=2))
        self.assertTrue(all(m.disabled for m in self.motors))
        ctrl.end()

    def test_normal_exit_reaches_six_measured_zeros_before_disable(self):
        releases = []
        for motor in self.motors:
            disable = motor.disable

            def release(disable=disable):
                releases.append([(m.reference, m.pos) for m in self.motors])
                disable()

            motor.disable = release
        with self.ctrl:
            self.assertTrue(all(m.enabled for m in self.motors))
        self.assertEqual(len(releases), 6)
        for sample in releases:
            command, measured = np.asarray(sample).T
            np.testing.assert_array_equal(command, np.zeros(6))
            self.assertLessEqual(np.max(np.abs(measured)), np.deg2rad(2.))

    def test_orientation_only_goal_requires_measured_rotation(self):
        import pinocchio as pin

        # J6 rotates gripper_end about the tool axis with fixed XYZ.
        target = self.q.copy()
        target[-1] += np.deg2rad(5.)
        xyz, rotation, _ = self.ctrl._policy.fk(target)
        rpy = pin.rpy.matrixToRpy(rotation)
        with self.ctrl as arm:
            np.testing.assert_allclose(arm.get_pose()[:3], xyz, atol=1e-6)
            self.assertTrue(arm.move_to_pose(*xyz, *rpy, timeout=8.))
            actual = arm.get_pose()
            self.assertLessEqual(np.linalg.norm(actual[:3] - xyz), .001)
            self.assertLessEqual(np.linalg.norm(pin.log3(rotation @ pin.rpy.rpyToMatrix(*actual[3:]).T)),
                                 np.deg2rad(1.))
        self.assertTrue(all(m.disabled and m.reference == 0. for m in self.motors))

    def test_home_speed_limit_and_continuous_settling(self):
        path = JointSegment(self.q, .05)
        q = self.q.copy()
        stamp = 0.
        for _ in range(100):
            stamp += CONTROL_DT
            reference = path.advance(CONTROL_DT, stamp, q, np.zeros(6))
            self.assertLessEqual(np.max(np.abs(reference - q)), .05 * CONTROL_DT)
            self.assertTrue(np.all(np.abs(reference) <= np.abs(q)))
            q = reference
            if not np.any(q):
                break
        np.testing.assert_array_equal(q, np.zeros(6))
        # A fast encoder reading at zero restarts the dwell on all six axes.
        path.advance(CONTROL_DT, stamp + CONTROL_DT, q, np.full(6, .1))
        for frame in range(2, 8):
            path.advance(CONTROL_DT, stamp + frame * CONTROL_DT, q, np.zeros(6))
            self.assertFalse(path.done)
        for frame in (8, 9):
            path.advance(CONTROL_DT, stamp + frame * CONTROL_DT, q, np.zeros(6))
        self.assertTrue(path.done)

    def test_exit_homes_from_measured_pose_with_persistent_tracking_error(self):
        # The real timeout ended far from zero. A small persistent J4 offset
        # used to turn the measured planning origin into an unreachable stop.
        start = np.deg2rad([-16.26, 8.59, 8.24, -3.85, 12.17, -.13])
        for motor, angle in zip(self.motors, start):
            motor.pos = motor.reference = angle
        with self.ctrl:
            motor = self.motors[3]
            send = motor.send_mit
            def follow_with_bias(pos, *args):
                send(pos, *args)
                motor.pos = pos + np.deg2rad(.15)
            motor.send_mit = follow_with_bias
            with self.ctrl._changed:
                self.assertTrue(self.ctrl._changed.wait_for(
                    lambda: self.ctrl._previous_q[3] - start[3] > .002, 1.))
        np.testing.assert_array_equal([m.reference for m in self.motors], np.zeros(6))
        self.assertLess(max(abs(m.pos) for m in self.motors), .01)
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_interrupt_in_with_homes_before_disabling(self):
        with self.assertRaises(KeyboardInterrupt):
            with self.ctrl:
                raise KeyboardInterrupt
        self.assertTrue(all(m.disabled for m in self.motors))
        np.testing.assert_array_equal([m.reference for m in self.motors], np.zeros(6))

    def test_single_j4_lag_during_motion_does_not_drop_the_drives(self):
        # At the folded fixture this lag hits Link2. Keep the same lag and
        # velocity projection in a pose with room for the wrist to turn.
        self.motors[2].pos = self.motors[2].reference = np.deg2rad(40.)
        self.ctrl = PolicyIK(config_path="rebotarm_rs.yaml", max_home_speed=np.deg2rad(45.))
        self.ctrl._bus.channel = f"memory-{uuid4().hex}"
        sample = self.ctrl._bus.feedback
        injected = []
        def lag_once(after=None):
            reading = sample(after=after)
            if reading is not None and self.ctrl._goal is not None and not injected:
                stamp, q, motor_velocity = reading
                q[3] = self.ctrl._policy.reference[3] - .0403
                injected.append(stamp)
                return stamp, q, motor_velocity
            return reading
        with mock.patch.object(self.ctrl._bus, "feedback", side_effect=lag_once), self.ctrl as arm:
            self.assertTrue(arm.move_to_ik(*arm.get_position()))
            self.assertEqual(len(injected), 1)
            self.assertFalse(any(m.disabled for m in self.motors))
        self.assertTrue(self.ctrl.homed_and_disabled)

    def test_rejected_goal_without_context_manager_holds_after_raising(self):
        self.ctrl.start()
        with self.assertRaisesRegex(ValueError, "reach"):
            self.ctrl.move_to_pose(5., 0., 0.)
        self.assertFalse(self.ctrl.homed_and_disabled)
        self.assertFalse(any(m.disabled for m in self.motors))
        np.testing.assert_array_equal([m.reference for m in self.motors], self.q)

    def test_drive_fault_stops_without_home_and_preserves_primary_error(self):
        with self.assertRaisesRegex(ControlFault, "joint4 fault") as raised:
            with self.ctrl as arm:
                self.motors[3].get_state = lambda: SimpleNamespace(pos=self.q[3], fault_code=2)
                with arm._changed:
                    self.assertTrue(arm._changed.wait_for(lambda: arm._fault, 1.))
                arm.get_position()
        self.assertIsNone(raised.exception.__context__)
        self.assertFalse(self.ctrl.homed_and_disabled)
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_rs_home_accepts_both_one_degree_boundaries(self):
        for axis, angle in ((0, -1.), (5, 1.)):
            motor = self.motors[axis]
            motor.pos = np.deg2rad(angle)
            def hold_reading(*args, send=motor.send_mit, m=motor, reading=motor.pos):
                send(*args)
                m.pos = reading
            motor.send_mit = hold_reading
        with self.ctrl:
            self.assertFalse(any(m.disabled for m in self.motors))
        self.assertTrue(self.ctrl.homed_and_disabled)
        self.assertTrue(all(m.disabled and m.reference == 0. for m in self.motors))
        np.testing.assert_array_equal([self.motors[i].pos for i in (0, 5)], np.deg2rad([-1., 1.]))

    def test_rs_zero_confirmation_needs_a_complete_write_and_new_quiet_feedback(self):
        arm = self.ctrl
        path = SimpleNamespace(zero_sent_at=None)
        arm._policy.reference = arm._previous_q = np.zeros(6)
        arm._velocity = np.zeros(6)
        arm._stamp = 10.
        arm._axis_stamps = np.full(6, 10.01)
        self.assertFalse(arm._rs_home_confirmed(path))
        path.zero_sent_at = 10.
        self.assertFalse(arm._rs_home_confirmed(path))  # oldest sample predates completion
        arm._stamp = 10.01
        self.assertTrue(arm._rs_home_confirmed(path))
        arm._velocity[4] = .051
        self.assertFalse(arm._rs_home_confirmed(path))
        arm._velocity.fill(0.)
        arm._axis_stamps[4] = 10.501
        self.assertFalse(arm._rs_home_confirmed(path))

    def test_stuck_encoder_never_reports_home(self):
        motor = self.motors[5]
        motor.pos = outside = np.deg2rad(1.001)
        send = motor.send_mit

        def stuck(*args):
            send(*args)
            motor.pos = outside

        motor.send_mit = stuck
        with self.assertRaisesRegex(HomeHoldingError, "Joint homing timed out"):
            with self.ctrl:
                pass
        self.assertFalse(any(m.disabled for m in self.motors))
        self.assertGreater(motor.pos, np.deg2rad(1.))
        self.assertFalse(self.ctrl.homed_and_disabled)
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            self.ctrl.move_to_pose(.30, 0., .25)
        motor.send_mit = send
        self.ctrl.end()
        self.assertTrue(self.ctrl.homed_and_disabled)

    def test_stale_frame_during_home_aborts_and_disables(self):
        motor = self.motors[0]
        send = motor.send_mit

        def lose_feedback(pos, *args):
            send(pos, *args)
            if pos < .95 * self.q[0]:
                motor.stale = True

        motor.send_mit = lose_feedback
        with self.assertRaisesRegex(RuntimeError, "stale feedback from joint1"):
            with self.ctrl:
                pass
        self.assertTrue(all(m.disabled for m in self.motors))
        self.assertGreater(motor.reference, 0.)

    def test_direct_stop_can_interrupt_shutdown(self):
        self.ctrl.start()
        errors = []

        def home():
            try:
                self.ctrl.end()
            except RuntimeError as exc:
                errors.append(str(exc))

        worker = Thread(target=home)
        worker.start()
        with self.ctrl._changed:
            self.assertTrue(self.ctrl._changed.wait_for(lambda: self.ctrl._home is not None, 1.))
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            self.ctrl.move_to_ik(*self.ctrl.get_position())
        self.ctrl.end(home=False)
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, ["Joint homing interrupted"])
        self.assertTrue(all(m.disabled for m in self.motors))
        self.assertGreater(self.motors[5].reference, np.deg2rad(.5))

    def test_refuse_before_enabling(self):
        self.motors[2].pos = np.deg2rad(-2.001)
        with self.assertRaisesRegex(ValueError, "joint3"):
            self.ctrl.start()
        self.assertFalse(any(m.enabled or m.in_mode or m.disabled for m in self.motors))

    def test_zero_feedback_and_all_mit_position_targets(self):
        self.motors[3].pos = np.deg2rad(2.)  # Keep Link5 clear while testing negative feedback.
        self.motors[1].pos = np.deg2rad(-.05)
        self.motors[2].pos = np.deg2rad(-.01953)
        commands = [[], []]
        for motor, targets in zip(self.motors[1:3], commands):
            def record(pos, *args, send=motor.send_mit, samples=targets):
                samples.append(pos)
                send(pos, *args)
            motor.send_mit = record
        with self.ctrl as ctrl:
            self.assertTrue(ctrl.move_to_ik(*ctrl.get_position(), timeout=2))
        for targets in commands:
            self.assertEqual(targets[0], 0.)
            self.assertGreater(len(targets), 1)
            self.assertGreaterEqual(min(targets), 0.)

    def test_feedback_allowance_only_at_j2_j3_zero(self):
        policy = self.ctrl._policy
        tolerance_deg = [0., .2, 2., 0., 0., 0.]
        for i in range(6):
            q = self.q.copy()
            q[i] = policy.low[i] - np.deg2rad(tolerance_deg[i])
            self.assertFalse(policy.feedback_violations(q)[i])
            q[i] -= np.deg2rad(.001)
            self.assertTrue(policy.feedback_violations(q)[i])
            q[i] = policy.high[i] + np.deg2rad(.001)
            self.assertTrue(policy.feedback_violations(q)[i])

    def test_j3_confirmed_zero_changes_only_its_feedback_minimum(self):
        self.motors[3].pos = np.deg2rad(2.)
        arm = PolicyIK(config_path="rebotarm_rs.yaml", j3_zero_tolerance_deg=.10)
        arm._bus.channel = self.ctrl._bus.channel
        default, extended = self.ctrl._policy, arm._policy
        expected = default.feedback_low.copy()
        expected[2] = np.deg2rad(-.10)
        np.testing.assert_array_equal(extended.feedback_low, expected)
        np.testing.assert_array_equal(extended.low, default.low)
        np.testing.assert_array_equal(extended.high, default.high)
        motor = self.motors[2]
        motor.pos = np.deg2rad(-.101)
        with self.assertRaisesRegex(ValueError, "joint3"):
            arm.start()
        self.assertFalse(any(m.enabled or m.in_mode for m in self.motors))
        motor.pos = np.deg2rad(-.10)
        motor.send_mit = mock.Mock(wraps=motor.send_mit)
        with arm:
            self.assertTrue(arm.move_to_ik(*arm.get_position(), timeout=2.))
        targets = [call.args[0] for call in motor.send_mit.call_args_list]
        self.assertEqual(targets[0], 0.)
        self.assertGreater(len(targets), 1)
        self.assertGreaterEqual(min(targets), 0.)
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_unsupported_j3_tolerance_rejected_before_connect(self):
        for value in (-.10, .101, 2.001, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "j3_zero_tolerance_deg"):
                PolicyIK(config_path="rebotarm_rs.yaml", j3_zero_tolerance_deg=value)
        self.transport.assert_not_called()

    def test_j3_two_degree_zero_feedback(self):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", j2_zero_tolerance_deg=.10, j3_zero_tolerance_deg=2.)
        arm._bus.channel = self.ctrl._bus.channel
        motor = self.motors[2]
        motor.pos = np.deg2rad(-2.001)
        with self.assertRaisesRegex(ValueError, "joint3 measured -2.00100"):
            arm.start()
        self.assertFalse(any(m.in_mode or m.enabled for m in self.motors))

        for angle in (-2., -.17334, 0., 2.):
            q = self.q.copy()
            q[2] = np.deg2rad(angle)
            arm._policy.reset(q)
            self.assertEqual(arm._policy.reference[2], max(0., q[2]))
        # In this posture the packaged geometry reports contact at -2 degrees.
        motor.pos = np.deg2rad(-2.)
        with self.assertRaisesRegex(RuntimeError, "collision model"):
            arm.start()
        self.assertFalse(any(m.in_mode or m.enabled for m in self.motors))
        motor.pos = np.deg2rad(-.17334)
        # Inside the feedback limits, but folded into the J2 motor at this wrist angle.
        with self.assertRaisesRegex(RuntimeError, "link2 ↔ link5"):
            arm.start()
        self.assertFalse(any(m.in_mode or m.enabled for m in self.motors))
        self.motors[3].pos = np.deg2rad(2.)
        motor.send_mit = mock.Mock(wraps=motor.send_mit)
        try:
            arm.start()
        finally:
            arm.end(home=False)
        targets = [call.args[0] for call in motor.send_mit.call_args_list]
        self.assertEqual(targets[0], 0.)
        self.assertGreaterEqual(min(targets), 0.)

    def test_confirmed_j2_j3_zero_lower_bounds_and_commands(self):
        self.motors[3].pos = np.deg2rad(2.)
        with self.assertRaisesRegex(ValueError, "j2_zero_tolerance_deg"):
            PolicyIK(config_path="rebotarm_rs.yaml", j2_zero_tolerance_deg=.126)
        arm = PolicyIK(config_path="rebotarm_rs.yaml", j2_zero_tolerance_deg=.10, j3_zero_tolerance_deg=.125)
        arm._bus.channel = self.ctrl._bus.channel
        for motor, angle in zip(self.motors[1:3], [-.101, -.126]):
            motor.pos = np.deg2rad(angle)
            motor.send_mit = mock.Mock(wraps=motor.send_mit)
        with self.assertRaisesRegex(ValueError, r"joint2 measured -0.10100.*joint3 measured -0.12600"):
            arm.start()
        self.assertFalse(any(m.enabled or m.in_mode for m in self.motors))
        self.motors[1].pos, self.motors[2].pos = np.deg2rad([-.10, -.125])
        with arm:
            self.assertEqual(len(arm.get_pose()), 6)
        for motor in self.motors[1:3]:
            self.assertTrue(motor.disabled)
            self.assertEqual(motor.reference, 0.)
            self.assertGreaterEqual(min(call.args[0] for call in motor.send_mit.call_args_list), 0.)

    def test_j2_extended_zero_feedback(self):
        arm = PolicyIK(config_path="rebotarm_rs.yaml", j2_zero_tolerance_deg=.125)
        q = self.q.copy()
        for angle in (-.10498, -.125):
            q[1] = np.deg2rad(angle)
            arm._policy.reset(q)
            self.assertEqual(arm._policy.reference[1], 0.)
        q[1] = np.deg2rad(-.12501)
        with self.assertRaisesRegex(ValueError, "joint2"):
            arm._policy.reset(q)

    def test_partial_enable(self):
        self.motors[2].fail_send = True
        with self.assertRaisesRegex(OSError, "MIT transport error"):
            self.ctrl.start()
        self.assertEqual([m.disabled for m in self.motors], [True, True, True, False, False, False])

    def test_fresh_registers_through_slow_six_axis_takeover(self):
        for m in self.motors:
            read, enable = m.robstride_get_param_f32, m.enable

            def read_register(register, timeout, read=read):
                sleep(.0085)
                return read(register, timeout)

            def acknowledge(enable=enable):
                sleep(.016)  # Six handshakes alone exceed the 66.7 ms freshness window.
                enable()

            m.robstride_get_param_f32 = mock.Mock(side_effect=read_register)
            m.enable = acknowledge
        with self.ctrl as ctrl:
            self.assertTrue(ctrl.move_to_ik(*ctrl.get_position(), timeout=2))
        self.assertTrue(all(m.robstride_get_param_f32.call_count >= 8 for m in self.motors))
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_stale_post_enable_register_aborts_before_hold(self):
        third = self.motors[2]
        read = third.robstride_get_param_f32

        def late_register(register, timeout):
            if third.enabled:
                sleep(.085)
            return read(register, timeout)

        third.robstride_get_param_f32 = late_register
        with self.assertRaisesRegex(RuntimeError, "After enabling joint3: joint3 register: pose age"):
            self.ctrl.start()
        self.assertEqual(third.sequence, 0)
        self.assertEqual([m.disabled for m in self.motors], [True, True, True, False, False, False])

    def test_expired_batch_rechecks_measured_pose(self):
        third = self.motors[2]
        delayed = False

        def delay_after_fast_registers():
            nonlocal delayed
            if third.enabled and not delayed:
                delayed = True
                sleep(.08)
                self.motors[1].pos += .06
            return 0, 0

        third.robstride_get_fault_report = delay_after_fast_registers
        with self.assertRaisesRegex(RuntimeError, "joint2 tracking error"):
            self.ctrl.start()
        self.assertTrue(delayed)
        self.assertEqual(third.sequence, 0)
        self.assertEqual([m.disabled for m in self.motors], [True, True, True, False, False, False])

    def test_motion_during_enable_does_not_change_hold_target(self):
        third = self.motors[2]
        enable = third.enable

        def enable_with_drift():
            enable()
            self.motors[0].pos += .05

        third.enable = enable_with_drift
        with self.assertRaisesRegex(RuntimeError, "joint1 tracking error"):
            self.ctrl.start()
        self.assertEqual(third.sequence, 0)
        self.assertEqual([m.disabled for m in self.motors], [True, True, True, False, False, False])

    def test_first_streamed_frame_may_arrive_after_handoff(self):
        motor = self.motors[4]
        snapshot = motor.get_state_snapshot
        motor.get_state_snapshot = lambda: None if motor.sequence < 6 else snapshot()
        with self.ctrl as ctrl:
            self.assertEqual(len(ctrl.get_position()), 3)
            self.assertGreaterEqual(motor.sequence, 6)

    def test_no_stream_after_enable_aborts_and_releases_six_axes(self):
        self.motors[-1].get_state_snapshot = lambda: None
        with self.assertRaisesRegex(RuntimeError, "pose age"):
            self.ctrl.start()
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_brief_repeated_sequence_does_not_pause_motion_or_home(self):
        arm = self.ctrl.start()
        motor = self.motors[3]
        snapshot = motor.get_state_snapshot
        repeated = False

        def repeat_once():
            nonlocal repeated
            sample = snapshot()
            if arm._goal is not None and self.motors[0].reference > self.q[0] + .005 and not repeated:
                sample.feedback_sequence = arm._bus.sequences[3]
                repeated = True
            return sample

        endpoint = self.q.copy()
        endpoint[0] += .03
        goal = arm._policy.fk(endpoint)[0]
        with mock.patch.object(motor, "get_state_snapshot", repeat_once), mock.patch.object(
                arm._geometry, "plan", return_value=([self.q.copy(), endpoint], endpoint)):
            self.assertTrue(arm.move_to_ik(*goal, timeout=3))
        self.assertTrue(repeated)
        self.assertIsNone(arm.pop_hold_notice())
        arm.end()
        self.assertTrue(arm.homed_and_disabled)

    def test_planner_result_discarded_if_hold_started_during_solve(self):
        arm = self.ctrl.start()
        goal = arm.get_position()

        def delayed_plan(measured, *args):
            with arm._changed:
                epoch = arm._hold_epoch
                with mock.patch.object(arm._policy, "fk", side_effect=RuntimeError("FK unavailable")):
                    self.assertTrue(arm._changed.wait_for(lambda: arm._hold_epoch != epoch, 1.))
            return [measured, measured], measured

        with mock.patch.object(arm._geometry, "plan", delayed_plan):
            with self.assertRaisesRegex(MotionRejected, "FK unavailable"):
                arm.move_to_ik(*goal)
        self.assertIsNone(arm._goal)
        self.assertFalse(any(m.disabled for m in self.motors))

    def test_same_sequence_cannot_refresh_a_frozen_axis(self):
        arm = self.ctrl.start()
        motor = self.motors[1]
        snapshot = motor.get_state_snapshot

        def stuck_sequence():
            sample = snapshot()
            sample.feedback_sequence = arm._bus.sequences[1]
            sample.feedback_age_s = 0.
            return sample

        with mock.patch.object(motor, "get_state_snapshot", stuck_sequence):
            with arm._changed:
                self.assertTrue(arm._changed.wait_for(lambda: arm._fault, 1.))
            with self.assertRaisesRegex(ControlFault, "pose age"):
                arm.end()
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_forward_kinematics_error_allows_joint_hold_and_new_goal_after_recovery(self):
        arm = self.ctrl.start()
        goal = arm.get_position()
        with mock.patch.object(arm._policy, "fk", side_effect=RuntimeError("FK unavailable")):
            with arm._changed:
                self.assertTrue(arm._changed.wait_for(lambda: arm._hold_reason, 1.))
            self.assertIn("FK unavailable", arm.pop_hold_notice())
            self.assertEqual(len(arm.get_joint_positions()), 6)
            with self.assertRaisesRegex(MotionRejected, "FK unavailable"):
                arm.move_to_ik(*goal)
            self.assertFalse(any(m.disabled for m in self.motors))
        with arm._changed:
            self.assertTrue(arm._changed.wait_for(lambda: arm._xyz is not None, 1.))
        self.assertTrue(arm.move_to_ik(*goal))

    def test_motion_exception_with_unverifiable_hold_faults(self):
        arm = self.ctrl.start()
        goal = arm.get_position()
        def cannot_verify(*args):
            raise RuntimeError("hold check failed")
        with mock.patch.object(arm, "_advance_motion", side_effect=RuntimeError("motion error")), \
                mock.patch.object(arm, "_hold_measured", cannot_verify):
            with self.assertRaisesRegex(ControlFault, "motion error.*hold check failed"):
                arm.move_to_ik(*goal)
        with self.assertRaises(ControlFault):
            arm.end()
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_uncaught_application_exception_waits_for_explicit_home(self):
        with self.assertRaisesRegex(PositionHoldingError, "display error"):
            with self.ctrl:
                raise RuntimeError("display error")
        np.testing.assert_allclose([m.reference for m in self.motors], self.q)
        self.assertFalse(any(m.disabled for m in self.motors))
        self.ctrl.end()
        self.assertTrue(self.ctrl.homed_and_disabled)

    def test_stale_feedback_does_not_report_arrival(self):
        self.ctrl.start()
        target = self.ctrl.get_position()
        self.motors[1].stale = True
        with self.assertRaisesRegex(RuntimeError, r"joint2 \(age 1000\.0 ms, limit 66\.7 ms\)"):
            self.ctrl.move_to_ik(*target)
        with self.assertRaisesRegex(RuntimeError, "joint2"):
            self.ctrl.end()
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_start_freezes_gc_during_servo_and_unfreezes_on_end(self):
        import gc
        from time import monotonic

        self.assertEqual(gc.get_freeze_count(), 0)
        with self.ctrl:
            self.assertGreater(gc.get_freeze_count(), 0)
            t0 = monotonic()
            gc.collect()
            self.assertLess(monotonic() - t0, 0.015)
        self.assertEqual(gc.get_freeze_count(), 0)

    def test_refinement_stalled_reapproaches_once_then_fails_safely(self):
        from rebot_policyik_sdk.motion import PlannedMotion, RefinementStalled

        with self.ctrl as arm:
            target = np.array(arm.get_position()) + [.004, 0., 0.]
            calls = []
            real_advance = PlannedMotion.advance

            def stall_once(motion, *args, **kwargs):
                if not calls:
                    calls.append("stalled")
                    raise RefinementStalled("Simulated stall during first attempt")
                return real_advance(motion, *args, **kwargs)

            report = {}
            with mock.patch.object(PlannedMotion, "advance", stall_once):
                self.assertTrue(arm.move_to_ik(*target, timeout=8., diagnostics=report))
            self.assertEqual(report["reapproaches"], 1)

            # A persistent stall must stop after at most one re-approach and keep holding.
            attempts = []

            def stall_always(motion, *args, **kwargs):
                attempts.append(id(motion))
                raise RefinementStalled("Persistent fine stall")

            report2 = {}
            with mock.patch.object(PlannedMotion, "advance", stall_always):
                with self.assertRaisesRegex(RefinementStalled, "Persistent fine stall"):
                    arm.move_to_ik(*target, timeout=5., diagnostics=report2)
            self.assertEqual(report2["reapproaches"], 1)
            self.assertEqual(len(set(attempts)), 2)
            self.assertFalse(any(m.disabled for m in self.motors))

    def test_end_interrupts_blocking_move_and_releases_bus(self):
        self.ctrl.start()
        target = np.array(self.ctrl.get_position()) + [.03, 0., 0.]
        cancelled = Event()

        def move():
            try:
                self.ctrl.move_to_ik(*target)
            except RuntimeError:
                cancelled.set()

        worker = Thread(target=move)
        worker.start()
        sleep(.06)
        self.ctrl.end()
        worker.join(timeout=1)
        self.assertTrue(cancelled.is_set())
        self.assertFalse(worker.is_alive())
        with self.ctrl:
            self.assertEqual(len(self.ctrl.get_position()), 3)


if __name__ == "__main__":
    unittest.main()
