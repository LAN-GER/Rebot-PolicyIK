"""Exercise the interactive hardware example with memory-backed motors."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import pty
from runpy import run_path
import sys
from time import sleep
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from rebot_policyik_sdk import PolicyIK, __version__
from rebot_policyik_sdk.console import print_motion_report, run_console
from rebot_policyik_sdk.motion import MotionRejected
from test_policyik_sdk import Motor


class PoseConsoleSpeed(unittest.TestCase):
    def test_handoff_details_use_peak_absolute_step_in_degrees_and_nm(self):
        samples = [dict(velocity_rad_s=np.deg2rad([v, 0, 0, 0, 0, 0]), torque_nm=[0, tau, 0, 0, 0, 0],
                        t_s=i * .005, phase="fine", extra_damping_nm=None, friction_nm=None)
                   for i, (v, tau) in enumerate([(1., 4.), (.875, 3.75), (.9, 3.8)])]
        report = dict(stage="refinement", elapsed_s=.5, position_error_mm=.8,
                      measured_xyz_m=[.3, 0., .3], policy_evaluations=3, tcp_peak_mm=2.,
                      tracking_error_deg=None, encoder_speed_deg_s=None, motor_speed_deg_s=None,
                      reference_peak_deg=[0.] * 6, encoder_peak_deg=[0.] * 6, fine_handoff=samples)
        output = StringIO()
        with redirect_stdout(output):
            print_motion_report(report, details=True)
        self.assertIn("0.125°/s · 0.250 Nm", output.getvalue())
        self.assertIn("J2, fine", output.getvalue())
        self.assertIn("5.00 ms", output.getvalue())

    def test_pose_output_levels_and_explicit_end_state(self):
        from unittest.mock import Mock
        from rebot_policyik_sdk.pose_console import interact

        arm, ctrl = Mock(), Mock()
        arm.policy.frame = "gripper_end"
        arm.policy.get_pose.return_value = [.3, .4, .4, 0., 0., 0.]
        arm.policy.pop_hold_notice.return_value = None

        def arrive(*args, diagnostics):
            diagnostics.update(elapsed_s=6.81, position_error_mm=.3, rotation_error_deg=.02,
                               policy_evaluations=48, blend_updates=11)
            return True

        ctrl.move_to_ik.side_effect = arrive
        for options in ({}, {"details": True}, {"verbose": True}):
            with self.subTest(options=options), patch.object(sys, "stdin", StringIO(".3 .4 .4\nend_state\nq\n")), \
                    patch("rebot_policyik_sdk.pose_console.print_motion_report") as full, \
                    redirect_stdout(StringIO()) as output:
                interact(ctrl, arm, **options)
                text = output.getvalue()
                self.assertEqual(text.count("已到位"), 1)
                if options.get("verbose"):
                    full.assert_called_once()
                    self.assertEqual(text.count("末端位姿"), 3)
                else:
                    full.assert_not_called()
                    self.assertEqual(text.count("末端位姿"), 1)
                if options.get("details"):
                    self.assertIn("6.81 s · 误差 0.30 mm / 0.02° · PPO 48（融合 11）", text)
                else:
                    self.assertNotIn("PPO 48", text)

    def test_version_skips_hardware_initialization(self):
        example = Path(__file__).resolve().parents[1] / "examples/10_policyIK_pose.py"
        output = StringIO()
        with patch("rebot_policyik_sdk.actuator.PolicyIK") as make_arm:
            main = run_path(str(example))["main"]
            with redirect_stdout(output), self.assertRaises(SystemExit) as end:
                main(["--version"])
            self.assertEqual(end.exception.code, 0)
            self.assertIn(f"版本/Version · SDK {__version__}", output.getvalue())
            make_arm.assert_not_called()

    def test_joint_speed_units_and_limit_before_connecting(self):
        example = Path(__file__).resolve().parents[1] / "examples/10_policyIK_pose.py"
        with patch("rebot_policyik_sdk.actuator.PolicyIK") as make_arm:
            main = run_path(str(example))["main"]
            make_arm.return_value.hardware_config.rate = 250.
            for args, degrees in (([], 40.), (["--max-joint-speed-deg-s", "4"], 4.)):
                with self.subTest(degrees=degrees), patch.object(sys, "stdin", StringIO("q\n")), redirect_stdout(StringIO()):
                    main(args)
                    self.assertEqual(make_arm.call_args.kwargs["j2_zero_tolerance_deg"], .2)
                    self.assertEqual(make_arm.call_args.kwargs["j3_zero_tolerance_deg"], 2.)
                    self.assertAlmostEqual(make_arm.call_args.kwargs["max_joint_speed"], np.deg2rad(degrees))
                    self.assertAlmostEqual(make_arm.call_args.kwargs["max_fine_speed"], np.deg2rad(min(5., degrees)))
                    self.assertAlmostEqual(make_arm.call_args.kwargs["max_home_speed"], np.deg2rad(45.))
                    self.assertTrue(make_arm.call_args.kwargs["pose_blend"])
            with redirect_stdout(StringIO()):
                main(["--check-only", "--no-pose-blend"])
            self.assertFalse(make_arm.call_args.kwargs["pose_blend"])
            make_arm.reset_mock()
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                main(["--max-joint-speed-deg-s", "91"])
            make_arm.assert_not_called()


class PositionConsole(unittest.TestCase):
    def setUp(self):
        self.arm = PolicyIK(config_path="rebotarm_rs.yaml")
        self.arm._bus.channel = f"console-{uuid4().hex}"
        angles = np.deg2rad([1., 1.5, 1., -.7, .4, 1.7])
        self.motors = [Motor(angle) for angle in angles]
        bus = patch("rebot_policyik_sdk.rs_bus.Controller")
        bus.start().return_value.add_robstride_motor.side_effect = lambda i, host, model: self.motors[i-1]
        self.addCleanup(bus.stop)
        self.output = StringIO()
        example = Path(__file__).resolve().parents[1] / "examples/policyik_xyz.py"
        with patch("rebot_policyik_sdk.PolicyIK", return_value=self.arm) as self.make_arm:
            self.main = run_path(str(example))["main"]

    def test_forwards_j3_zero_tolerance(self):
        with patch.object(sys, "stdin", StringIO("q\n")), redirect_stdout(self.output):
            self.assertEqual(self.main(["--config", "arm.yaml", "--j3-zero-tolerance-deg", "0.10"]), 0)
        self.make_arm.assert_called_once_with(config_path="arm.yaml", max_home_speed=np.deg2rad(45.),
                                              j2_zero_tolerance_deg=.2, j3_zero_tolerance_deg=.10)

    def test_pose_timeout_reports_the_snapshot_before_recovery(self):
        example = Path(__file__).resolve().parents[1] / "examples/10_policyIK_pose.py"
        main = run_path(str(example))["main"]
        make_pose_arm = patch("rebot_policyik_sdk.actuator.PolicyIK", return_value=self.arm)
        make_pose_arm.start()
        self.addCleanup(make_pose_arm.stop)
        for motor in self.motors:
            def snapshot(read=motor.get_state_snapshot):
                sample = read()
                sample.state.vel = 0.
                return sample
            motor.get_state_snapshot = snapshot
        reports = []
        move = self.arm.move_to_pose
        def capture(*args, **kwargs):
            result = move(*args, **kwargs)
            reports.append(kwargs["diagnostics"].copy())
            return result
        with patch.object(self.arm, "move_to_pose", capture), redirect_stdout(self.output):
            with patch.object(sys, "stdin", StringIO("0.3 0.3 0.3\nstate\nq\n")):
                self.assertEqual(main(["--timeout", ".5", "--verbose"]), 0)
        self.assertTrue(self.arm.homed_and_disabled)
        report, = reports
        error = np.linalg.norm(np.asarray(report["measured_xyz_m"]) - [.3, .3, .3]) * 1000
        self.assertAlmostEqual(report["position_error_mm"], error)
        np.testing.assert_array_equal(report["motor_speed_deg_s"], np.zeros(6))
        output = self.output.getvalue()
        self.assertIn("目标超时，保持位置", output)
        self.assertIn("J1–J6（弧度）", output)
        self.assertIn("参考轨迹进度", output)
        self.assertIn(f"位置误差 {error:.2f} mm", output)
        self.assertIn("姿态误差", output)
        self.assertIn("驱动帧速度", output)

    def test_hold_between_inputs_then_home(self):
        stdin = StringIO()
        lines = iter(["", "0.3 nan 0.2", "5 0 0", "next", "q"])

        def read():
            self.assertFalse(any(m.disabled for m in self.motors))
            references = [m.reference for m in self.motors]
            sequences = [m.sequence for m in self.motors]
            sleep(.08)
            self.assertEqual(references, [m.reference for m in self.motors])
            self.assertTrue(all(m.sequence > n for m, n in zip(self.motors, sequences)))
            line = next(lines)
            if line == "next":
                x, y, z = self.arm.get_position()
                line = f"{x} {y} {z - .002}"
            return line + "\n"

        with patch.object(sys, "stdin", stdin), patch.object(stdin, "readline", read), redirect_stdout(self.output):
            self.assertEqual(self.main(["--up-5mm"]), 0)
        self.assertEqual(self.output.getvalue().count("Reached"), 2)
        self.assertIn("三个有限数值", self.output.getvalue())
        self.assertIn("目标超过最大臂展", self.output.getvalue())
        self.assertIn("maximum geometric reach", self.output.getvalue())
        self.assertNotIn("驱动帧速度", self.output.getvalue())
        self.assertTrue(all(m.disabled and m.reference == 0. for m in self.motors))
        self.assertLessEqual(max(abs(m.pos) for m in self.motors), np.deg2rad(.5))

    def test_initial_absolute_target_timeout_accepts_next_goal(self):
        with patch.object(sys, "stdin", StringIO("0.30 0 0.22\nq\n")), redirect_stdout(self.output):
            result = self.main(["0.30", "-0.01", "0.23", "--timeout", "0.001", "--details"])
        self.assertEqual(result, 0)
        self.assertEqual(self.output.getvalue().count("Timed out"), 2)
        self.assertEqual(self.output.getvalue().count("结束阶段：规划"), 2)
        self.assertIn("已发送位置参考相对本次起点的最大变化", self.output.getvalue())
        self.assertIn("编码器反馈相对本次起点的最大变化", self.output.getvalue())
        self.assertTrue(all(m.disabled and m.reference == 0. for m in self.motors))

    def test_no_initial_target_and_eof(self):
        with patch.object(sys, "stdin", StringIO()), redirect_stdout(self.output):
            self.assertEqual(self.main([]), 0)
        self.assertNotIn("Target XYZ", self.output.getvalue())
        self.assertTrue(all(m.disabled and m.reference == 0. for m in self.motors))

    def test_idle_terminal_reports_drive_fault_without_a_keypress(self):
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as terminal, patch.object(sys, "stdin", terminal), redirect_stdout(self.output):
            def lose_feedback():
                self.motors[0].stale = True
                return True

            with patch.object(terminal, "isatty", lose_feedback):
                with redirect_stderr(self.output):
                    self.assertEqual(self.main([]), 1)
                self.assertIn("stale feedback from joint1", self.output.getvalue())
        self.assertTrue(all(m.disabled for m in self.motors))

    def test_application_error_shows_cause_and_waits_for_operator_before_homing(self):
        def broken_display(arm):
            raise RuntimeError("display unavailable")

        def operator():
            self.assertFalse(any(m.disabled for m in self.motors))
            self.assertIn("display unavailable", self.output.getvalue())
            self.assertIn("会话暂停", self.output.getvalue())
            return "q\n"

        with redirect_stdout(self.output), patch.object(sys, "stdin", StringIO()) as stream:
            with patch.object(stream, "readline", operator), patch("rebot_policyik_sdk.console.select.select",
                                                                  return_value=([1], [], [])):
                self.assertEqual(run_console(self.arm, broken_display), 1)
        self.assertTrue(self.arm.homed_and_disabled)

    def exercise_blocked_home(self, operator_command):
        plan = self.arm._geometry.plan
        attempts = []
        def blocked_once(measured, goal, *args):
            if goal is None:
                attempts.append(True)
                if len(attempts) == 1:
                    raise MotionRejected("return path blocked")
            return plan(measured, goal, *args)

        def operator():
            self.assertFalse(any(m.disabled for m in self.motors))
            counts = [m.sequence for m in self.motors]
            sleep(.08)
            self.assertTrue(all(m.sequence > n for m, n in zip(self.motors, counts)))
            return operator_command + "\n"

        with patch.object(self.arm._geometry, "plan", side_effect=blocked_once), redirect_stdout(self.output):
            with patch("rebot_policyik_sdk.console.select.select", return_value=([1], [], [])):
                with patch.object(sys, "stdin", StringIO()) as stream, patch.object(stream, "readline", operator):
                    self.assertEqual(run_console(self.arm, lambda arm: None), 1)
        self.assertIn("回零暂停", self.output.getvalue())
        self.assertTrue(all(m.disabled for m in self.motors))
        return len(attempts)

    def test_blocked_home_holds_until_operator_retries(self):
        self.assertEqual(self.exercise_blocked_home("q"), 2)
        self.assertTrue(self.arm.homed_and_disabled)

    def test_blocked_home_holds_until_explicit_manual_disable(self):
        self.assertEqual(self.exercise_blocked_home("disable"), 1)
        self.assertFalse(self.arm.homed_and_disabled)
        self.assertIn("手动指令失能", self.output.getvalue())
        self.assertNotIn("六轴已回零", self.output.getvalue())
