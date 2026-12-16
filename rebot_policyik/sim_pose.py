"""Compare example 10's staged and blended pose control on an identified MuJoCo plant."""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

from motorbridge import Mode
import numpy as np

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.cli import quiet_planner
from rebot_policyik_sdk.motion_planner import rotation_error
from rebot_policyik_sdk.servo_io import FINE_SPEED_DEG_S
from .sdk_shadow_plant import Plant


def simulate(config, goal, payload_kg=0., *, blend=True):
    """Run the SDK's two clocks in simulated time. Never call connect() or start()."""
    arm = PolicyIK(config_path=config, pose_blend=blend, max_joint_speed=np.deg2rad(40.),
                   max_fine_speed=np.deg2rad(FINE_SPEED_DEG_S))
    cfg, policy, bus = arm.hardware_config, arm._policy, arm._bus
    start = arm._geometry.home.copy()
    plant = Plant(start, np.zeros(6), cfg.rate, cfg, payload_kg=payload_kg)
    bus.bus = SimpleNamespace(poll_feedback_once=lambda: None)
    bus.motors = plant.handles
    for motor in plant.handles:
        motor.ensure_mode(Mode.MIT, 0.)
        motor.enable()
        bus.enabled.append(motor)
    policy.reset(start)
    _, rotation, _ = policy.fk(start)
    goal = np.asarray(goal, dtype=float)
    path, _ = arm._geometry.plan(start, goal, .001, rotation=rotation)
    arm._previous_q = start
    arm._velocity = np.zeros(6)
    arm._ready = arm._running = True
    arm._tolerance = .001
    arm._deadline = 60.
    arm._gravity = arm._compute_gravity(start)
    arm._axis_stamps = np.zeros(6)
    arm._stamp = t = 0.
    period = plant.period

    commands, speeds, torques = [], [], []
    # Exercise the SDK's send and feedback checks, including hold transitions.
    with patch("rebot_policyik_sdk.controller.monotonic", lambda: t), \
            patch("rebot_policyik_sdk.rs_bus.monotonic", lambda: t), arm._changed:
        motion = arm._motion = arm._install_path(path, arm._speed, goal, rotation=rotation)
        arm._goal = goal
        next_feedback = arm._feedback_dt()
        for tick in range(1, int(arm._deadline * cfg.rate)):
            t = tick * period
            due = t + 1e-10 >= next_feedback
            arm._send_tick(t - period, period, due, arm._hold_epoch)
            if not motion.traversing and motion.index >= len(motion.waypoints) - 1:
                commands.append(plant.velocities.copy())
                speeds.append(plant.data.qvel.copy())
                torques.append(plant.feedforward.copy())
            if due:
                arm._feedback_tick(None)
                next_feedback += arm._feedback_dt()
            if arm._motion_error:
                raise arm._motion_error
            if motion.done:
                break
        else:
            raise TimeoutError("Simulated pose did not settle within 60 seconds")

    speed = np.max(np.abs(commands), axis=1)
    command_step = np.max(np.abs(np.diff(commands, axis=0)))
    torque_step = np.max(np.abs(np.diff(torques, axis=0)))
    return dict(arm=cfg.arm, calibrated_urdf=str(cfg.gravity_urdf), payload_kg=payload_kg, xyz_m=goal.tolist(),
                pose_blend=blend, blend_updates=motion.blend_updates, policy_evaluations=motion.policy_evaluations,
                arrival_s=round(t, 4), position_mm=round(1000 * np.linalg.norm(arm._xyz - goal), 4),
                rotation_deg=round(np.rad2deg(np.linalg.norm(rotation_error(rotation, arm._rotation))), 4),
                reference_restarts=int(np.count_nonzero((speed[:-1] == 0.) & (speed[1:] > 0.))),
                post_path_peak_speed_deg_s=round(np.rad2deg(np.max(np.abs(speeds))), 4),
                post_path_peak_feedforward_step_nm=round(torque_step, 5),
                post_path_peak_command_step_deg_s=round(np.rad2deg(command_step), 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="rebotarm_rs.yaml")
    parser.add_argument("--xyz", type=float, nargs=3, default=[.3, .3, .3])
    parser.add_argument("--payload-kg", type=float, default=0.)
    args = parser.parse_args()
    quiet_planner()
    for blend in (False, True):
        print(json.dumps(simulate(args.config, args.xyz, args.payload_kg, blend=blend), allow_nan=False))


if __name__ == "__main__":
    main()
