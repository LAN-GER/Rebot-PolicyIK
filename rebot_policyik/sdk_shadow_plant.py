"""Run the installed hardware SDK against an in-memory plant."""

import json
from pathlib import Path
import sys
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from rebot_policyik_sdk import PolicyIK, __version__
from rebot_policyik_sdk.cli import quiet_planner, run_cli
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG, load_config
from rebot_policyik_sdk.policy import JOINTS
from rebot_policyik_sdk.servo_io import DEFAULT_J2_ZERO_DEG, DEFAULT_J3_ZERO_DEG
import mujoco
import numpy as np
from motorbridge import Mode


class Plant:
    def __init__(self, start, offset, rate, config=None):
        xml = Path(__file__).resolve().parents[1] / "models/rs/reach.xml"
        if config is not None and config.arm == "dm":
            xml = config.collision_model
        self.model = m = mujoco.MjModel.from_xml_path(str(xml))
        self.data = d = mujoco.MjData(m)
        self.ids = [m.actuator(name + "_servo").id for name in JOINTS]
        self.idx = [m.joint(name).qposadr[0] for name in JOINTS]
        m.opt.timestep = 1 / rate
        m.actuator_ctrllimited[self.ids] = False
        d.qpos[self.idx] = start
        if config is None or config.arm == "rs":
            for name in ("joint7", "joint_left", "joint_right"):
                d.joint(name).qpos[0] = .02
            d.actuator("joint7_servo").ctrl[0] = .02
        mujoco.mj_forward(m, d)
        self.offset = offset
        self.references = np.asarray(start).copy()
        self.drive_reference = self.references.copy()
        # The replay starts from a settled pose, so initialize the simulated
        # drive's integrator with the static load. This is not a host torque command.
        self.drive_integral = d.qfrc_bias[[m.joint(name).dofadr[0] for name in JOINTS]].copy()
        self.origin = None
        self.trace = []
        self.handles = [MemoryMotor(self, i) for i in range(6)]

    def send(self, i, pos, vel, kp, kd, tau):
        m, d = self.model, self.data
        aid = self.ids[i]
        self.references[i] = pos
        m.actuator_gainprm[aid, 0] = kp
        m.actuator_biasprm[aid, 1:3] = [-kp, -kd]
        d.ctrl[aid] = pos - self.offset[i] + (tau + kd * vel) / kp
        self._step_after_send(i)

    def send_pos_vel(self, i, pos, vlim):
        """Approximate the DM drive with a rate-limited reference and bounded integral."""
        m, d = self.model, self.data
        self.references[i] = pos
        dt = m.opt.timestep
        self.drive_reference[i] += np.clip(pos - self.drive_reference[i], -vlim * dt, vlim * dt)
        target = self.drive_reference[i] - self.offset[i]
        aid = self.ids[i]
        kp = m.actuator_gainprm[aid, 0]
        lo, hi = m.actuator_forcerange[aid]
        self.drive_integral[i] = np.clip(self.drive_integral[i] + 2 * kp * (target - d.qpos[self.idx[i]]) * dt,
                                         lo, hi)
        d.ctrl[aid] = target + self.drive_integral[i] / kp
        self._step_after_send(i)

    def _step_after_send(self, i):
        if i == 5:
            m, d = self.model, self.data
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if self.origin is not None:
                delta = (d.site("tcp").xpos - self.origin) * 1000
                self.trace.append(dict(t=(len(self.trace) + 1) * m.opt.timestep,
                                       xyz_displacement_mm=delta.tolist(),
                                       error_mm=float(np.linalg.norm(delta - [0, 0, 5])),
                                       collision=bool(d.ncon), reference_rad=self.references.tolist()))
            if d.ncon:
                raise RuntimeError("Contact in MuJoCo control plant")


class MemoryMotor:
    def __init__(self, plant, index):
        self.plant, self.i = plant, index
        self.sequence = 0
        self.enabled = False
        self.mode = None
        self.registers = {}

    def request_feedback(self):
        self.sequence += 1

    def robstride_get_param_f32(self, register, timeout):
        return self.plant.data.qpos[self.plant.idx[self.i]] + self.plant.offset[self.i]

    def get_state(self):
        return SimpleNamespace(pos=self.robstride_get_param_f32(0x7019, 100), status_code=int(self.enabled), fault_code=0)

    def get_state_snapshot(self):
        return SimpleNamespace(state=self.get_state(), feedback_age_s=0., feedback_sequence=self.sequence)

    def robstride_get_fault_report(self):
        return 0, 0

    def ensure_mode(self, mode, timeout):
        self.mode = mode

    def write_register_f32(self, register, value):
        self.registers[register] = value

    def enable(self):
        self.enabled = True

    def send_mit(self, pos, vel, kp, kd, tau):
        assert self.mode == Mode.MIT
        self.sequence += 1
        self.plant.send(self.i, pos, vel, kp, kd, tau)

    def send_pos_vel(self, pos, vlim):
        assert self.mode == Mode.POS_VEL
        self.sequence += 1
        self.plant.send_pos_vel(self.i, pos, vlim)

    def disable(self):
        self.enabled = False

    def close(self):
        pass


def replay(samples, actor, *, config_path=DEFAULT_CONFIG, j2_zero_tolerance_deg=DEFAULT_J2_ZERO_DEG,
           j3_zero_tolerance_deg=DEFAULT_J3_ZERO_DEG):
    arm = PolicyIK(actor_path=actor, config_path=config_path, j2_zero_tolerance_deg=j2_zero_tolerance_deg,
                   j3_zero_tolerance_deg=j3_zero_tolerance_deg)
    policy = arm._policy
    readings = np.asarray([r["q_rad"] for r in samples])
    invalid = np.array([policy.feedback_violations(q) for q in readings])
    details, tolerated = [], []
    for i, name in enumerate(JOINTS):
        if invalid[:, i].any():
            details.append(dict(joint=i+1, outside_frames=int(invalid[:, i].sum()),
                                measured_deg=np.rad2deg([readings[:, i].min(), readings[:, i].max()]).tolist(),
                                allowed_deg=np.rad2deg([policy.feedback_low[i], policy.feedback_high[i]]).tolist()))
        small = (readings[:, i] < policy.low[i]) & ~invalid[:, i]
        if small.any():
            tolerated.append(dict(joint=i+1, frames=int(small.sum()),
                                  min_reading_deg=float(np.rad2deg(readings[small, i].min())),
                                  feedback_min_deg=float(np.rad2deg(policy.feedback_low[i])),
                                  reference_min_deg=float(np.rad2deg(policy.low[i]))))
        above = (readings[:, i] > policy.high[i]) & ~invalid[:, i]
        if above.any():
            tolerated.append(dict(joint=i+1, frames=int(above.sum()),
                                  max_reading_deg=float(np.rad2deg(readings[above, i].max())),
                                  feedback_max_deg=float(np.rad2deg(policy.feedback_high[i])),
                                  reference_max_deg=float(np.rad2deg(policy.high[i]))))
    rate = arm._bus.rate
    setup = dict(controller=arm.controller_name, sdk_version=__version__, rate=rate,
                 j2_zero_tolerance_deg=float(np.rad2deg((policy.low[1] - policy.feedback_low[1])
                                                       + (policy.feedback_high[1] - policy.high[1]))),
                 j3_zero_tolerance_deg=float(np.rad2deg(policy.low[2] - policy.feedback_low[2])),
                 outside_joint_details=details, tolerated_zero_readings=tolerated)
    if details:
        return setup, [], "measured_joints_outside_limits"
    start = np.clip(readings[-1], policy.low, policy.high)
    config = load_config(config_path)
    plant = Plant(start, readings[-1] - start, rate, config)
    fault = None
    arm._bus.channel = "shadow-" + uuid4().hex
    with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
        handles = {j.motor_id: motor for j, motor in zip(arm._bus.joints, plant.handles)}
        add = (bus.from_dm_serial.return_value.add_damiao_motor if config.arm == "dm"
               else bus.return_value.add_robstride_motor)
        add.side_effect = lambda i, host, model: handles[i]
        try:
            arm.start()
            goal = np.asarray(arm.get_position()) + [0, 0, .005]
            with arm._changed:
                plant.origin = plant.data.site("tcp").xpos.copy()
            if not arm.move_to_ik(*goal, timeout=4.):
                raise RuntimeError("Hybrid SDK timed out on the 5 mm lift")
            deadline = monotonic() + 6.
            while len(plant.trace) < round(4 * rate):
                arm.get_position()
                if monotonic() >= deadline:
                    raise RuntimeError("Incomplete post-arrival hold")
                sleep(.01)
        except (RuntimeError, ValueError) as exc:
            fault = str(exc)
        finally:
            try:
                arm.end(home=False)
            except RuntimeError as exc:
                fault = str(exc)
    return setup, plant.trace[:round(4*rate)], fault


def main():
    quiet_planner()
    source, actor, output, config_path = map(Path, sys.argv[1:])
    capture = json.loads(source.read_text())
    result = replay(capture["live_shadow"], actor, config_path=config_path,
                    j2_zero_tolerance_deg=capture.get("j2_zero_tolerance_deg", DEFAULT_J2_ZERO_DEG),
                    j3_zero_tolerance_deg=capture.get("j3_zero_tolerance_deg", DEFAULT_J3_ZERO_DEG))
    output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    raise SystemExit(run_cli(main))
