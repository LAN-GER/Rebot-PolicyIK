"""Run the installed hardware SDK against an in-memory MIT plant. No CAN transport."""

import json
from importlib.metadata import version
from pathlib import Path
import sys
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from rebot_policyik_sdk import PolicyIK
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.policy import JOINTS
from rebot_policyik_sdk.servo_io import ZERO_FEEDBACK_TOLERANCE_DEG
import mujoco
import numpy as np


class Plant:
    def __init__(self, start, offset, rate):
        xml = Path(__file__).resolve().parents[1] / "models/reach.xml"
        self.model = m = mujoco.MjModel.from_xml_path(str(xml))
        self.data = d = mujoco.MjData(m)
        self.ids = [m.actuator(name + "_servo").id for name in JOINTS]
        self.idx = [m.joint(name).qposadr[0] for name in JOINTS]
        m.opt.timestep = 1 / rate
        m.actuator_ctrllimited[self.ids] = False
        d.qpos[self.idx] = start
        for name in ("joint7", "joint_left", "joint_right"):
            d.joint(name).qpos[0] = .02
        d.actuator("joint7_servo").ctrl[0] = .02
        mujoco.mj_forward(m, d)
        self.offset = offset
        self.references = np.asarray(start).copy()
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
        if i == 5:
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if self.origin is not None:
                delta = (d.site("tcp").xpos - self.origin) * 1000
                self.trace.append(dict(t=(len(self.trace) + 1) * m.opt.timestep,
                                       xyz_displacement_mm=delta.tolist(),
                                       error_mm=float(np.linalg.norm(delta - [0, 0, 5])),
                                       collision=bool(d.ncon), reference_rad=self.references.tolist()))
            if d.ncon:
                raise RuntimeError("Contact in MuJoCo MIT plant")


class MemoryMotor:
    def __init__(self, plant, index):
        self.plant, self.i = plant, index
        self.sequence = 0

    def robstride_get_param_f32(self, register, timeout):
        return self.plant.data.qpos[self.plant.idx[self.i]] + self.plant.offset[self.i]

    def get_state(self):
        return SimpleNamespace(pos=self.robstride_get_param_f32(0x7019, 100), fault_code=0)

    def get_state_snapshot(self):
        return SimpleNamespace(state=self.get_state(), feedback_age_s=0., feedback_sequence=self.sequence)

    def robstride_get_fault_report(self):
        return 0, 0

    def ensure_mode(self, mode, timeout):
        pass

    def enable(self):
        pass

    def send_mit(self, pos, vel, kp, kd, tau):
        self.sequence += 1
        self.plant.send(self.i, pos, vel, kp, kd, tau)

    def disable(self):
        pass

    def close(self):
        pass


def replay(samples, actor, *, config_path=DEFAULT_CONFIG, j2_zero_tolerance_deg=ZERO_FEEDBACK_TOLERANCE_DEG,
           j3_zero_tolerance_deg=ZERO_FEEDBACK_TOLERANCE_DEG):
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
                                allowed_deg=np.rad2deg([policy.feedback_low[i], policy.high[i]]).tolist()))
        small = (readings[:, i] < policy.low[i]) & ~invalid[:, i]
        if small.any():
            tolerated.append(dict(joint=i+1, frames=int(small.sum()),
                                  min_reading_deg=float(np.rad2deg(readings[small, i].min())),
                                  feedback_min_deg=float(np.rad2deg(policy.feedback_low[i])),
                                  reference_min_deg=float(np.rad2deg(policy.low[i]))))
    rate = arm._bus.rate
    setup = dict(controller=arm.controller_name, sdk_version=version("rebot-policyik-sdk"), rate=rate,
                 j2_zero_tolerance_deg=float(np.rad2deg(policy.low[1] - policy.feedback_low[1])),
                 j3_zero_tolerance_deg=float(np.rad2deg(policy.low[2] - policy.feedback_low[2])),
                 outside_joint_details=details, tolerated_zero_readings=tolerated)
    if details:
        return setup, [], "measured_joints_outside_limits"
    start = np.clip(readings[-1], policy.low, policy.high)
    plant = Plant(start, readings[-1] - start, rate)
    fault = None
    arm._bus.channel = "shadow-" + uuid4().hex
    with patch("rebot_policyik_sdk.rs_bus.Controller") as bus:
        handles = {j.motor_id: motor for j, motor in zip(arm._bus.joints, plant.handles)}
        bus.return_value.add_robstride_motor.side_effect = lambda i, host, model: handles[i]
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


if __name__ == "__main__":
    source, actor, output, config_path = map(Path, sys.argv[1:])
    capture = json.loads(source.read_text())
    result = replay(capture["live_shadow"], actor, config_path=config_path,
                    j2_zero_tolerance_deg=capture.get("j2_zero_tolerance_deg", ZERO_FEEDBACK_TOLERANCE_DEG),
                    j3_zero_tolerance_deg=capture.get("j3_zero_tolerance_deg", ZERO_FEEDBACK_TOLERANCE_DEG))
    output.write_text(json.dumps(result, allow_nan=False))
