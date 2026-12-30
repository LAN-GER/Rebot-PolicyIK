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
from rebot_policyik_sdk.dynamics import CalibratedDynamics
from rebot_policyik_sdk.kinematics import arm_model, legacy_dm_reference, legacy_rs_reference
from rebot_policyik_sdk.hardware_config import DEFAULT_CONFIG
from rebot_policyik_sdk.policy import JOINTS
from rebot_policyik_sdk.servo_io import DEFAULT_J2_ZERO_DEG, DEFAULT_J3_ZERO_DEG
import mujoco
import numpy as np
import pinocchio as pin
from motorbridge import Mode


def _calibrated_model(xml, config, payload_kg):
    """Use MJCF contact geometry and the six rigid-body inertias of the identified URDF."""
    rs = config.arm == "rs"
    dynamics = CalibratedDynamics(config.gravity_urdf)
    rigid = dynamics.model
    spec = mujoco.MjSpec.from_file(str(xml))
    if rs:
        # The identified end link already includes the gripper. Weld the
        # collision shapes at the shadow plant's usual 20 mm opening.
        ratio = spec.equality("rack_pinion").data[1]
        for equality in list(spec.equalities):
            if equality.name1 in ("joint7", "pinion_joint"):
                spec.delete(equality)
        spec.delete(spec.actuator("joint7_servo"))
        gear = spec.joint("pinion_joint")
        mujoco.mju_axisAngle2Quat(gear.parent.quat, gear.axis, .02 * ratio)
        spec.delete(gear)
        for name in ("joint7", "joint_left", "joint_right"):
            joint = spec.joint(name)
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, joint.parent.quat)
            joint.parent.pos += .02 * (rotation.reshape(3, 3) @ joint.axis)
            spec.delete(joint)
    model = spec.compile()
    if list(rigid.names)[1:] != JOINTS or [model.joint(i).name for i in range(model.njnt)] != JOINTS:
        raise ValueError("Expected six calibrated joints in J1–J6 order")
    # Match the private plant to the coordinate system of the actual fit.
    # Retain the strict frame and axis checks for both model generations.
    current = arm_model(config.urdf)
    legacy = (legacy_rs_reference if rs else legacy_dm_reference)(current)
    if legacy is not None and all(legacy.jointPlacements[i].isApprox(
            rigid.jointPlacements[i], 1e-9) for i in range(1, 7)):
        for i, name in enumerate(JOINTS, 1):
            body = model.body(model.joint(name).bodyid[0])
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, body.quat)
            original = current.jointPlacements[i]
            if (not np.allclose(body.pos, original.translation, atol=1e-9, rtol=0)
                    or not np.allclose(rotation.reshape(3, 3), original.rotation, atol=1e-9, rtol=0)):
                raise ValueError(f"Unexpected scene frame at {name}")
            place = legacy.jointPlacements[i]
            body.pos[:] = place.translation
            mujoco.mju_mat2Quat(body.quat, np.ascontiguousarray(place.rotation).ravel())
    for i, name in enumerate(JOINTS):
        joint = model.joint(name)
        body = model.body(joint.bodyid[0])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, body.quat)
        place = rigid.jointPlacements[i + 1]
        if (not np.allclose(place.translation, body.pos, atol=1e-6)
                or not np.allclose(place.rotation, rotation.reshape(3, 3), atol=1e-6)
                or not np.allclose(joint.pos, 0.)
                or not np.allclose(rigid.joints[i + 1].createData().S[3:], joint.axis)):
            raise ValueError(f"Calibration frame mismatch at {name}")
        inertia = rigid.inertias[i + 1]
        values, axes = np.linalg.eigh(inertia.inertia)
        if inertia.mass <= 0 or values.min() <= 0 or values[2] > values[:2].sum() + 1e-10:
            raise ValueError(f"Invalid calibrated inertia at {name}")
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        # MJCF may have cached an aligned inertia frame (notably DM J6).
        model.body_sameframe[body.id] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        body.mass[0] = inertia.mass
        body.ipos[:] = inertia.lever
        body.inertia[:] = values
        mujoco.mju_mat2Quat(body.iquat, np.ascontiguousarray(axes).ravel())
    # Pinocchio folds fixed descendants into their parent joint.
    tool = model.body("link6").id
    welded = (model.body_weldid == tool) & (np.arange(model.nbody) != tool)
    model.body_mass[welded] = 0.
    model.body_inertia[welded] = 0.
    if payload_kg:
        # Optional unmodelled load, approximated as a 20 mm radius sphere at the TCP.
        tcp = model.site("tcp")
        payload = model.body(tcp.bodyid[0])
        if not welded[payload.id]:
            raise ValueError("Expected the TCP on the fixed tool")
        payload.mass[0] = payload_kg
        payload.ipos[:] = tcp.pos
        payload.inertia[:] = .4 * payload_kg * .02**2
    model.dof_armature[:] = rigid.armature
    model.dof_damping[:] = rigid.damping
    model.dof_frictionloss[:] = rigid.friction
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return model, dynamics


class Plant:
    def __init__(self, start, offset, rate, config=None, *, payload_kg=0.):
        if not np.isfinite(payload_kg) or payload_kg < 0. or (payload_kg and config is None):
            raise ValueError("A payload needs an arm profile and a finite nonnegative mass")
        xml = Path(__file__).resolve().parents[1] / "models/rs/reach.xml"
        if config is not None and config.arm == "dm":
            xml = config.collision_model
        self.dm = config is not None and config.arm == "dm"
        self.dynamics = self.ripple = None
        if config is None:
            m = mujoco.MjModel.from_xml_path(str(xml))
        else:
            from rebot_policyik_sdk.rs_tracking import load_urdf_ripple
            m, self.dynamics = _calibrated_model(xml, config, payload_kg)
            ripple = load_urdf_ripple(config.gravity_urdf)
            if ripple is not None:
                self.ripple = ripple.torque
        self.model = m
        self.data = d = mujoco.MjData(m)
        self.ids = [m.actuator(name + "_servo").id for name in JOINTS]
        self.idx = [m.joint(name).qposadr[0] for name in JOINTS]
        self.substeps = 1 if config is None else max(1, int(np.ceil(1000 / rate)))
        self.period = 1 / rate
        m.opt.timestep = self.period / self.substeps
        m.actuator_ctrllimited[self.ids] = False
        d.qpos[self.idx] = start
        if config is None:
            for name in ("joint7", "joint_left", "joint_right"):
                d.joint(name).qpos[0] = .02
            d.actuator("joint7_servo").ctrl[0] = .02
            d.joint("pinion_joint").qpos[0] = .02 * m.equality("rack_pinion").data[1]
        mujoco.mj_forward(m, d)
        self.offset = offset
        self.references = np.asarray(start).copy()
        self.velocities = np.zeros(6)
        self.feedforward = np.zeros(6)
        self.origin = None
        self.trace = []
        self.handles = [MemoryMotor(self, i) for i in range(6)]

    def send(self, i, pos, vel, kp, kd, tau):
        m, d = self.model, self.data
        aid = self.ids[i]
        self.references[i] = pos
        self.velocities[i] = vel
        self.feedforward[i] = tau
        if self.dm:
            kd = min(kd, 5.)
        m.actuator_gainprm[aid, 0] = 1.
        m.actuator_biasprm[aid, 1:3] = [-kp, -kd]
        d.ctrl[aid] = kp * (pos - self.offset[i]) + tau + kd * vel
        self._step_after_send(i)

    def _motor_load(self):
        dyn = self.dynamics
        fused = dyn is not None and dyn.static_fit is not None
        if self.ripple is None and not fused:
            return
        q = self.data.qpos
        load = self.data.qfrc_applied
        load[:] = -self.ripple(q) if self.ripple is not None else 0.
        if fused:
            # MuJoCo already subtracts the gravity of the dynamic inertias.
            # Replace only the bare arm's gravity with the independent static
            # fit (including offsets), leaving velocity terms and payload intact.
            load += pin.computeGeneralizedGravity(dyn.model, dyn.data, q)
            load -= dyn.gravity(q)

    def _step_after_send(self, i):
        if i == 5:
            m, d = self.model, self.data
            for _ in range(self.substeps):
                if self.dynamics is not None:
                    self._motor_load()
                mujoco.mj_step(m, d)
                if d.ncon:
                    raise RuntimeError("Contact in MuJoCo control plant")
            mujoco.mj_forward(m, d)
            if self.origin is not None:
                delta = (d.site("tcp").xpos - self.origin) * 1000
                self.trace.append(dict(t=(len(self.trace) + 1) * self.period,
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
        return SimpleNamespace(pos=self.robstride_get_param_f32(0x7019, 100),
                               vel=float(self.plant.data.qvel[self.i]),
                               torq=float(self.plant.data.actuator_force[self.plant.ids[self.i]]),
                               status_code=int(self.enabled), fault_code=0)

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
    setup = dict(calibrated_urdf=str(arm.hardware_config.gravity_urdf),
                 dynamics_yaml=str(arm.hardware_config.dynamics_yaml) if arm.hardware_config.dynamics_yaml else None,
                 controller=arm.controller_name, sdk_version=__version__, rate=rate,
                 j2_zero_tolerance_deg=float(np.rad2deg((policy.low[1] - policy.feedback_low[1])
                                                       + (policy.feedback_high[1] - policy.high[1]))),
                 j3_zero_tolerance_deg=float(np.rad2deg((policy.low[2] - policy.feedback_low[2])
                                                       + (policy.feedback_high[2] - policy.high[2]))),
                 outside_joint_details=details, tolerated_zero_readings=tolerated)
    if details:
        return setup, [], "measured_joints_outside_limits"
    start = np.clip(readings[-1], policy.low, policy.high)
    config = arm.hardware_config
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
