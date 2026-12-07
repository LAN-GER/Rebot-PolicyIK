"""Six-axis SocketCAN transport using Seeed's RS configuration and MotorBridge."""

import socket
from time import monotonic

import numpy as np
from motorbridge import Controller, Mode
from reBotArm_control_py.actuator.rebotarm import load_cfg

from .policy import JOINTS, RS_CONFIG, six
from .servo_io import CONTROL_DT


class RSBus:
    def __init__(self):
        cfg = load_cfg(RS_CONFIG)
        by_name = {j.name: j for j in cfg["joints"]}
        self.joints = [by_name[n] for n in JOINTS]
        if (cfg["groups"]["arm"]["joints"] != JOINTS or cfg["arm_control_mode"] != "mit"
                or len({j.motor_id for j in self.joints}) != 6
                or any(j.vendor != "robstride" for j in self.joints)):
            raise ValueError("Expected Seeed's six-joint B601-RS MIT configuration")
        self.channel, self.rate = cfg["channel"], float(cfg["rate"])
        self.bus = self.claim = None
        self.motors, self.enabled = [], []
        self.sequences = None

    def connect(self):
        # Competing instances of this SDK cannot claim the same SocketCAN channel.
        self.claim = socket.socket(socket.AF_UNIX)
        self.claim.bind("\0rebot-policyik:" + self.channel)
        self.bus = Controller(self.channel)
        for j in self.joints:
            self.motors.append(self.bus.add_robstride_motor(j.motor_id, j.feedback_id, j.model))

    @staticmethod
    def require_fresh(stamp, stage):
        age = monotonic() - stamp
        if not 0 <= age <= 2 * CONTROL_DT:
            raise RuntimeError(f"{stage}: pose age {age*1000:.1f} ms exceeds {2*CONTROL_DT*1000:.1f} ms")

    def measured_start(self, readers, stage):
        def read_position(m, j):
            stamp = monotonic()
            try:
                angle = m.robstride_get_param_f32(0x7019, 100)
            except Exception as exc:
                raise RuntimeError(f"{stage}: {j.name} position register read failed") from exc
            self.require_fresh(stamp, f"{stage}: {j.name} register")
            return stamp, angle

        def sweep():
            samples = list(readers.map(read_position, self.motors, self.joints))
            self.bus.poll_feedback_once()
            for m, j in zip(self.motors, self.joints):
                state = m.get_state()
                fault, _ = m.robstride_get_fault_report()
                if fault or (state is not None and state.fault_code):
                    raise RuntimeError(f"{stage}: {j.name} reports a drive fault")
            return min(t for t, _ in samples), six([angle for _, angle in samples])

        # Discard and replace an incoherent batch of individually prompt replies.
        # A slow native read or a drive fault aborts before this scheduling retry.
        stamp, q = sweep()
        if monotonic() - stamp > 2 * CONTROL_DT:
            stamp, q = sweep()
        self.require_fresh(stamp, stage)
        return stamp, q

    def mode_mit(self):
        for m in self.motors:
            m.ensure_mode(Mode.MIT, 1000)

    def enable_joint(self, index, stamp):
        m, j = self.motors[index], self.joints[index]
        self.require_fresh(stamp, f"Before enabling {j.name}")
        self.enabled.append(m)  # The request might reach the drive before its ACK fails.
        try:
            m.enable()
        except Exception as exc:
            raise RuntimeError(f"{j.name} enable acknowledgement failed") from exc

    def feedback(self, *, after=None):
        self.bus.poll_feedback_once()
        stamp = monotonic()
        positions, velocities, sequences = [], [], []
        for m, j in zip(self.motors, self.joints):
            sampled_at = monotonic()
            snap = m.get_state_snapshot()
            state = m.get_state()  # motorbridge 0.6 snapshots omit the decoded fault bits.
            if state is not None and state.fault_code:
                raise RuntimeError(f"{j.name} fault {state.fault_code}")
            if snap is None or state is None or not 0 <= snap.feedback_age_s <= 2 * CONTROL_DT:
                if after is not None:
                    continue  # During the handoff the first streamed frame can still be in flight.
                raise RuntimeError(f"Missing or stale feedback from {j.name}")
            stamp = min(stamp, sampled_at - snap.feedback_age_s)
            positions.append(snap.state.pos)
            velocities.append(getattr(snap.state, "vel", None))
            sequences.append(snap.feedback_sequence)
        if after is not None and (len(positions) != len(self.joints) or stamp <= after):
            return None
        if self.sequences is not None and any(a <= b for a, b in zip(sequences, self.sequences)):
            raise RuntimeError("Not all six RS feedback sequences advanced")
        self.sequences = sequences
        motor_velocity = np.asarray(velocities, dtype=float)
        return stamp, six(positions), motor_velocity if np.isfinite(motor_velocity).all() else None

    def send(self, reference, gravity, stamp):
        # Same per-axis MIT packet as Seeed JointGroup; propagate individual send errors.
        for m, j, p, tau in zip(self.enabled, self.joints, reference, gravity):
            self.require_fresh(stamp, f"Before MIT output to {j.name}")
            m.send_mit(float(p), 0., j.kp, j.kd, float(tau))

    def close(self):
        errors = []
        for j, m in zip(self.joints, self.enabled):
            try:
                m.disable()
            except Exception as exc:
                errors.append(f"disable {j.name}: {exc}")
        for handle in [*self.motors, self.bus, self.claim]:
            if handle is not None:
                try:
                    handle.close()
                except Exception as exc:
                    errors.append(str(exc))
        self.enabled.clear()
        self.motors.clear()
        self.bus = self.claim = self.sequences = None
        if errors:
            raise RuntimeError("RS shutdown failed: " + ", ".join(errors))
