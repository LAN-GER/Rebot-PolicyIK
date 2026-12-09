"""Six-axis MotorBridge transport for RobStride SocketCAN and the Damiao serial bridge."""

import socket
from time import monotonic, sleep

import numpy as np
from motorbridge import Controller, Mode
from .hardware_config import load_config

from .policy import six
from .servo_io import CONTROL_DT


class DriveFeedbackFault(RuntimeError):
    """The observed drive state cannot be used for a powered hold."""


class RSBus:
    def __init__(self, config=None):
        config = load_config() if config is None else config
        self.config = config
        self.joints = config.joints
        self.channel, self.rate = config.channel, config.rate
        self.bus = self.claim = None
        self.motors, self.enabled = [], []
        self.sequences = None
        self.repeated_joint = None
        self.sample_times = None

    def connect(self):
        # Competing instances of this SDK cannot claim the same SocketCAN channel.
        self.claim = socket.socket(socket.AF_UNIX)
        self.claim.bind("\0rebot-policyik:" + self.channel)
        self._open_motors()

    def _open_motors(self):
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

    def configure_mode(self):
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
        positions, velocities, torques, sequences, times = [], [], [], [], []
        self.repeated_joint = None
        for i, (m, j) in enumerate(zip(self.motors, self.joints)):
            sampled_at = monotonic()
            snap = m.get_state_snapshot()
            state = m.get_state()  # motorbridge 0.6 snapshots omit the decoded fault bits.
            if state is not None and state.fault_code:
                raise DriveFeedbackFault(f"{j.name} fault {state.fault_code}")
            if snap is None or state is None or not 0 <= snap.feedback_age_s <= 2 * CONTROL_DT:
                if after is not None:
                    continue  # During the handoff the first streamed frame can still be in flight.
                raise RuntimeError(f"Missing or stale feedback from {j.name}")
            sample_time = sampled_at - snap.feedback_age_s
            if after is not None and sample_time <= after:
                continue
            if self.sequences is not None:
                if snap.feedback_sequence < self.sequences[i]:
                    raise DriveFeedbackFault(f"Feedback sequence went backwards on {j.name}")
                if snap.feedback_sequence == self.sequences[i]:
                    self.repeated_joint = j.name
                    sample_time = min(sample_time, self.sample_times[i])
                    if after is not None and sample_time <= after:
                        continue
                    self.require_fresh(sample_time, f"Repeated feedback on {j.name}")
            if self.config.arm == "dm":
                expected_status = int(m in self.enabled)
                if snap.state.status_code != expected_status:
                    raise DriveFeedbackFault(f"{j.name} DM status {snap.state.status_code}, expected {expected_status}")
            times.append(sample_time)
            stamp = min(stamp, sample_time)
            positions.append(snap.state.pos)
            velocities.append(getattr(snap.state, "vel", None))
            torques.append(getattr(snap.state, "torq", np.nan))
            sequences.append(snap.feedback_sequence)
        if after is not None and (len(positions) != len(self.joints) or stamp <= after):
            return None
        self.sample_times = times
        self.torques = np.asarray(torques, dtype=float)
        self.sequences = sequences
        motor_velocity = np.asarray(velocities, dtype=float)
        return stamp, six(positions), motor_velocity if np.isfinite(motor_velocity).all() else None

    def send(self, reference, gravity, stamp, *, guide_blend=0., velocity=None):
        # Same per-axis MIT packet as Seeed JointGroup; propagate individual send errors.
        for i, (m, j, p, tau) in enumerate(zip(self.enabled, self.joints, reference, gravity)):
            self.require_fresh(stamp, f"Before MIT output to {j.name}")
            kp, kd = j.kp, j.kd
            if guide_blend:
                guide = self.config.gravity_compensation
                kp += guide_blend * (guide.kp - kp)
                kd += guide_blend * (guide.kd - kd)
            m.send_mit(float(p), 0. if velocity is None else float(velocity[i]), kp, kd, float(tau))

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
        self.sample_times = self.repeated_joint = None
        if errors:
            raise RuntimeError(f"{self.config.arm.upper()} shutdown failed: " + ", ".join(errors))


class DMBus(RSBus):
    """DM serial bridge. Takeover uses timestamped DM state replies at every stage."""

    def __init__(self, config, *, pos_vel_speed=None):
        super().__init__(config)
        self.pos_vel_speed = pos_vel_speed

    def _open_motors(self):
        self.bus = Controller.from_dm_serial(self.channel, 921600)
        for j in self.joints:
            self.motors.append(self.bus.add_damiao_motor(j.motor_id, j.feedback_id, j.model))

    def configure_mode(self):
        if self.pos_vel_speed is None:
            return super().configure_mode()
        for motor, joint in zip(self.motors, self.joints):
            pv = joint.pos_vel
            try:
                for register, gain in enumerate((pv.vel_kp, pv.vel_ki, pv.pos_kp, pv.pos_ki), 25):
                    motor.write_register_f32(register, gain)
                sleep(.02)  # Allow the drive to process POS_VEL parameters before switching.
                motor.ensure_mode(Mode.POS_VEL, 1000)
            except Exception as exc:
                raise RuntimeError(f"{joint.name}: POS_VEL setup failed: {exc}") from exc

    def send(self, reference, gravity, stamp, *, guide_blend=0., velocity=None):
        if self.pos_vel_speed is None:
            return super().send(reference, gravity, stamp, guide_blend=guide_blend, velocity=velocity)
        for motor, joint, position in zip(self.enabled, self.joints, reference):
            self.require_fresh(stamp, f"Before POS_VEL output to {joint.name}")
            motor.send_pos_vel(float(position), min(joint.pos_vel.vlim, self.pos_vel_speed))

    def measured_start(self, readers, stage):
        requested = monotonic()
        for motor in self.motors:
            motor.request_feedback()
        while monotonic() - requested < 2 * CONTROL_DT:
            sample = self.feedback(after=requested)
            if sample is not None:
                stamp, q, _ = sample
                self.require_fresh(stamp, stage)
                return stamp, q
            sleep(.001)
        raise RuntimeError(f"{stage}: no fresh six-axis DM position feedback")
