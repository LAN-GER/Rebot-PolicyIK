"""Position-only PolicyIK callback for the owner's Seeed B601-RS MIT loop."""

from time import monotonic

import numpy as np

from rebot_policyik_sdk.hardware_config import JOINTS, RS_CONFIG
from rebot_policyik_sdk.policy import JointPolicy, six
from .servo_io import CONTROL_DT, FIRST_TRIAL_SPEED


class SeeedPolicyIK(JointPolicy):
    """One base +Z 5 mm trial, for an already holding arm with a single control owner.

    latest() supplies (monotonic measurement time, q_rad, dq_rad_s) from the owner.
    holding_reference is the owner's last six MIT position targets. hold(arm, dt, reason)
    replaces this callback's output on every tick after completion or fault. The owner
    remains responsible for drive status, verified gravity hold and its transport watchdog.
    """

    def __init__(self, actor_path, latest, holding_reference, hold, *, clock=monotonic, config=None):
        super().__init__(actor_path, config=config)
        self.latest, self.hold, self.clock = latest, hold, clock
        self.reference = six(holding_reference)
        self.start_xyz = None
        self.next_update = 0.
        self.last_sample = self.used_sample = -np.inf
        self.updates = 0
        self.finished = False
        self.fault = None

    def __call__(self, arm, dt):
        if self.fault is None and not self.finished:
            try:
                self._tick(arm)
            except Exception as exc:
                self.fault = f"{type(exc).__name__}: {exc}"
        if self.fault is not None or self.finished:
            self.hold(arm, dt, self.fault or "trial complete")

    def _tick(self, arm):
        group = arm.arm
        if (arm.hardware_yaml != RS_CONFIG or arm.arm_control_mode != "mit"
                or group.joint_names != JOINTS or group.mode != "mit"):
            raise ValueError("Expected the configured six-axis RS MIT group")
        stamp, q, velocity = self.latest()
        q, velocity = six(q), six(velocity)
        now = self.clock()
        if (not np.isfinite(stamp) or not 0 <= now - stamp <= 2 * CONTROL_DT
                or stamp < self.last_sample):
            raise ValueError("Missing, stale or out-of-order RS feedback")
        self.last_sample = stamp
        self.check_feedback_limits(q)
        if np.max(np.abs(self.reference - q)) > 0.04:
            raise ValueError("Measured joint differs from holding reference by over 0.04 rad")
        if self.start_xyz is None:
            self.reset(self.reference)
            self.start_xyz = self.fk(q)[0]
            self.goal = self.start_xyz + [0., 0., 0.005]
            self.next_update = now
            self.end_time = now + 4.
        if now >= self.end_time:
            self.finished = True
            return
        if now + 1e-9 >= self.next_update and stamp > self.used_sample:
            position, rotation, _ = self.fk(q)
            travel = position - self.start_xyz
            if not -0.001 <= travel[2] <= 0.006 or np.linalg.norm(travel[:2]) > 0.002:
                raise ValueError("Measured TCP left the first-trial travel envelope")
            interval = now - self.last_update if self.updates else CONTROL_DT
            self.advance(self.goal, q, velocity, position, rotation, interval, FIRST_TRIAL_SPEED)
            self.used_sample, self.last_update = stamp, now
            self.updates += 1
            self.next_update += CONTROL_DT
            if self.next_update <= now:
                self.next_update = now + CONTROL_DT
        gravity = self.gravity(q)
        if self.clock() - stamp > 2 * CONTROL_DT:
            raise ValueError("RS feedback expired during computation")
        # JointGroup supplies the MIT gains from the RS configuration.
        group.send_mit(self.reference, vel=np.zeros(6), tau=gravity)
