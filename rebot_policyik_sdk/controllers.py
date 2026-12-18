"""Seeed example 7's pose interface backed by RRT-Connect and PolicyIK."""

from .motion import MotionRejected


class RebotArmEndPose:
    def __init__(self, rebotarm, *, arm_control_mode=None, use_gravity_ff=True, timeout=60.):
        mode = rebotarm.arm_control_mode
        if arm_control_mode is not None and arm_control_mode != mode:
            raise ValueError(f"The selected PolicyIK profile uses {mode}")
        if mode == "mit" and not use_gravity_ff:
            raise ValueError("The PolicyIK MIT controller requires gravity feedforward")
        self.rebotarm = rebotarm
        self.timeout = timeout
        self.last_error = None
        self._started = False

    def start(self):
        self.rebotarm.policy.start()
        self._started = True

    def end(self):
        if self._started:
            self.rebotarm.policy.end()
            self._started = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._started:
            self.rebotarm.policy.__exit__(exc_type, exc, tb)
            self._started = False

    def move_to_ik(self, x, y, z, roll=0., pitch=0., yaw=0., *, diagnostics=None):
        self.last_error = None
        if not self._started:
            self.last_error = "控制器未启动"
            return False
        try:
            reached = self.rebotarm.policy.move_to_pose(x, y, z, roll, pitch, yaw, timeout=self.timeout,
                                                      diagnostics=diagnostics)
        except MotionRejected as exc:
            self.last_error = str(exc)
            return False
        if not reached:
            self.last_error = "目标超时"
        return reached

    def move_linear_pose(self, x, y, z, roll=None, pitch=None, yaw=None, *,
                         speed=None, refine=True, diagnostics=None):
        self.last_error = None
        if not self._started:
            self.last_error = "控制器未启动"
            return False
        try:
            reached = self.rebotarm.policy.move_linear_pose(
                x, y, z, roll, pitch, yaw, speed=speed, timeout=self.timeout,
                refine=refine, diagnostics=diagnostics)
        except MotionRejected as exc:
            self.last_error = str(exc)
            return False
        if not reached:
            self.last_error = "目标超时"
        return reached

    def set_gripper_target(self, pos):
        raise ValueError("当前 PolicyIK 配置仅控制 J1–J6，未配置夹爪电机")
