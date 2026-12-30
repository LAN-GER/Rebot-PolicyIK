"""Encoder angles to base-frame position and roll, pitch, yaw."""

from functools import lru_cache

import numpy as np
import pinocchio as pin

from .hardware_config import DEFAULT_CONFIG, load_config
from .servo_io import six


def arm_model(urdf):
    model = pin.buildModelFromUrdf(str(urdf))
    if model.existJointName("pinion_joint"):
        gear = model.getJointId("pinion_joint")
        if model.inertias[gear].mass != 0:
            raise ValueError("Expected a massless display pinion")
        model = pin.buildReducedModel(model, [gear], pin.neutral(model))
    return model


def legacy_rs_reference(model):
    """Reconstruct the old RS frames only for checking pre-STEP calibrations/actors.

    Never substitute this model for the live SDK kinematics. Match the complete
    set of revised placements before applying the inverse revision on a copy.
    Unchanged joints and axes remain subject to the normal FK/axis checks.
    """
    half_pi = np.pi / 2
    revisions = {
        "joint1": ((0, 0, .075), (0, 0, 0), (-.00034283, -.00098683, .075), (0, 0, 0)),
        "joint2": ((.02, .02625, .07), (-half_pi, 0, 0), (.020343, .027237, .07), (-1.5708, 0, 0)),
        "joint4": ((.228, -.0727461339178548, .0045), (0, 0, 0), (.228, -.072746, .0045), (0, 0, 0)),
        "joint5": ((.087, -.048, -.03075), (-half_pi, 0, 0), (.087, -.048, -.03075), (-1.5708, 0, 0)),
        "joint6": ((.0365, 0, .048), (0, half_pi, 0), (.0365, 0, .048), (0, 1.5708, 0)),
        "gripper_end": ((0, 0, .16621), (np.pi, -half_pi, 0), (0, 0, .16621), (3.1416, -1.5708, 0)),
    }
    return _legacy_reference(model, "gripper_end", revisions)


def legacy_dm_reference(model):
    """Recognize only the rounded B601-DM frames used to fit the bundled weights."""
    half_pi = np.pi / 2
    revisions = {
        "joint2": ((.020084, .031625, .05555), (-half_pi, 0, 0), (-1.5708, 0, 0)),
        "joint5": ((.078308, -.0375, -.03), (-half_pi, 0, 0), (-1.5708, 0, 0)),
        "joint6": ((.028008, 0, .04), (0, half_pi, 0), (0, 1.5708, 0)),
        "end_link": ((0, 0, .15539), (0, -half_pi, np.pi), (0, -1.5708, 3.1415)),
    }
    return _legacy_reference(model, "end_link", {
        name: (xyz, rpy, xyz, old_rpy) for name, (xyz, rpy, old_rpy) in revisions.items()
    })


def _legacy_reference(model, frame, revisions):
    if not model.existFrame(frame):
        return None
    legacy = model.copy()
    for name, (xyz, rpy, old_xyz, old_rpy) in revisions.items():
        if name == frame:
            placement = legacy.frames[legacy.getFrameId(name)].placement
        else:
            if not legacy.existJointName(name):
                return None
            placement = legacy.jointPlacements[legacy.getJointId(name)]
        if not (np.allclose(placement.translation, xyz, atol=1e-12, rtol=0) and
                np.allclose(placement.rotation, pin.rpy.rpyToMatrix(*rpy), atol=1e-12, rtol=0)):
            return None
        placement.translation = np.array(old_xyz, dtype=float)
        placement.rotation = pin.rpy.rpyToMatrix(*old_rpy)
    return legacy


def matches_training_fk(model, frame, checks):
    data = model.createData()
    q = pin.neutral(model)
    for pose in checks:
        q[:6] = six(pose["q"])
        pin.framesForwardKinematics(model, data, q)
        tcp = data.oMf[model.getFrameId(frame)]
        if not (np.allclose(tcp.translation, pose["xyz"], atol=1e-5, rtol=0) and
                np.allclose(tcp.rotation, pose["rotation"], atol=1e-5, rtol=0)):
            return False
    return True


@lru_cache(maxsize=2)
def _model(config_path):
    config = load_config(config_path)
    return arm_model(config.urdf), config.frame


def joint_to_pose(q, frame_name=None, *, config_path=DEFAULT_CONFIG):
    model, default_frame = _model(config_path)
    q = np.asarray(q, dtype=float)
    if q.ndim != 1 or not 6 <= q.size <= model.nq or not np.isfinite(q).all():
        raise ValueError("Expected six arm angles, optionally followed by passive gripper joints")
    name = default_frame if frame_name is None else frame_name
    if not model.existFrame(name):
        raise ValueError(f"Unknown arm frame: {name}")
    padded = np.zeros(model.nq)
    padded[:q.size] = q
    data = model.createData()
    pin.framesForwardKinematics(model, data, padded)
    pose = data.oMf[model.getFrameId(name)]
    return pose.translation.copy(), pin.rpy.matrixToRpy(pose.rotation)
