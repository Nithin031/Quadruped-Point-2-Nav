"""Utility package: math helpers and the MuJoCo robot-model wrapper."""
from .math_utils import (
    projected_gravity,
    quat_rotate,
    quat_rotate_inverse,
    quat_to_euler_xyz,
    wrap_to_pi,
    yaw_from_quat,
)
from .robot import FOOT_NAMES, JOINT_NAMES, QuadrupedModel

__all__ = [
    "QuadrupedModel",
    "JOINT_NAMES",
    "FOOT_NAMES",
    "quat_rotate",
    "quat_rotate_inverse",
    "projected_gravity",
    "quat_to_euler_xyz",
    "yaw_from_quat",
    "wrap_to_pi",
]
