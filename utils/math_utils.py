"""Small, dependency-light math helpers for rigid-body state.

All quaternions are in MuJoCo convention: ``(w, x, y, z)`` with the scalar
part first. Vectors are plain ``numpy`` arrays of shape ``(3,)`` unless noted.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "quat_rotate_inverse",
    "quat_rotate",
    "projected_gravity",
    "quat_to_euler_xyz",
    "yaw_from_quat",
    "wrap_to_pi",
]


def quat_rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate ``vec`` from the body frame into the world frame by ``quat``.

    Args:
        quat: Unit quaternion ``(w, x, y, z)``.
        vec: 3-vector expressed in the body frame.

    Returns:
        The 3-vector expressed in the world frame.
    """
    w, x, y, z = quat
    q_vec = np.array([x, y, z])
    a = vec * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, vec) * (2.0 * w)
    c = q_vec * (2.0 * np.dot(q_vec, vec))
    return a + b + c


def quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate ``vec`` from the world frame into the body frame by ``quat``.

    This is the inverse rotation of :func:`quat_rotate` and is used to express
    world-frame quantities (e.g. base velocity, gravity) in the robot's body
    frame, which is what the policy observes.

    Args:
        quat: Unit quaternion ``(w, x, y, z)``.
        vec: 3-vector expressed in the world frame.

    Returns:
        The 3-vector expressed in the body frame.
    """
    w, x, y, z = quat
    q_vec = np.array([x, y, z])
    a = vec * (2.0 * w * w - 1.0)
    b = np.cross(q_vec, vec) * (2.0 * w)
    c = q_vec * (2.0 * np.dot(q_vec, vec))
    return a - b + c


def projected_gravity(quat: np.ndarray, gravity_vec: np.ndarray | None = None) -> np.ndarray:
    """Return the gravity direction expressed in the base frame.

    For an upright robot this is approximately ``(0, 0, -1)``; as the base
    tilts, the horizontal components grow, which makes this a compact and
    heading-invariant encoding of orientation.

    Args:
        quat: Base orientation quaternion ``(w, x, y, z)``.
        gravity_vec: World-frame unit gravity, defaults to ``(0, 0, -1)``.

    Returns:
        Gravity unit vector in the base frame, shape ``(3,)``.
    """
    if gravity_vec is None:
        gravity_vec = np.array([0.0, 0.0, -1.0])
    return quat_rotate_inverse(quat, gravity_vec)


def quat_to_euler_xyz(quat: np.ndarray) -> np.ndarray:
    """Convert a quaternion to intrinsic XYZ Euler angles ``(roll, pitch, yaw)``.

    Args:
        quat: Unit quaternion ``(w, x, y, z)``.

    Returns:
        Array ``(roll, pitch, yaw)`` in radians.
    """
    w, x, y, z = quat
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    # pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1.0, 1.0))
    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.array([roll, pitch, yaw])


def yaw_from_quat(quat: np.ndarray) -> float:
    """Return only the yaw angle (rotation about world z) from ``quat``."""
    return float(quat_to_euler_xyz(quat)[2])


def wrap_to_pi(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap ``angle`` (radians) into the interval ``[-pi, pi]``."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi
