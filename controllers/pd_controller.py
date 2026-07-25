"""Joint-space proportional-derivative controller.

The policy outputs desired joint positions; this controller converts a target
into a torque command using ``tau = kp * (q_des - q) - kd * qd``. It is
evaluated at the *physics* rate (inside the control decimation loop), so the
same target is tracked over several MuJoCo steps, which is both realistic and
numerically stable.
"""
from __future__ import annotations

import numpy as np


class PDController:
    """Vectorized PD controller over a fixed set of joints.

    Args:
        kp: Scalar or per-joint proportional gain(s) [Nm/rad].
        kd: Scalar or per-joint derivative gain(s) [Nm*s/rad].
        num_joints: Number of controlled joints.
    """

    def __init__(self, kp: float | np.ndarray, kd: float | np.ndarray, num_joints: int) -> None:
        self.num_joints = num_joints
        self._kp = np.broadcast_to(np.asarray(kp, dtype=np.float64), (num_joints,)).copy()
        self._kd = np.broadcast_to(np.asarray(kd, dtype=np.float64), (num_joints,)).copy()

    @property
    def kp(self) -> np.ndarray:
        return self._kp

    @property
    def kd(self) -> np.ndarray:
        return self._kd

    def set_gains(self, kp: np.ndarray | None = None, kd: np.ndarray | None = None) -> None:
        """Overwrite the gains (used by domain randomization at reset)."""
        if kp is not None:
            self._kp = np.broadcast_to(np.asarray(kp, dtype=np.float64), (self.num_joints,)).copy()
        if kd is not None:
            self._kd = np.broadcast_to(np.asarray(kd, dtype=np.float64), (self.num_joints,)).copy()

    def compute(self, target_pos: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        """Return the PD torque for the given target and measured state.

        Args:
            target_pos: Desired joint positions, shape ``(num_joints,)``.
            joint_pos: Measured joint positions, shape ``(num_joints,)``.
            joint_vel: Measured joint velocities, shape ``(num_joints,)``.

        Returns:
            Torque command, shape ``(num_joints,)``.
        """
        return self._kp * (target_pos - joint_pos) - self._kd * joint_vel
