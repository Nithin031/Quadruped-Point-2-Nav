"""Actuator model turning position targets into clamped joint torques.

This wraps :class:`~controllers.pd_controller.PDController` with two effects
present on real hardware and modelled in the reference Isaac Lab task:

* **Motor strength** – a per-joint multiplicative gain on the output torque,
  randomized per episode to emulate manufacturing spread and wear.
* **Effort limits** – the final torque is clipped to each joint's rated
  maximum (23.7 Nm for hip/thigh, 35.55 Nm for the knee on the Go1).
"""
from __future__ import annotations

import numpy as np

from .pd_controller import PDController


class ActuatorModel:
    """PD-driven torque source with strength scaling and saturation.

    Args:
        pd: The underlying :class:`PDController`.
        torque_limits: Per-joint torque limits [Nm], shape ``(num_joints,)``.
    """

    def __init__(self, pd: PDController, torque_limits: np.ndarray) -> None:
        self.pd = pd
        self.torque_limits = np.asarray(torque_limits, dtype=np.float64).copy()
        self.num_joints = pd.num_joints
        self._motor_strength = np.ones(self.num_joints)

    @property
    def motor_strength(self) -> np.ndarray:
        return self._motor_strength

    def set_motor_strength(self, strength: np.ndarray) -> None:
        """Set the per-joint torque multiplier (used by domain randomization)."""
        self._motor_strength = np.broadcast_to(
            np.asarray(strength, dtype=np.float64), (self.num_joints,)
        ).copy()

    def reset(self) -> None:
        """Reset the strength multiplier to unity."""
        self._motor_strength = np.ones(self.num_joints)

    def compute_torque(
        self, target_pos: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray
    ) -> np.ndarray:
        """Return the saturated torque command for the given target and state.

        Args:
            target_pos: Desired joint positions, shape ``(num_joints,)``.
            joint_pos: Measured joint positions, shape ``(num_joints,)``.
            joint_vel: Measured joint velocities, shape ``(num_joints,)``.

        Returns:
            Clipped torque command, shape ``(num_joints,)``.
        """
        torque = self.pd.compute(target_pos, joint_pos, joint_vel)
        torque = torque * self._motor_strength
        return np.clip(torque, -self.torque_limits, self.torque_limits)
