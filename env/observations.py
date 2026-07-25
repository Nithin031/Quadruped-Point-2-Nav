"""Observation assembly for the locomotion policy.

The single-frame observation concatenates, in order:

    base linear velocity (body frame)      3
    base angular velocity (body frame)     3
    projected gravity (orientation)        3
    heading error encoding                 2
    velocity command                       3
    joint positions minus default          12
    joint velocities                       12
    previous action                        12
    foot contacts (optional)               4

Each physical group is scaled to O(1) and, optionally, corrupted with additive
Gaussian sensor noise. A rolling history of the last ``history_length`` frames
is flattened into the final observation vector so the policy can infer
quantities (like contact state and slip) that a single frame hides.
"""
from __future__ import annotations

import numpy as np

from configs.default_config import ObservationConfig
from utils.state import RobotState


class ObservationBuilder:
    """Builds scaled, noised, history-stacked observations.

    Args:
        cfg: Observation configuration.
        num_joints: Number of actuated joints.
        num_feet: Number of feet (contact flags).
        rng: NumPy random generator for sensor noise.
    """

    def __init__(
        self,
        cfg: ObservationConfig,
        num_joints: int,
        num_feet: int,
        rng: np.random.Generator,
    ) -> None:
        self.cfg = cfg
        self.num_joints = num_joints
        self.num_feet = num_feet
        self.rng = rng

        base = 3 + 3 + 3 + 2 + 3 + num_joints + num_joints + num_joints + 8  # 8 for phase_obs
        if cfg.include_foot_contacts:
            base += num_feet
        self.single_dim = base
        self.total_dim = base * cfg.history_length
        self._history = np.zeros((cfg.history_length, base), dtype=np.float32)
        self._command_scale = np.asarray(cfg.command_scale, dtype=np.float64)

    def reset(self) -> None:
        """Clear the history buffer (re-primed on the next :meth:`build`)."""
        self._history[:] = 0.0
        self._primed = False

    def _compute_single(self, state: RobotState) -> np.ndarray:
        cfg = self.cfg
        lin = state.base_lin_vel_b * cfg.lin_vel_scale
        ang = state.base_ang_vel_b * cfg.ang_vel_scale
        grav = state.projected_gravity_b.copy()
        heading = np.array([np.sin(state.heading_error), np.cos(state.heading_error)], dtype=np.float64)
        cmd = state.command * self._command_scale
        jpos = (state.joint_pos - state.default_joint_pos) * cfg.joint_pos_scale
        jvel = state.joint_vel * cfg.joint_vel_scale
        act = state.action.copy()

        if cfg.add_noise:
            lin += self.rng.normal(0.0, cfg.noise_lin_vel, size=lin.shape)
            ang += self.rng.normal(0.0, cfg.noise_ang_vel, size=ang.shape)
            grav += self.rng.normal(0.0, cfg.noise_gravity, size=grav.shape)
            jpos += self.rng.normal(0.0, cfg.noise_joint_pos, size=jpos.shape)
            jvel += self.rng.normal(0.0, cfg.noise_joint_vel * cfg.joint_vel_scale, size=jvel.shape)

        parts = [lin, ang, grav, heading, cmd, jpos, jvel, act]
        if cfg.include_foot_contacts:
            parts.append(state.foot_contacts.astype(np.float64))
        parts.append(state.phase_obs.astype(np.float64))
        single = np.concatenate(parts).astype(np.float32)
        return np.clip(single, -cfg.clip_observations, cfg.clip_observations)

    def build(self, state: RobotState) -> np.ndarray:
        """Compute the scaled single frame, push it into history, and flatten.

        On the first call after :meth:`reset`, the history is filled with copies
        of the first frame so the policy sees a consistent-length input.

        Returns:
            The flattened history observation, shape ``(total_dim,)``.
        """
        single = self._compute_single(state)
        if not getattr(self, "_primed", False):
            self._history[:] = single
            self._primed = True
        else:
            self._history = np.roll(self._history, shift=-1, axis=0)
            self._history[-1] = single
        return self._history.reshape(-1).copy()
