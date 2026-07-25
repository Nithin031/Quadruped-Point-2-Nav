"""Curriculum for command difficulty and disturbances.

Learning starts easy - mostly standing and a fraction of the full velocity
range - and ramps up to the full command range with stronger pushes. Progress
is captured by a scalar ``level`` in ``[0, 1]`` that scales:

* the sampled command ranges (from staged easy ranges up to full),
* the probability of a stand-still command (down to the configured value), and
* the magnitude of random pushes (from 0 up to full).

The level advances either from per-environment tracking performance
(``mode="performance"``, self-contained) or from an external schedule driven by
total training steps (``mode="schedule"``). ``mode="off"`` fixes the level at 1.
"""
from __future__ import annotations

import numpy as np

from configs.default_config import CommandConfig, CurriculumConfig


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _range_lerp(
    initial: tuple[float, float],
    full: tuple[float, float],
    level: float,
    unlock_level: float,
) -> tuple[float, float]:
    progress = _smoothstep((level - unlock_level) / max(1.0 - unlock_level, 1e-6))
    return (_lerp(initial[0], full[0], progress), _lerp(initial[1], full[1], progress))


class CurriculumManager:
    """Tracks and advances the training difficulty level.

    Args:
        cfg: Curriculum configuration.
        command_cfg: Command configuration holding the full ranges/probability.
    """

    def __init__(self, cfg: CurriculumConfig, command_cfg: CommandConfig) -> None:
        self.cfg = cfg
        self.command_cfg = command_cfg
        # When disabled or off, jump straight to full difficulty.
        self._level = 0.0 if (cfg.enabled and cfg.mode != "off") else 1.0
        self._good_episode_count = 0

    @property
    def level(self) -> float:
        return self._level

    def set_level(self, level: float) -> None:
        """Externally set the level (used by ``mode="schedule"``)."""
        self._level = float(np.clip(level, 0.0, 1.0))

    def command_ranges(self) -> dict[str, tuple[float, float]]:
        """Return the current (possibly shrunk) command sampling ranges."""
        fallback_frac = _lerp(self.cfg.initial_range_fraction, 1.0, self._level)
        initial_x = getattr(
            self.cfg,
            "initial_lin_vel_x",
            (self.command_cfg.lin_vel_x[0] * fallback_frac, self.command_cfg.lin_vel_x[1] * fallback_frac),
        )
        initial_y = getattr(
            self.cfg,
            "initial_lin_vel_y",
            (self.command_cfg.lin_vel_y[0] * fallback_frac, self.command_cfg.lin_vel_y[1] * fallback_frac),
        )
        initial_wz = getattr(
            self.cfg,
            "initial_ang_vel_z",
            (self.command_cfg.ang_vel_z[0] * fallback_frac, self.command_cfg.ang_vel_z[1] * fallback_frac),
        )
        return {
            "lin_vel_x": _range_lerp(
                initial_x,
                self.command_cfg.lin_vel_x,
                self._level,
                getattr(self.cfg, "lin_vel_x_unlock_level", 0.0),
            ),
            "lin_vel_y": _range_lerp(
                initial_y,
                self.command_cfg.lin_vel_y,
                self._level,
                getattr(self.cfg, "lin_vel_y_unlock_level", 0.0),
            ),
            "ang_vel_z": _range_lerp(
                initial_wz,
                self.command_cfg.ang_vel_z,
                self._level,
                getattr(self.cfg, "ang_vel_z_unlock_level", 0.0),
            ),
        }

    def standing_probability(self) -> float:
        """Return the current probability of sampling a stand-still command."""
        return _lerp(
            self.cfg.initial_standing_probability,
            self.command_cfg.standing_probability,
            self._level,
        )

    def push_scale(self) -> float:
        """Return the current push-magnitude scale in ``[0, 1]``."""
        return self._level

    def update_from_performance(self, mean_tracking_per_step: float, episode_length: int, max_length: int) -> None:
        """Advance the level if recent command tracking was good enough.

        Called at the end of each episode in ``mode="performance"``.

        Args:
            mean_tracking_per_step: Mean of the (weighted) velocity-tracking
                reward over the finished episode, normalized to ``[0, 1]``.
            episode_length: Number of steps this episode lasted.
            max_length: Maximum possible steps (for fall detection).
        """
        if not self.cfg.enabled or self.cfg.mode != "performance":
            return
            
        # Require good tracking and surviving for at least 95% of the episode
        if mean_tracking_per_step > self.cfg.level_up_tracking_threshold and episode_length >= max_length * 0.95:
            self._good_episode_count += 1
        else:
            self._good_episode_count = max(0, self._good_episode_count - 1)
            
        if self._good_episode_count >= 5:
            self._level = float(np.clip(self._level + self.cfg.level_step, 0.0, 1.0))
            self._good_episode_count = 0

    def update_from_schedule(self, total_steps: int) -> None:
        """Advance the level linearly with ``total_steps`` in ``mode="schedule"``."""
        if not self.cfg.enabled or self.cfg.mode != "schedule":
            return
        self._level = float(np.clip(total_steps / max(1, self.cfg.schedule_total_steps), 0.0, 1.0))
