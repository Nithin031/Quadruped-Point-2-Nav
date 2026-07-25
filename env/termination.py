"""Episode termination logic.

Distinguishes *failure* terminations (the robot fell, flipped, or the sim went
invalid) from *timeouts*. The distinction matters for PPO: a timeout is a
truncation and its value should be bootstrapped, whereas a failure is a true
terminal state. The Gymnasium API carries this via separate ``terminated`` and
``truncated`` flags, which this manager returns.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from configs.default_config import TerminationConfig
from utils.state import RobotState


@dataclass
class TerminationResult:
    """Outcome of a termination check for one step."""

    terminated: bool          # failure state (fell / flipped / invalid)
    truncated: bool           # time limit reached
    reason: str               # human-readable cause ("", "fell", "flip", ...)


class TerminationManager:
    """Evaluates the per-step termination conditions.

    Args:
        cfg: Termination configuration.
    """

    def __init__(self, cfg: TerminationConfig) -> None:
        self.cfg = cfg

    def check(self, state: RobotState, step: int, max_steps: int) -> TerminationResult:
        """Return the termination/truncation result for the current state.

        Args:
            state: The RobotState snapshot to inspect.
            step: Number of control steps elapsed this episode.
            max_steps: Episode length in control steps.
        """
        if not state.state_valid:
            return TerminationResult(True, False, "invalid")

        proj_grav = state.projected_gravity_b
        # Upside-down or heavily tilted: the horizontal gravity component is large
        # or the vertical component points upward.
        if np.linalg.norm(proj_grav[:2]) > self.cfg.max_tilt or proj_grav[2] > 0.0:
            return TerminationResult(True, False, "flip")

        if state.base_height < self.cfg.min_base_height:
            return TerminationResult(True, False, "low")

        if self.cfg.terminate_on_trunk_contact and state.trunk_contact:
            return TerminationResult(True, False, "trunk_contact")

        if step >= max_steps:
            return TerminationResult(False, True, "timeout")

        return TerminationResult(False, False, "")
