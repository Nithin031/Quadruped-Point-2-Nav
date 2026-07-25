"""Stable-Baselines3 callbacks for logging and curriculum control.

* :class:`RewardTermLoggingCallback` aggregates the per-term reward breakdown
  and curriculum level emitted by the env and writes them to TensorBoard once
  per rollout, so each shaping term can be inspected independently.
* :class:`CurriculumScheduleCallback` drives the difficulty level from total
  training steps when the curriculum is in ``"schedule"`` mode.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class RewardTermLoggingCallback(BaseCallback):
    """Log mean reward-term contributions and curriculum stats to TensorBoard."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._sums: dict[str, float] = defaultdict(float)
        self._count: int = 0
        self._ep_reasons: dict[str, int] = defaultdict(int)

    def _on_rollout_start(self) -> None:
        self._sums.clear()
        self._count = 0
        self._ep_reasons.clear()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            terms = info.get("reward_terms")
            if terms is not None:
                for key, value in terms.items():
                    self._sums[key] += float(value)
                self._count += 1
            reason = info.get("episode_reason")
            if reason is not None:
                self._ep_reasons[reason or "timeout"] += 1
        return True

    def _on_rollout_end(self) -> None:
        if self._count > 0:
            for key, total in self._sums.items():
                self.logger.record(f"reward_terms/{key}", total / self._count)
        # Curriculum level averaged across the parallel environments.
        try:
            levels = self.training_env.env_method("get_curriculum_level")
            self.logger.record("curriculum/level", float(np.mean(levels)))
        except Exception:
            pass
        total_ep = sum(self._ep_reasons.values())
        if total_ep > 0:
            for reason, n in self._ep_reasons.items():
                self.logger.record(f"termination/{reason}", n / total_ep)


class CurriculumScheduleCallback(BaseCallback):
    """Advance the curriculum level linearly with total environment steps.

    Only has an effect when the curriculum ``mode`` is ``"schedule"``; the env
    ignores :meth:`set_curriculum_level` otherwise for performance/off modes.

    Args:
        total_steps: Environment steps at which the level reaches 1.0.
    """

    def __init__(self, total_steps: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.total_steps = max(1, total_steps)

    def _on_step(self) -> bool:
        level = float(np.clip(self.num_timesteps / self.total_steps, 0.0, 1.0))
        self.training_env.env_method("set_curriculum_level", level)
        return True


class MetricsPrintingCallback(BaseCallback):
    """Prints a formatted table of recommended metrics every rollout."""

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.metrics_sums = defaultdict(float)
        self.metrics_counts = defaultdict(int)

    def _on_rollout_start(self) -> None:
        self.metrics_sums.clear()
        self.metrics_counts.clear()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "metrics" in info:
                for k, v in info["metrics"].items():
                    self.metrics_sums[k] += v
                    self.metrics_counts[k] += 1
        return True

    def _on_rollout_end(self) -> None:
        if self.metrics_counts.get("Episode Length", 0) > 0:
            print("\n" + "="*45)
            print(f"{'Metric':<25} | {'Value':>15}")
            print("-" * 45)
            keys = [
                "Reward", "Episode Length", "Distance Traveled", "Average Forward Velocity",
                "Target Velocity", "Velocity Tracking Error", "Success Rate", "Number of Falls",
                "Mean Base Height", "Roll RMS", "Pitch RMS", "Mean Abs Lateral Velocity",
                "Mean Abs Yaw Rate", "Feet Air Time",
                "Foot Slip Distance", "Energy Consumption", "Cost of Transport"
            ]
            for k in keys:
                if k in self.metrics_sums:
                    total = self.metrics_sums[k]
                    count = self.metrics_counts[k]
                    if k == "Number of Falls":
                        val = total
                    elif k == "Success Rate":
                        val = total / max(count, 1)
                    else:
                        val = total / max(count, 1)
                    print(f"{k:<25} | {val:>15.4f}")
            print("="*45 + "\n")
