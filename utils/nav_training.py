"""Factories and warm-start helpers for point-navigation training.

Mirrors :mod:`utils.training` but builds :class:`~env.navigation_env.Go1NavigationEnv`
instead of the velocity-tracking env, and adds the weight surgery needed to
initialize a goal-conditioned policy from a walking checkpoint whose
observation vector is four numbers per frame shorter.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from configs.default_config import Config
from env.arena import ArenaConfig
from env.goal import GoalConfig
from env.navigation_env import Go1NavigationEnv


def make_nav_env(
    config: Config,
    goal_config: GoalConfig,
    seed: int,
    rank: int = 0,
    render_mode: str | None = None,
    *,
    arena_config: ArenaConfig | None = None,
    append_goal_obs: bool = True,
    command_mode: str = "tracking",
    goal_marker: bool = False,
) -> Callable[[], Monitor]:
    """Return a thunk building a seeded, ``Monitor``-wrapped navigation env."""

    def _init() -> Monitor:
        env = Go1NavigationEnv(
            config,
            goal_config=goal_config,
            arena_config=arena_config,
            render_mode=render_mode,
            goal_marker=goal_marker,
            append_goal_obs=append_goal_obs,
            command_mode=command_mode,
        )
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def build_nav_vec_env(
    config: Config,
    goal_config: GoalConfig,
    num_envs: int,
    seed: int,
    *,
    arena_config: ArenaConfig | None = None,
    append_goal_obs: bool = True,
    command_mode: str = "tracking",
) -> VecEnv:
    """Build a vectorized navigation environment."""
    env_fns = [
        make_nav_env(
            config,
            goal_config,
            seed,
            rank,
            arena_config=arena_config,
            append_goal_obs=append_goal_obs,
            command_mode=command_mode,
        )
        for rank in range(num_envs)
    ]
    if num_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


# ---------------------------------------------------------------------------
# Warm start
# ---------------------------------------------------------------------------
def warm_start_from_walking(
    walking_path: str,
    nav_model: PPO,
    frames: int,
    walk_frame_dim: int,
    goal_dim: int = 4,
) -> None:
    """Copy a walking policy's weights into a wider goal-conditioned policy.

    Both observation vectors are ``frames`` stacked frames. The navigation frame
    is the walking frame with ``goal_dim`` extra values appended, so the input
    layer's columns interleave: for each frame, ``walk_frame_dim`` columns that
    have a pretrained counterpart followed by ``goal_dim`` fresh ones. This
    copies the matching columns and zero-initializes the goal columns, so the
    fine-tune starts out behaving exactly like the walking policy and only
    departs from it as the goal weights grow. Every other layer transfers
    verbatim.

    Args:
        walking_path: Path to the trained walking PPO ``.zip``.
        nav_model: Freshly constructed navigation PPO model, modified in place.
        frames: ``config.obs.history_length``.
        walk_frame_dim: Per-frame observation width of the walking policy.
        goal_dim: Width of the appended goal block.

    Raises:
        ValueError: If the checkpoint's layer shapes do not match the
            navigation policy's outside of the input layer.
    """
    src = PPO.load(walking_path, device=nav_model.device)
    src_sd = src.policy.state_dict()
    dst_sd = nav_model.policy.state_dict()

    nav_frame_dim = walk_frame_dim + goal_dim
    # Column indices in the wide input that correspond to walking-policy columns.
    keep = np.concatenate(
        [np.arange(f * nav_frame_dim, f * nav_frame_dim + walk_frame_dim) for f in range(frames)]
    )

    transferred, skipped = 0, []
    for name, dst_param in dst_sd.items():
        if name not in src_sd:
            skipped.append(name)
            continue
        src_param = src_sd[name]
        if src_param.shape == dst_param.shape:
            dst_sd[name] = src_param.clone()
            transferred += 1
        elif src_param.dim() == 2 and src_param.shape[0] == dst_param.shape[0]:
            # An input layer: widen it, dropping the pretrained columns into
            # their new positions and leaving the goal columns at zero.
            wide = torch.zeros_like(dst_param)
            wide[:, torch.as_tensor(keep, dtype=torch.long)] = src_param.clone()
            dst_sd[name] = wide
            transferred += 1
        else:
            raise ValueError(
                f"Cannot transfer {name}: source {tuple(src_param.shape)} vs "
                f"target {tuple(dst_param.shape)}"
            )

    nav_model.policy.load_state_dict(dst_sd)
    print(f"[warm-start] transferred {transferred} tensors from {walking_path}")
    if skipped:
        print(f"[warm-start] freshly initialized: {', '.join(skipped)}")
