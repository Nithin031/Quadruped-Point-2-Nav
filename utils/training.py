"""Factories shared by the training and evaluation entry points.

Keeps the wiring between the config, the Gymnasium env, the SB3 vectorized-env
wrappers and the PPO constructor in one place so ``train.py`` and
``evaluate.py`` stay short and consistent.
"""
from __future__ import annotations

import copy
from typing import Callable

import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from configs.default_config import Config
from env.locomotion_env import Go1LocomotionEnv

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "elu": nn.ELU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
}


def activation_from_name(name: str) -> type[nn.Module]:
    """Return the ``torch.nn`` activation class for ``name``."""
    try:
        return _ACTIVATIONS[name.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown activation {name!r}; choose from {list(_ACTIVATIONS)}") from exc


def make_env(
    config: Config, seed: int, rank: int = 0, render_mode: str | None = None
) -> Callable[[], Monitor]:
    """Return a thunk that builds a seeded, ``Monitor``-wrapped environment.

    Args:
        config: Project configuration.
        seed: Base random seed; each rank is offset from it.
        rank: Index of this environment within the vectorized set.
        render_mode: Optional render mode for the created env.
    """

    def _init() -> Monitor:
        env = Go1LocomotionEnv(config, render_mode=render_mode)
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def build_vec_env(
    config: Config, num_envs: int, seed: int, render_mode: str | None = None
) -> VecEnv:
    """Build a vectorized environment (subprocess for ``num_envs > 1``)."""
    env_fns = [make_env(config, seed, rank, render_mode) for rank in range(num_envs)]
    if num_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


def make_clean_eval_config(config: Config) -> Config:
    """Return a copy of ``config`` with noise and randomization disabled.

    Used for deterministic evaluation so the reported metric reflects the policy
    rather than the sampled disturbances.
    """
    cfg = copy.deepcopy(config)
    cfg.obs.add_noise = False
    cfg.randomization.enabled = False
    cfg.command.standing_probability = 0.0
    return cfg


def build_ppo(config: Config, vec_env: VecEnv, tensorboard_log: str | None) -> PPO:
    """Construct a PPO model matching the reference hyperparameters.

    Args:
        config: Project configuration (uses ``config.ppo`` and ``config.train``).
        vec_env: The training vectorized environment.
        tensorboard_log: Directory for TensorBoard logs, or ``None``.
    """
    ppo = config.ppo
    n_envs = vec_env.num_envs
    batch_size = max(1, (n_envs * ppo.n_steps) // ppo.num_mini_batches)

    policy_kwargs = dict(
        net_arch=dict(pi=list(ppo.hidden_dims), vf=list(ppo.hidden_dims)),
        activation_fn=activation_from_name(ppo.activation),
        log_std_init=ppo.init_log_std,
        ortho_init=True,
    )

    lr = ppo.learning_rate
    if getattr(ppo, "learning_rate_schedule", "constant") == "linear":
        def lr_schedule(progress_remaining: float) -> float:
            return progress_remaining * ppo.learning_rate
        lr = lr_schedule

    return PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=lr,
        n_steps=ppo.n_steps,
        batch_size=batch_size,
        n_epochs=ppo.n_epochs,
        gamma=ppo.gamma,
        gae_lambda=ppo.gae_lambda,
        clip_range=ppo.clip_range,
        ent_coef=ppo.ent_coef,
        vf_coef=ppo.vf_coef,
        max_grad_norm=ppo.max_grad_norm,
        target_kl=ppo.target_kl,
        policy_kwargs=policy_kwargs,
        tensorboard_log=tensorboard_log,
        seed=config.train.seed,
        device=config.train.device,
        verbose=1,
    )
