"""Train a Unitree Go1 to walk in MuJoCo with PPO.

Usage examples
--------------
Train with defaults (writes checkpoints, best model and TensorBoard logs under
``logs/<run_name>/``)::

    python train.py

Common overrides::

    python train.py --num-envs 32 --timesteps 40000000 --seed 7
    python train.py --config configs/go1_flat.yaml
    python train.py --resume logs/go1_flat/checkpoints/go1_2000000_steps.zip

Monitor training::

    tensorboard --logdir logs
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed

from configs.default_config import Config, load_config
from utils.callbacks import CurriculumScheduleCallback, RewardTermLoggingCallback, MetricsPrintingCallback
from utils.training import build_ppo, build_vec_env, make_clean_eval_config, make_env


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train Go1 locomotion with PPO in MuJoCo.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    p.add_argument("--timesteps", type=int, default=None, help="Total training timesteps.")
    p.add_argument("--num-envs", type=int, default=None, help="Number of parallel environments.")
    p.add_argument("--seed", type=int, default=None, help="Random seed.")
    p.add_argument("--device", type=str, default=None, help="'auto', 'cpu' or 'cuda'.")
    p.add_argument("--run-name", type=str, default=None, help="Sub-directory name under logs/.")
    p.add_argument("--log-dir", type=str, default=None, help="Root directory for logs.")
    p.add_argument("--resume", type=str, default=None, help="Path to a checkpoint .zip to resume.")
    return p.parse_args()


def apply_cli_overrides(cfg: Config, args: argparse.Namespace) -> None:
    """Overlay command-line arguments onto the configuration in place."""
    if args.timesteps is not None:
        cfg.ppo.total_timesteps = args.timesteps
    if args.num_envs is not None:
        cfg.ppo.num_envs = args.num_envs
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.device is not None:
        cfg.train.device = args.device
    if args.run_name is not None:
        cfg.train.run_name = args.run_name
    if args.log_dir is not None:
        cfg.train.log_dir = args.log_dir


def main() -> None:
    """Run the full training loop."""
    args = parse_args()
    cfg = load_config(args.config)
    apply_cli_overrides(cfg, args)
    set_random_seed(cfg.train.seed)

    run_dir = os.path.join(cfg.train.log_dir, cfg.train.run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best_model")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)

    n_envs = cfg.ppo.num_envs
    print(f"[train] run={cfg.train.run_name} envs={n_envs} device={cfg.train.device} "
          f"seed={cfg.train.seed} timesteps={cfg.ppo.total_timesteps:,}")

    # Environments.
    train_env = build_vec_env(cfg, n_envs, cfg.train.seed)
    eval_cfg = make_clean_eval_config(cfg)
    eval_env = build_vec_env(eval_cfg, cfg.train.num_eval_envs, cfg.train.seed + 10_000)

    # Model (new or resumed).
    if args.resume:
        print(f"[train] resuming from {args.resume}")
        model = PPO.load(args.resume, env=train_env, device=cfg.train.device,
                         tensorboard_log=run_dir)
        reset_num_timesteps = False
    else:
        model = build_ppo(cfg, train_env, tensorboard_log=run_dir)
        reset_num_timesteps = True

    # Callbacks: checkpoints, best-model eval, reward-term + curriculum logging.
    save_freq = max(1, cfg.train.save_interval_steps // n_envs)
    eval_freq = max(1, cfg.train.eval_interval_steps // n_envs)
    callbacks = [
        CheckpointCallback(save_freq=save_freq, save_path=ckpt_dir, name_prefix="go1"),
        EvalCallback(
            eval_env,
            best_model_save_path=best_dir,
            log_path=run_dir,
            eval_freq=eval_freq,
            n_eval_episodes=cfg.train.eval_episodes,
            deterministic=True,
            render=False,
        ),
        MetricsPrintingCallback(),
        RewardTermLoggingCallback(),
    ]
    if cfg.curriculum.enabled and cfg.curriculum.mode == "schedule":
        callbacks.append(CurriculumScheduleCallback(cfg.curriculum.schedule_total_steps))

    try:
        model.learn(
            total_timesteps=cfg.ppo.total_timesteps,
            callback=CallbackList(callbacks),
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=True,
        )
    finally:
        final_path = os.path.join(run_dir, "final_model.zip")
        model.save(final_path)
        train_env.close()
        eval_env.close()
        print(f"[train] saved final model to {final_path}")


if __name__ == "__main__":
    main()
