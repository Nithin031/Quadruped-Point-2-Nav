"""Fine-tune a goal-conditioned point-navigation policy with PPO.

Assumes you already have a working walking checkpoint. The navigation policy is
warm-started from it so training begins from a competent gait and only has to
learn goal-directed corrections - typically a few million steps rather than the
tens of millions the walking policy took.

Usage::

    python train_nav.py --walking-model logs/go1_flat/best_model/best_model.zip
    python train_nav.py --walking-model ... --timesteps 8000000 --num-envs 32
    python train_nav.py --resume logs/go1_nav/checkpoints/nav_2000000_steps.zip

Monitor::

    tensorboard --logdir logs
"""
from __future__ import annotations

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed

from configs.default_config import Config, load_config
from env.arena import ArenaConfig
from env.goal import GoalConfig
from utils.callbacks import MetricsPrintingCallback, RewardTermLoggingCallback
from utils.nav_training import build_nav_vec_env, warm_start_from_walking
from utils.training import build_ppo, make_clean_eval_config

GOAL_OBS_DIM = 4


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Train Go1 point navigation with PPO.")
    p.add_argument("--walking-model", type=str, default=None,
                   help="Walking checkpoint to warm-start from (strongly recommended).")
    p.add_argument("--resume", type=str, default=None, help="Navigation checkpoint to resume.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    p.add_argument("--timesteps", type=int, default=10_000_000, help="Total training timesteps.")
    p.add_argument("--num-envs", type=int, default=None, help="Number of parallel environments.")
    p.add_argument("--seed", type=int, default=None, help="Random seed.")
    p.add_argument("--device", type=str, default=None, help="'auto', 'cpu' or 'cuda'.")
    p.add_argument("--run-name", type=str, default="go1_nav", help="Sub-directory under logs/.")
    p.add_argument("--command-mode", type=str, default="tracking", choices=["tracking", "zero"],
                   help="'tracking' keeps the analytic command as a prior (recommended).")
    p.add_argument("--max-distance", type=float, default=6.0, help="Farthest sampled goal, metres.")
    p.add_argument("--arena", type=float, nargs=2, default=[10.0, 10.0], metavar=("X", "Y"),
                   help="Arena size in metres. Pass 0 0 to train on an unbounded plane.")
    p.add_argument("--grid", type=int, default=0,
                   help="Snap goals to an NxN lattice of cell centres (0 = continuous).")
    p.add_argument("--no-walls", action="store_true", help="Unbounded plane with out-of-bounds termination.")
    p.add_argument("--single-goal", action="store_true",
                   help="End the episode on arrival instead of chaining waypoints.")
    return p.parse_args()


def build_goal_config(args: argparse.Namespace, cfg: Config) -> GoalConfig:
    """Assemble the goal config, clamped to the command ranges the gait knows."""
    goal_cfg = GoalConfig()
    goal_cfg.max_distance = args.max_distance
    goal_cfg.resample_on_arrival = not args.single_goal
    # Never ask the tracking law for a command outside the walking policy's
    # trained envelope - that is the fastest way to make a good gait fall over.
    goal_cfg.max_speed = min(goal_cfg.max_speed, cfg.command.lin_vel_x[1])
    goal_cfg.max_strafe = min(goal_cfg.max_strafe, cfg.command.lin_vel_y[1])
    goal_cfg.max_yaw_rate = min(goal_cfg.max_yaw_rate, cfg.command.ang_vel_z[1])
    return goal_cfg


def main() -> None:
    """Run the navigation fine-tuning loop."""
    args = parse_args()
    cfg = load_config(args.config)
    if args.num_envs is not None:
        cfg.ppo.num_envs = args.num_envs
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.device is not None:
        cfg.train.device = args.device
    cfg.ppo.total_timesteps = args.timesteps
    cfg.train.run_name = args.run_name
    # Multi-waypoint episodes need room to reach several goals.
    if not args.single_goal:
        cfg.termination.episode_length_s = max(cfg.termination.episode_length_s, 40.0)
    set_random_seed(cfg.train.seed)

    goal_cfg = build_goal_config(args, cfg)
    arena_cfg = None
    if args.arena[0] > 0.0 and args.arena[1] > 0.0:
        arena_cfg = ArenaConfig(
            size_x=args.arena[0],
            size_y=args.arena[1],
            grid_cells=args.grid,
            walls=not args.no_walls,
        )
        print(f"[train_nav] arena {args.arena[0]} x {args.arena[1]} m, "
              f"grid={args.grid or 'continuous'}, walls={not args.no_walls}")

    run_dir = os.path.join(cfg.train.log_dir, cfg.train.run_name)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    best_dir = os.path.join(run_dir, "best_model")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)

    n_envs = cfg.ppo.num_envs
    print(f"[train_nav] run={cfg.train.run_name} envs={n_envs} "
          f"timesteps={cfg.ppo.total_timesteps:,} command_mode={args.command_mode}")

    train_env = build_nav_vec_env(
        cfg, goal_cfg, n_envs, cfg.train.seed, arena_config=arena_cfg,
        append_goal_obs=True, command_mode=args.command_mode,
    )
    eval_env = build_nav_vec_env(
        make_clean_eval_config(cfg), goal_cfg, cfg.train.num_eval_envs,
        cfg.train.seed + 10_000, arena_config=arena_cfg,
        append_goal_obs=True, command_mode=args.command_mode,
    )

    if args.resume:
        print(f"[train_nav] resuming from {args.resume}")
        model = PPO.load(args.resume, env=train_env, device=cfg.train.device,
                         tensorboard_log=run_dir)
        reset_num_timesteps = False
    else:
        model = build_ppo(cfg, train_env, tensorboard_log=run_dir)
        reset_num_timesteps = True
        if args.walking_model:
            nav_frame_dim = train_env.observation_space.shape[0] // cfg.obs.history_length
            warm_start_from_walking(
                args.walking_model,
                model,
                frames=cfg.obs.history_length,
                walk_frame_dim=nav_frame_dim - GOAL_OBS_DIM,
                goal_dim=GOAL_OBS_DIM,
            )
        else:
            print("[train_nav] no --walking-model given; training navigation from scratch "
                  "(much slower)")

    save_freq = max(1, cfg.train.save_interval_steps // n_envs)
    eval_freq = max(1, cfg.train.eval_interval_steps // n_envs)
    callbacks = [
        CheckpointCallback(save_freq=save_freq, save_path=ckpt_dir, name_prefix="nav"),
        EvalCallback(eval_env, best_model_save_path=best_dir, log_path=run_dir,
                     eval_freq=eval_freq, n_eval_episodes=cfg.train.eval_episodes,
                     deterministic=True, render=False),
        MetricsPrintingCallback(),
        RewardTermLoggingCallback(),
    ]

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
        print(f"[train_nav] saved final model to {final_path}")


if __name__ == "__main__":
    main()
