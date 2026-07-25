"""Drive a trained Go1 policy to a point in the world.

Works with a plain walking checkpoint (the analytic tracking law does the
navigating) or with a goal-conditioned checkpoint fine-tuned by ``train_nav.py``.

Single goal, interactive viewer::

    python navigate.py --model logs/go1_flat/best_model/best_model.zip --goal 3 2

A patrol route of waypoints::

    python navigate.py --model logs/go1_flat/best_model/best_model.zip \
        --waypoints 3,0 3,3 0,3 0,0

Batch benchmark over random goals (no window), reporting success rate and path
efficiency::

    python navigate.py --model ... --benchmark 50 --headless

Add ``--goal-obs`` when the checkpoint was trained with goal observations.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from stable_baselines3 import PPO

from configs.default_config import Config, load_config
from env.arena import ArenaConfig
from env.goal import GoalConfig
from env.navigation_env import Go1NavigationEnv
from utils.training import make_clean_eval_config


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Navigate a trained Go1 policy to a point.")
    p.add_argument("--model", type=str, required=True, help="Path to a trained PPO .zip.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    p.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"),
                   help="Single world-frame goal.")
    p.add_argument("--waypoints", type=str, nargs="+", default=None,
                   help="Sequence of 'x,y' waypoints visited in order.")
    p.add_argument("--benchmark", type=int, default=0,
                   help="Run this many random-goal episodes and print statistics.")
    p.add_argument("--goal-obs", action="store_true",
                   help="Checkpoint expects the 4-D goal observation block.")
    p.add_argument("--command-mode", type=str, default="tracking", choices=["tracking", "zero"],
                   help="Source of the velocity command fed to the policy.")
    p.add_argument("--arena", type=float, nargs=2, default=[10.0, 10.0], metavar=("X", "Y"),
                   help="Arena size in metres. Pass 0 0 for an unbounded plane.")
    p.add_argument("--grid", type=int, default=0,
                   help="Snap goals to an NxN lattice of cell centres (0 = continuous).")
    p.add_argument("--no-walls", action="store_true", help="Unbounded plane with out-of-bounds termination.")
    p.add_argument("--no-marker", action="store_true",
                   help="Hide the goal marker (it is drawn by default).")
    p.add_argument("--tour", action="store_true",
                   help="Grid mode: visit a random permutation of cell centres.")
    p.add_argument("--tolerance", type=float, default=0.5,
                   help="Arrival radius in metres (drawn as the flag's ground disc).")
    p.add_argument("--arrival", type=str, default="proximity", choices=["proximity", "stop"],
                   help="'proximity' succeeds on entering the radius; 'stop' also requires halting.")
    p.add_argument("--max-speed", type=float, default=0.5, help="Approach speed cap in m/s.")
    p.add_argument("--timeout", type=float, default=40.0, help="Seconds allowed per goal.")
    p.add_argument("--seed", type=int, default=0, help="Evaluation seed.")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of the mean.")
    p.add_argument("--randomize", action="store_true", help="Keep domain randomization on.")
    p.add_argument("--headless", action="store_true", help="No viewer window.")
    return p.parse_args()


def build_configs(args: argparse.Namespace) -> tuple[Config, GoalConfig, ArenaConfig | None]:
    """Build the simulation, goal and arena configurations from the CLI arguments."""
    cfg = load_config(args.config)
    if not args.randomize:
        cfg = make_clean_eval_config(cfg)
    cfg.termination.episode_length_s = max(cfg.termination.episode_length_s, args.timeout)

    goal_cfg = GoalConfig()
    goal_cfg.position_tolerance = args.tolerance
    goal_cfg.arrival_mode = args.arrival
    if args.arrival == "stop":
        goal_cfg.hold_steps = 10
    goal_cfg.max_speed = min(args.max_speed, cfg.command.lin_vel_x[1])
    goal_cfg.max_yaw_rate = cfg.command.ang_vel_z[1]
    goal_cfg.max_strafe = min(goal_cfg.max_strafe, cfg.command.lin_vel_y[1])
    goal_cfg.resample_on_arrival = False

    arena_cfg = None
    if args.arena[0] > 0.0 and args.arena[1] > 0.0:
        arena_cfg = ArenaConfig(
            size_x=args.arena[0],
            size_y=args.arena[1],
            grid_cells=args.grid,
            walls=not args.no_walls,
        )
    return cfg, goal_cfg, arena_cfg


def parse_waypoints(tokens: list[str]) -> list[np.ndarray]:
    """Turn ``['3,0', '3,3']`` into a list of ``(2,)`` arrays."""
    points = []
    for token in tokens:
        parts = token.replace("(", "").replace(")", "").split(",")
        if len(parts) != 2:
            raise ValueError(f"Bad waypoint {token!r}; expected 'x,y'.")
        points.append(np.array([float(parts[0]), float(parts[1])]))
    return points


def run_route(
    model: PPO,
    env: Go1NavigationEnv,
    waypoints: list[np.ndarray],
    args: argparse.Namespace,
    viewer=None,
) -> dict[str, float]:
    """Drive through ``waypoints`` in order and return summary statistics.

    Args:
        model: The policy.
        env: A reset navigation environment.
        waypoints: World-frame targets, visited in sequence.
        args: Parsed CLI arguments.
        viewer: Optional MuJoCo passive viewer to sync each step.

    Returns:
        Dict with reached count, elapsed steps, path length and final distance.
    """
    deterministic = not args.stochastic
    max_steps_per_goal = int(args.timeout / env.control_dt)
    obs = env._last_obs  # set by the caller after reset
    reached, total_steps, path_length = 0, 0, 0.0
    fell = False

    for index, point in enumerate(waypoints):
        env.set_goal(float(point[0]), float(point[1]))
        steps = 0
        while steps < max_steps_per_goal:
            prev_xy = env.base_xy
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, _ = env.step(action)
            path_length += float(np.linalg.norm(env.base_xy - prev_xy))
            steps += 1
            total_steps += 1

            if viewer is not None:
                viewer.sync()
                time.sleep(max(0.0, env.control_dt - 0.002))
                if not viewer.is_running():
                    return {"reached": reached, "steps": total_steps,
                            "path_length": path_length, "fell": fell,
                            "final_distance": env.goal.state.distance}

            if not args.headless and steps % 5 == 0:
                sys.stdout.write(
                    f"\rwaypoint {index + 1}/{len(waypoints)}  "
                    f"dist={env.goal.state.distance:5.2f} m  "
                    f"heading_err={np.degrees(env.goal.state.heading_error):+6.1f} deg  "
                    f"cmd=[{env.commands[0]:+.2f} {env.commands[1]:+.2f} {env.commands[2]:+.2f}]   "
                )
                sys.stdout.flush()

            if env.goal.arrived:
                reached += 1
                break
            if terminated:
                fell = True
                return {"reached": reached, "steps": total_steps, "path_length": path_length,
                        "fell": True, "final_distance": env.goal.state.distance}
            if truncated:
                break

    return {"reached": reached, "steps": total_steps, "path_length": path_length,
            "fell": fell, "final_distance": env.goal.state.distance}


def main() -> None:
    """Entry point."""
    args = parse_args()
    cfg, goal_cfg, arena_cfg = build_configs(args)
    model = PPO.load(args.model, device="cpu")

    env = Go1NavigationEnv(
        cfg,
        goal_config=goal_cfg,
        arena_config=arena_cfg,
        goal_marker=not args.no_marker,
        append_goal_obs=args.goal_obs,
        command_mode=args.command_mode,
        add_goal_rewards=False,
    )

    if model.observation_space.shape != env.observation_space.shape:
        raise SystemExit(
            f"Observation mismatch: checkpoint expects {model.observation_space.shape}, "
            f"env produces {env.observation_space.shape}. "
            f"{'Drop' if args.goal_obs else 'Add'} --goal-obs."
        )

    if args.benchmark:
        successes, efficiencies, falls = 0, [], 0
        for episode in range(args.benchmark):
            obs, info = env.reset(seed=args.seed + episode)
            env._last_obs = obs
            start = env.base_xy.copy()
            target = env.goal.goal_w.copy()
            stats = run_route(model, env, [target], args, viewer=None)
            straight = float(np.linalg.norm(target - start))
            if stats["reached"]:
                successes += 1
                efficiencies.append(straight / max(stats["path_length"], 1e-3))
            falls += int(stats["fell"])
            print(f"episode {episode + 1:3d}/{args.benchmark}  "
                  f"goal=({target[0]:+.2f}, {target[1]:+.2f})  "
                  f"{'reached' if stats['reached'] else 'missed '}  "
                  f"final_dist={stats['final_distance']:.2f} m")
        print(f"\nsuccess rate      : {successes / args.benchmark:.1%}")
        print(f"falls             : {falls}")
        if efficiencies:
            print(f"path efficiency   : {np.mean(efficiencies):.2f} "
                  f"(1.00 = perfectly straight)")
        env.close()
        return

    if args.waypoints:
        route = parse_waypoints(args.waypoints)
    elif args.goal:
        route = [np.array(args.goal, dtype=np.float64)]
    elif args.tour and arena_cfg is not None and arena_cfg.grid_cells > 0:
        centers = env.arena.all_cell_centers()
        order = np.random.default_rng(args.seed).permutation(len(centers))
        route = [centers[i] for i in order]
    else:
        route = [np.array([3.0, 0.0])]

    obs, _ = env.reset(seed=args.seed)
    env._last_obs = obs

    if args.headless:
        stats = run_route(model, env, route, args, viewer=None)
    else:
        from mujoco import viewer as mj_viewer

        with mj_viewer.launch_passive(env.robot.model, env.robot.data) as viewer:
            stats = run_route(model, env, route, args, viewer=viewer)

    print(f"\nreached {stats['reached']}/{len(route)} waypoints in "
          f"{stats['steps'] * env.control_dt:.1f} s, "
          f"path length {stats['path_length']:.2f} m, "
          f"final distance {stats['final_distance']:.2f} m"
          f"{'  (robot fell)' if stats['fell'] else ''}")
    env.close()


if __name__ == "__main__":
    main()
