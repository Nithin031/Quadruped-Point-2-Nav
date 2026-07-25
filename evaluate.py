"""Evaluate / visualize a trained Go1 locomotion policy in MuJoCo.

Interactive viewer (default) - opens the MuJoCo viewer and lets you drive the
robot with the keyboard::

    python evaluate.py --model logs/go1_flat/best_model/best_model.zip

Keyboard controls (interactive):
    W / S : increase / decrease forward velocity command (vx)
    A / D : increase / decrease sideways velocity command (vy)
    Q / E : increase / decrease yaw-rate command (wz)
    arrows: vx (up/down), wz (left/right)
    space : stop (zero all commands)
    the live reward, actual speed and commanded speed are printed to the console.

Headless mode - records an MP4 instead of opening a window (useful on servers)::

    python evaluate.py --model logs/go1_flat/best_model/best_model.zip \
        --headless --record rollout.mp4
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO

from configs.default_config import Config, load_config
from env.locomotion_env import Go1LocomotionEnv
from utils.training import make_clean_eval_config


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(description="Evaluate a trained Go1 locomotion policy.")
    p.add_argument("--model", type=str, required=True, help="Path to a trained PPO .zip.")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    p.add_argument("--episodes", type=int, default=5, help="Episodes to run (headless/metrics).")
    p.add_argument("--seed", type=int, default=0, help="Evaluation seed.")
    p.add_argument("--stochastic", action="store_true", help="Sample actions instead of using the mean.")
    p.add_argument("--randomize", action="store_true", help="Keep domain randomization/noise on.")
    p.add_argument("--headless", action="store_true", help="Record a video instead of opening a viewer.")
    p.add_argument("--record", type=str, default="rollout.mp4", help="Output video path (headless).")
    p.add_argument("--vx", type=float, default=0.4, help="Initial forward velocity command.")
    p.add_argument("--vy", type=float, default=0.0, help="Initial sideways velocity command.")
    p.add_argument("--wz", type=float, default=0.0, help="Initial yaw-rate command.")
    return p.parse_args()


def build_eval_config(args: argparse.Namespace) -> Config:
    """Build the evaluation config (clean unless ``--randomize`` is passed)."""
    cfg = load_config(args.config)
    if not args.randomize:
        cfg = make_clean_eval_config(cfg)
    # A single command is set manually during evaluation; disable resampling.
    cfg.command.resampling_time_s = 0.0
    return cfg


def clamp_command(cfg: Config, cmd: np.ndarray) -> np.ndarray:
    """Clamp a command vector to the configured ranges."""
    lo = np.array([cfg.command.lin_vel_x[0], cfg.command.lin_vel_y[0], cfg.command.ang_vel_z[0]])
    hi = np.array([cfg.command.lin_vel_x[1], cfg.command.lin_vel_y[1], cfg.command.ang_vel_z[1]])
    return np.clip(cmd, lo, hi)


def run_interactive(model: PPO, env: Go1LocomotionEnv, cfg: Config, args: argparse.Namespace) -> None:
    """Open the MuJoCo viewer and drive the policy with keyboard commands."""
    from mujoco import viewer as mj_viewer

    command = clamp_command(cfg, np.array([args.vx, args.vy, args.wz], dtype=np.float64))
    step = np.array([0.1, 0.1, 0.1])  # command increment per keypress

    def key_callback(keycode: int) -> None:
        nonlocal command
        delta = np.zeros(3)
        if keycode in (87, 265):      # W / up
            delta[0] += step[0]
        elif keycode in (83, 264):    # S / down
            delta[0] -= step[0]
        elif keycode == 65:           # A
            delta[1] += step[1]
        elif keycode == 68:           # D
            delta[1] -= step[1]
        elif keycode in (81, 263):    # Q / left
            delta[2] += step[2]
        elif keycode in (69, 262):    # E / right
            delta[2] -= step[2]
        elif keycode == 32:           # space -> stop
            command[:] = 0.0
            return
        command = clamp_command(cfg, command + delta)

    obs, _ = env.reset(seed=args.seed)
    env.set_command(*command)
    deterministic = not args.stochastic

    print("Interactive viewer. Controls: W/S vx, A/D vy, Q/E yaw, space stop. Close window to exit.")
    with mj_viewer.launch_passive(env.robot.model, env.robot.data, key_callback=key_callback) as viewer:
        last_print = 0.0
        while viewer.is_running():
            loop_start = time.time()
            env.set_command(*command)
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            viewer.sync()

            if loop_start - last_print > 0.1:
                speed = float(np.linalg.norm(env.robot.base_lin_vel_body[:2]))
                sys.stdout.write(
                    f"\rreward={reward:+.3f}  speed={speed:4.2f} m/s  "
                    f"cmd=[vx {command[0]:+.2f} vy {command[1]:+.2f} wz {command[2]:+.2f}]   "
                )
                sys.stdout.flush()
                last_print = loop_start

            if terminated or truncated:
                obs, _ = env.reset()
                env.set_command(*command)

            # Real-time pacing.
            elapsed = time.time() - loop_start
            time.sleep(max(0.0, env.control_dt - elapsed))
    print()


def run_headless(model: PPO, env: Go1LocomotionEnv, cfg: Config, args: argparse.Namespace) -> None:
    """Run episodes offscreen, print metrics, and optionally save a video."""
    import imageio.v2 as imageio

    deterministic = not args.stochastic
    command = clamp_command(cfg, np.array([args.vx, args.vy, args.wz], dtype=np.float64))
    frames: list[np.ndarray] = []
    returns: list[float] = []
    lengths: list[int] = []

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        env.set_command(*command)
        ep_return = 0.0
        ep_len = 0
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            ep_len += 1
            if ep == 0 and args.record:
                frames.append(env.render())
            done = terminated or truncated
        returns.append(ep_return)
        lengths.append(ep_len)
        print(f"[eval] episode {ep + 1}/{args.episodes}: return={ep_return:8.2f} length={ep_len}")

    print(f"[eval] mean return {np.mean(returns):.2f} +/- {np.std(returns):.2f} "
          f"| mean length {np.mean(lengths):.1f}")

    if args.record and frames:
        os.makedirs(os.path.dirname(os.path.abspath(args.record)), exist_ok=True)
        fps = int(round(1.0 / env.control_dt))
        imageio.mimsave(args.record, frames, fps=fps)
        print(f"[eval] saved video ({len(frames)} frames @ {fps} fps) to {args.record}")


def main() -> None:
    """Load the policy and dispatch to interactive or headless evaluation."""
    args = parse_args()
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    cfg = build_eval_config(args)
    render_mode = "rgb_array" if args.headless else None
    env = Go1LocomotionEnv(cfg, render_mode=render_mode)
    model = PPO.load(args.model, device="cpu")

    try:
        if args.headless:
            run_headless(model, env, cfg, args)
        else:
            run_interactive(model, env, cfg, args)
    finally:
        env.close()


if __name__ == "__main__":
    main()
