"""Point-navigation environment: drive the Go1 to a world-frame target.

This subclasses :class:`~env.locomotion_env.Go1LocomotionEnv` and changes only
where the velocity command comes from. Instead of sampling ``(vx, vy, wz)``
from the curriculum, a :class:`~env.goal.GoalManager` samples a target point
and a tracking law turns the remaining displacement into a command the walking
policy already knows how to follow.

Two ways to use it:

**Stage 1 - frozen walking policy (no retraining).**
``append_goal_obs=False``, ``command_mode="tracking"``. The observation vector
is byte-for-byte identical to the locomotion env, so an existing checkpoint
loads and runs unchanged. The tracking law does the navigating. Start here: it
usually works well enough to be the final answer on flat ground.

**Stage 2 - goal-conditioned fine-tune.**
``append_goal_obs=True``. Four extra numbers per observation frame tell the
policy where the goal is, and goal-specific reward terms are added on top of
the locomotion rewards. The tracking-law command is still supplied, so every
gait reward keeps working and the policy learns a *correction* to the naive
command rather than relearning to walk. This buys precise stopping, tighter
turns and better behaviour near the goal.

The observation-dimension change between stages means a Stage 1 checkpoint
cannot be loaded directly into a Stage 2 policy; see ``expand_policy_obs`` in
``utils/nav_transfer.py`` for the weight-surgery warm start.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import mujoco
import numpy as np

from configs.default_config import Config
from env.arena import (
    GOAL_COLOR_PENDING,
    GOAL_COLOR_REACHED,
    GOAL_MARKER_SITES,
    Arena,
    ArenaConfig,
    build_scene_xml,
)
from env.goal import GoalConfig, GoalManager
from env.locomotion_env import Go1LocomotionEnv
from env.observations import ObservationBuilder
from utils.math_utils import wrap_to_pi, yaw_from_quat
from utils.state import RobotState


class NavObservationBuilder(ObservationBuilder):
    """Observation builder that appends a goal block to every frame.

    The env writes the current goal observation into :attr:`goal_obs` before
    calling :meth:`build`; keeping it here (rather than on ``RobotState``)
    avoids touching the frozen state dataclass shared with the reward terms.
    """

    def __init__(self, *args: Any, goal_dim: int = 4, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.goal_dim = goal_dim
        self.goal_obs = np.zeros(goal_dim, dtype=np.float64)
        # Re-derive the dimensions now that each frame carries the goal block.
        self.single_dim += goal_dim
        self.total_dim = self.single_dim * self.cfg.history_length
        self._history = np.zeros((self.cfg.history_length, self.single_dim), dtype=np.float32)

    def _compute_single(self, state: RobotState) -> np.ndarray:
        base = super()._compute_single(state)
        goal = np.asarray(self.goal_obs, dtype=np.float32)
        single = np.concatenate([base, goal])
        return np.clip(single, -self.cfg.clip_observations, self.cfg.clip_observations)


class Go1NavigationEnv(Go1LocomotionEnv):
    """Go1 environment whose task is reaching a point, not tracking a velocity.

    Args:
        config: Full project configuration.
        goal_config: Goal sampling / tracking / reward settings.
        render_mode: ``None``, ``"human"`` or ``"rgb_array"``.
        append_goal_obs: Append the 4-D goal block to each observation frame.
            Leave ``False`` to stay compatible with a walking-only checkpoint.
        command_mode: ``"tracking"`` feeds the analytic command into the
            command slot; ``"zero"`` blanks it so the policy must navigate from
            the goal observation alone (requires ``append_goal_obs=True``).
        add_goal_rewards: Add the goal reward terms on top of the locomotion
            reward. Turn off when merely evaluating a walking policy.
        goal_marker: Draw a marker at the current goal. Independent of the
            arena, so it also works on the stock infinite plane. Sites are
            collision-free, so this never affects the physics - but it does mean
            regenerating the scene MJCF, so leave it off for headless training.
    """

    def __init__(
        self,
        config: Config | None = None,
        goal_config: GoalConfig | None = None,
        arena_config: ArenaConfig | None = None,
        render_mode: str | None = None,
        *,
        append_goal_obs: bool = False,
        command_mode: str = "tracking",
        add_goal_rewards: bool = True,
        goal_marker: bool = True,
    ) -> None:
        if command_mode not in ("tracking", "zero"):
            raise ValueError(f"command_mode must be 'tracking' or 'zero', got {command_mode!r}")
        if command_mode == "zero" and not append_goal_obs:
            raise ValueError("command_mode='zero' requires append_goal_obs=True")

        self.goal_cfg = goal_config if goal_config is not None else GoalConfig()
        self.append_goal_obs = append_goal_obs
        self.command_mode = command_mode
        self.add_goal_rewards = add_goal_rewards

        # A bounded arena replaces the infinite ground plane. The scene MJCF is
        # regenerated with walls and a goal marker, so the config is copied
        # rather than mutated in place - a caller's Config is not ours to edit.
        self.arena_cfg = arena_config
        self.arena: Arena | None = None
        # The marker is honoured with or without an arena; ArenaConfig can still
        # veto it via ``show_goal_marker`` for backwards compatibility.
        want_marker = goal_marker and (arena_config is None or arena_config.show_goal_marker)

        if arena_config is not None or want_marker:
            from configs.default_config import default_config

            config = copy.deepcopy(config) if config is not None else default_config()
            config.sim.xml_path = build_scene_xml(
                config.sim.xml_path,
                arena_config,
                goal_marker=want_marker,
                tolerance_radius=self.goal_cfg.position_tolerance,
            )
        if arena_config is not None:
            self.arena = Arena(arena_config)

        super().__init__(config=config, render_mode=render_mode)

        # Each flag part sits at a fixed offset from the flag's base (the banner
        # hangs to one side, the pole rises above it), so the authored offsets
        # are cached and re-applied rather than collapsed onto the goal point.
        self._goal_site_ids: list[int] = []
        self._goal_site_offsets: list[np.ndarray] = []
        self._banner_site_id = -1
        self._reached_flash = 0
        if want_marker:
            model = self.robot.model
            for name in GOAL_MARKER_SITES:
                site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
                if site_id < 0:
                    continue
                self._goal_site_ids.append(site_id)
                self._goal_site_offsets.append(model.site_pos[site_id].copy())
                if name == "goal_banner":
                    self._banner_site_id = site_id

        # Swap in the goal-aware observation builder and resize the space.
        if append_goal_obs:
            from gymnasium import spaces

            self.obs_builder = NavObservationBuilder(
                self.cfg.obs, self.num_joints, self.num_feet, self._rng
            )
            obs_clip = self.cfg.obs.clip_observations
            self.observation_space = spaces.Box(
                low=-obs_clip,
                high=obs_clip,
                shape=(self.obs_builder.total_dim,),
                dtype=np.float32,
            )

        self.goal = GoalManager(self.goal_cfg)
        self._dist_before = 0.0
        self._goal_reward_terms: dict[str, float] = {}
        self._ep_goal_reward = 0.0
        self._ep_path_length = 0.0
        self._ep_initial_distance = 0.0

    # -----------------------------------------------------------------
    # Pose helpers
    # -----------------------------------------------------------------
    @property
    def base_xy(self) -> np.ndarray:
        """World-frame planar position of the trunk."""
        return self.robot.base_pos[:2].copy()

    @property
    def yaw(self) -> float:
        """World-frame yaw of the trunk, in radians."""
        return float(yaw_from_quat(self.robot.base_quat))

    @property
    def planar_speed(self) -> float:
        """Magnitude of the planar base velocity in the body frame."""
        return float(np.linalg.norm(self.robot.base_lin_vel_body[:2]))

    # -----------------------------------------------------------------
    # Command generation
    # -----------------------------------------------------------------
    def _sample_command(self) -> None:
        """Override: navigation commands come from the goal, never from sampling.

        The base-class ``reset`` calls this before ``self.goal`` exists on the
        very first construction path, so it degrades to a zero command and the
        real one is installed by :meth:`_refresh_goal`.
        """
        self.commands = np.zeros(3)

    def _maybe_resample_command(self) -> None:
        """Override the base hook: refresh goal geometry instead of resampling.

        The base class calls this once per control step, immediately before the
        observation is built, which is exactly where the goal block needs to be
        up to date.
        """
        self._refresh_goal()

    def _sample_goal(self) -> None:
        """Place a new goal, inside the arena when one is configured."""
        if self.arena is not None:
            self.goal.goal_w = self.arena.sample_goal(
                self._rng, self.base_xy, self.curriculum.level
            )
            self.goal._inside_steps = 0
            self.goal.arrived_this_step = False
        else:
            self.goal.sample(self.base_xy, self.yaw, self._rng, self.curriculum.level)

    def _update_goal_marker(self) -> None:
        """Move the flag to the current target and recolour it on success.

        Both ``model.site_pos`` and ``data.site_xpos`` are written. The model
        field is the authoritative definition that survives the next forward
        kinematics pass; the data field is what the renderer actually draws, and
        it is otherwise only refreshed by the *next* physics step. Writing only
        the model would leave the flag a frame stale after every ``set_goal``,
        and parked at the world origin for the whole first frame after a reset.

        The two are equal here because every flag site hangs off ``worldbody``,
        whose frame is the identity - so no rotation is needed and no kinematics
        recompute has to be paid for.
        """
        if not self._goal_site_ids:
            return
        model, data = self.robot.model, self.robot.data
        for site_id, offset in zip(self._goal_site_ids, self._goal_site_offsets):
            x = self.goal.goal_w[0] + offset[0]
            y = self.goal.goal_w[1] + offset[1]
            model.site_pos[site_id, 0] = x
            model.site_pos[site_id, 1] = y
            data.site_xpos[site_id, 0] = x
            data.site_xpos[site_id, 1] = y
            data.site_xpos[site_id, 2] = offset[2]
        if self._banner_site_id >= 0:
            # Hold the green for ~1 s. Without the latch a multi-waypoint run
            # would resample the goal on the same step it was reached and the
            # success colour would never actually be drawn.
            if self.goal.arrived:
                self._reached_flash = int(round(1.0 / self.control_dt))
            colour = GOAL_COLOR_REACHED if self._reached_flash > 0 else GOAL_COLOR_PENDING
            self._reached_flash = max(0, self._reached_flash - 1)
            model.site_rgba[self._banner_site_id] = colour

    def _refresh_goal(self) -> None:
        """Recompute goal geometry, the velocity command, and the goal obs."""
        self.goal.update(self.base_xy, self.yaw, self.planar_speed)

        if self.goal.arrived_this_step and self.goal_cfg.resample_on_arrival:
            self._reached_flash = int(round(1.0 / self.control_dt))
            self._sample_goal()
            self.goal.update(self.base_xy, self.yaw, self.planar_speed)

        self._update_goal_marker()

        if self.command_mode == "tracking":
            command = self.goal.velocity_command()
            # Aim the env's heading reference at the goal. The observation
            # carries sin/cos of (yaw - heading_ref_yaw), so this turns an
            # otherwise uninformative "drift from spawn yaw" channel into a
            # direct "where is the target" signal, at no cost to the frozen
            # policy: during training that channel already took every value in
            # [-pi, pi] whenever a yaw command was active.
            self._heading_ref_yaw = float(
                wrap_to_pi(self.yaw + self.goal.state.heading_error)
            )
            # Below the lock angle, hand steering to the gait's heading-hold
            # behaviour rather than fighting it with a yaw-rate command.
            if (
                self.goal_cfg.heading_lock
                and abs(self.goal.state.heading_error) < self.goal_cfg.heading_lock_angle
            ):
                command[2] = 0.0
            self.commands = command
        else:
            self.commands = np.zeros(3)

        if self.append_goal_obs:
            time_left = 1.0 - self._step_count / max(1, self.max_episode_steps)
            self.obs_builder.goal_obs = self.goal.observation(time_left)

    # -----------------------------------------------------------------
    # Reset
    # -----------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the robot, sample a goal, and return the first observation.

        Args:
            seed: Gymnasium seed.
            options: Optional dict; pass ``{"goal": (x, y)}`` to place the goal
                explicitly instead of sampling it (used by evaluation scripts).
        """
        obs, info = super().reset(seed=seed, options=options)

        self._place_spawn(options)
        self.goal.num_reached = 0
        self._sample_goal()
        self.goal.update(self.base_xy, self.yaw, self.planar_speed)
        if options is not None and "goal" in options:
            self.goal.goal_w = np.asarray(options["goal"], dtype=np.float64)[:2]
            self.goal.update(self.base_xy, self.yaw, self.planar_speed)

        self._dist_before = self.goal.state.distance
        self._ep_initial_distance = self.goal.state.distance
        self._ep_goal_reward = 0.0
        self._ep_path_length = 0.0
        self._goal_reward_terms = {}

        self._refresh_goal()
        # Rebuild the first observation now that the goal block is populated.
        state = self._compute_state(terminated=False)
        self.obs_builder.reset()
        obs = self.obs_builder.build(state)

        info["goal"] = self.goal.goal_w.copy()
        info["goal_distance"] = self.goal.state.distance
        if self.arena is not None:
            info["arena_size"] = (self.arena_cfg.size_x, self.arena_cfg.size_y)
        return obs, info

    def _place_spawn(self, options: dict[str, Any] | None) -> None:
        """Teleport the robot to a random point inside the arena.

        The base env always spawns at the keyframe origin, which would make the
        robot learn the arena's geometry relative to one fixed corner. Only the
        planar position and yaw are touched; joint angles, height and the
        randomizer's velocity perturbations are left exactly as sampled.
        """
        if self.arena is None or not self.arena_cfg.randomize_spawn:
            return
        if options is not None and "spawn" in options:
            xy = np.asarray(options["spawn"], dtype=np.float64)[:2]
        else:
            xy = self.arena.sample_point(self._rng, self.arena_cfg.spawn_margin)

        data = self.robot.data
        data.qpos[0:2] = xy
        if self.arena_cfg.randomize_spawn_yaw:
            yaw = float(self._rng.uniform(-math.pi, math.pi))
            data.qpos[3:7] = np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])
            # Keep the heading reference consistent with the new spawn yaw;
            # the base env set it from the pre-teleport pose.
            self._heading_ref_yaw = yaw
        self.robot.forward()

    # -----------------------------------------------------------------
    # Reward
    # -----------------------------------------------------------------
    def _compute_reward(self, state: RobotState) -> float:
        """Locomotion reward plus the navigation terms.

        Progress is measured against the distance recorded before this step's
        physics, using the freshly integrated pose, so it is exact rather than
        lagged by a control step.
        """
        reward = super()._compute_reward(state)
        if not self.add_goal_rewards:
            self._dist_before = self._current_distance()
            return reward

        cfg = self.goal_cfg
        dt = self.control_dt
        distance = self._current_distance()
        heading_error = self._current_heading_error()
        terms: dict[str, float] = {}

        # Closing speed toward the goal, in m/s, clipped so a single lucky
        # physics blowup cannot dominate the return.
        closing = float(np.clip((self._dist_before - distance) / dt, -cfg.max_speed * 2, cfg.max_speed * 2))
        terms["goal_progress"] = cfg.goal_progress * closing * dt

        # Face the goal, but only while there is still meaningful distance to
        # cover - heading is ill-defined once you are standing on the target.
        if distance > cfg.position_tolerance:
            align = math.exp(-(heading_error ** 2) / cfg.heading_sigma)
            terms["goal_heading"] = cfg.goal_heading * align * dt
            terms["goal_stop"] = 0.0
            terms["goal_time_penalty"] = cfg.goal_time_penalty * dt
        else:
            terms["goal_heading"] = 0.0
            # Inside the tolerance, reward standing still: this is what turns a
            # drive-through into an actual arrival.
            terms["goal_stop"] = cfg.goal_stop * math.exp(-self.planar_speed / 0.2) * dt
            terms["goal_time_penalty"] = 0.0

        terms["goal_reached"] = cfg.goal_reached if self.goal.arrived_this_step else 0.0

        goal_reward = float(sum(terms.values()))
        self._goal_reward_terms = terms
        self._ep_goal_reward += goal_reward
        self._dist_before = distance
        return reward + goal_reward

    def _current_distance(self) -> float:
        return float(np.linalg.norm(self.goal.goal_w - self.base_xy))

    def _current_heading_error(self) -> float:
        from env.goal import compute_goal_state

        return compute_goal_state(self.goal.goal_w, self.base_xy, self.yaw).heading_error

    # -----------------------------------------------------------------
    # Step
    # -----------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one control step, ending the episode on arrival if configured."""
        prev_xy = self.base_xy
        obs, reward, terminated, truncated, info = super().step(action)

        self._ep_path_length += float(np.linalg.norm(self.base_xy - prev_xy))

        info["goal"] = self.goal.goal_w.copy()
        info["goal_distance"] = self.goal.state.distance
        info["goals_reached"] = self.goal.num_reached
        info["reward_terms"] = {**info.get("reward_terms", {}), **self._goal_reward_terms}

        # Leaving the arena is a failure, not a timeout: with walls enabled it
        # means the robot climbed or tunnelled out, which should not be
        # bootstrapped as if the episode simply ran out of time.
        if (
            self.arena is not None
            and self.arena_cfg.terminate_out_of_bounds
            and self.arena.out_of_bounds(self.base_xy)
            and not terminated
        ):
            terminated = True
            info["episode_reason"] = "out_of_bounds"
            if "metrics" not in info:
                self._on_episode_end(info, "out_of_bounds")

        # Single-goal episodes end the moment the target is held.
        if self.goal.arrived and not self.goal_cfg.resample_on_arrival and not terminated:
            truncated = True
            info["TimeLimit.truncated"] = True
            if "metrics" not in info:
                self._on_episode_end(info, "goal_reached")

        if terminated or truncated:
            self._add_nav_metrics(info)

        return obs, reward, terminated, truncated, info

    def _add_nav_metrics(self, info: dict[str, Any]) -> None:
        """Attach navigation-specific episode metrics for the TB callback."""
        metrics = info.setdefault("metrics", {})
        final_distance = self._current_distance()
        initial = max(self._ep_initial_distance, 1e-3)
        metrics.update(
            {
                "Goals Reached": float(self.goal.num_reached),
                "Final Goal Distance": final_distance,
                "Goal Success Rate": 1.0 if self.goal.num_reached > 0 else 0.0,
                # 1.0 = walked a perfectly straight line to the target.
                "Path Efficiency": initial / max(self._ep_path_length, 1e-3)
                if self.goal.num_reached > 0
                else 0.0,
                "Goal Reward": self._ep_goal_reward,
            }
        )
        if self.arena is not None:
            metrics["Wall Clearance"] = self.arena.distance_to_wall(self.base_xy)

    # -----------------------------------------------------------------
    # External control
    # -----------------------------------------------------------------
    def set_goal(self, x: float, y: float) -> None:
        """Place the goal at a world-frame point (used by evaluation scripts).

        With an arena configured the point is clamped inside the boundary and,
        in grid mode, snapped to the nearest cell centre.
        """
        target = np.array([x, y], dtype=np.float64)
        if self.arena is not None:
            target = self.arena.snap(self.arena.clamp(target, self.arena_cfg.goal_margin))
        self.goal.goal_w = target
        self.goal._inside_steps = 0
        self._refresh_goal()
        self._dist_before = self.goal.state.distance
        self._ep_initial_distance = self.goal.state.distance
