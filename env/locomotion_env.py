"""Gymnasium environment for Unitree Go1 velocity-tracking locomotion in MuJoCo.

The agent commands the robot toward a sampled ``(vx, vy, wz)`` velocity. Each
policy step outputs 12 desired joint offsets from the nominal stance; these pass
through an optional low-pass filter and a PD controller, and the resulting
torques are integrated over ``decimation`` MuJoCo substeps (50 Hz control on a
200 Hz sim). Observations, rewards, curriculum, domain randomization and
termination are delegated to the dedicated modules in this package.

The class implements the standard :class:`gymnasium.Env` API and is safe to run
inside :class:`stable_baselines3.common.vec_env.SubprocVecEnv`.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any
from dataclasses import replace

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from configs.default_config import Config, default_config
from controllers.actuator_model import ActuatorModel
from controllers.pd_controller import PDController
from env.curriculum import CurriculumManager
from env.gait import GaitManager
from env.observations import ObservationBuilder
from env.randomization import DomainRandomizer
from env.rewards import RewardContext, RewardManager
from env.termination import TerminationManager
from utils.math_utils import wrap_to_pi, yaw_from_quat
from utils.robot import QuadrupedModel
from utils.state import RobotState


class Go1LocomotionEnv(gym.Env):
    """Velocity-tracking locomotion environment for the Unitree Go1.

    Args:
        config: Full project configuration. Defaults to :func:`default_config`.
        render_mode: One of ``None``, ``"human"`` (interactive passive viewer)
            or ``"rgb_array"`` (offscreen frames).
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, config: Config | None = None, render_mode: str | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else default_config()
        self.render_mode = render_mode

        # --- simulation & robot ------------------------------------------
        self.robot = QuadrupedModel(self.cfg.sim.xml_path, keyframe=self.cfg.sim.keyframe)
        self.robot.model.opt.timestep = self.cfg.sim.sim_dt
        self.decimation = self.cfg.sim.decimation
        self.control_dt = self.cfg.sim.control_dt
        self.max_episode_steps = int(math.ceil(self.cfg.termination.episode_length_s / self.control_dt))
        self.num_joints = self.robot.num_joints
        self.num_feet = self.robot.num_feet
        self.default_joint_pos = self.robot.default_joint_pos.copy()

        # --- control stack -----------------------------------------------
        self.pd = PDController(self.cfg.pd.kp, self.cfg.pd.kd, self.num_joints)
        self.actuator = ActuatorModel(self.pd, self.robot.torque_limits)

        # RNG: reseeded through gym's ``reset(seed=...)`` -> ``self.np_random``.
        self._rng = np.random.default_rng()

        # --- managers -----------------------------------------------------
        self.obs_builder = ObservationBuilder(self.cfg.obs, self.num_joints, self.num_feet, self._rng)
        self.reward_manager = RewardManager(self.cfg.reward)
        self.curriculum = CurriculumManager(self.cfg.curriculum, self.cfg.command)
        self.gait_manager = GaitManager(self.control_dt)
        self.randomizer = DomainRandomizer(self.cfg.randomization, self.cfg.pd.kp, self.cfg.pd.kd)
        self.termination_manager = TerminationManager(self.cfg.termination)

        # --- spaces -------------------------------------------------------
        clip = self.cfg.action.clip_actions
        self.action_space = spaces.Box(
            low=-clip, high=clip, shape=(self.num_joints,), dtype=np.float32
        )
        obs_clip = self.cfg.obs.clip_observations
        self.observation_space = spaces.Box(
            low=-obs_clip, high=obs_clip, shape=(self.obs_builder.total_dim,), dtype=np.float32
        )

        # --- episode buffers (initialized in reset) ----------------------
        self.commands = np.zeros(3)
        self.last_action = np.zeros(self.num_joints)
        self.prev_action = np.zeros(self.num_joints)
        self.prev_prev_action = np.zeros(self.num_joints)
        self.filtered_target = self.default_joint_pos.copy()
        self._action_buffer: list[np.ndarray] = []
        self._latency_steps = 0
        self.swing_peak = np.zeros(self.num_feet)
        self._prev_contact = np.zeros(self.num_feet, dtype=bool)
        self.current_air_time = np.zeros(self.num_feet)
        self.current_contact_time = np.zeros(self.num_feet)
        self.last_air_time = np.zeros(self.num_feet)
        self.last_contact_time = np.zeros(self.num_feet)
        self._step_count = 0
        self._push_timer = 0.0
        self._episode_return = 0.0
        self._tracking_sum = 0.0
        self._heading_ref_yaw = 0.0

        # --- rendering (lazy) --------------------------------------------
        self._viewer = None
        self._renderer = None

    # ---------------------------------------------------------------------
    # Command sampling
    # ---------------------------------------------------------------------
    def _sample_command(self) -> None:
        """Sample a new velocity command honouring the curriculum."""
        if self._rng.random() < self.curriculum.standing_probability():
            self.commands = np.zeros(3)
            return
        ranges = self.curriculum.command_ranges()
        self.commands = np.array(
            [
                self._rng.uniform(*ranges["lin_vel_x"]),
                self._rng.uniform(*ranges["lin_vel_y"]),
                self._rng.uniform(*ranges["ang_vel_z"]),
            ]
        )

    # ---------------------------------------------------------------------
    # Reset
    # ---------------------------------------------------------------------
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment and return the first observation."""
        super().reset(seed=seed)
        # Route gym's seeded generator into all components that draw randomness.
        self._rng = self.np_random
        self.obs_builder.rng = self._rng

        # Domain randomization: dynamics, actuator, latency, and initial state.
        self.randomizer.randomize_dynamics(self.robot, self.actuator, self.pd, self._rng)
        self._latency_steps = self.randomizer.sample_latency_steps(self._rng)
        init = self.randomizer.sample_initial_state(self.robot, self._rng)
        self._heading_ref_yaw = yaw_from_quat(init.base_quat)

        self.robot.reset_to_keyframe()
        d = self.robot.data
        d.qpos[0:3] = init.base_pos
        d.qpos[3:7] = init.base_quat
        d.qpos[self.robot.qpos_adr] = init.joint_pos
        d.qvel[0:3] = init.base_lin_vel
        d.qvel[3:6] = init.base_ang_vel
        d.qvel[self.robot.qvel_adr] = init.joint_vel
        d.ctrl[:] = 0.0
        self.robot.forward()

        # Reset buffers.
        self.last_action[:] = 0.0
        self.prev_action[:] = 0.0
        self.prev_prev_action[:] = 0.0
        self.filtered_target = init.joint_pos.copy()
        self._action_buffer = [np.zeros(self.num_joints) for _ in range(self._latency_steps + 1)]
        in_contact, _ = self.robot.foot_contacts()
        self._prev_contact = in_contact.copy()
        self.swing_peak = self.robot.foot_heights().copy()
        self.current_air_time[:] = 0.0
        self.current_contact_time[:] = 0.0
        self.last_air_time[:] = 0.0
        self.last_contact_time[:] = 0.0
        self._step_count = 0
        self._push_timer = 0.0
        self._episode_return = 0.0
        self._tracking_sum = 0.0
        self.gait_manager.phase = 0.0

        self._ep_distance = 0.0
        self._ep_forward_vel = 0.0
        self._ep_target_vel = 0.0
        self._ep_vel_tracking_error = 0.0
        self._ep_base_height = 0.0
        self._ep_roll_sq = 0.0
        self._ep_pitch_sq = 0.0
        self._ep_air_time = 0.0
        self._ep_air_time_steps = 0
        self._ep_foot_slip = 0.0
        self._ep_energy = 0.0
        self._ep_abs_vy = 0.0
        self._ep_abs_wz = 0.0

        self._sample_command()
        self.obs_builder.reset()
        state = self._compute_state(terminated=False)
        obs = self.obs_builder.build(state)
        info = {"curriculum_level": self.curriculum.level}
        return obs, info

    # ---------------------------------------------------------------------
    # Step
    # ---------------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance one control step and return the SB3/gym 5-tuple."""
        action = np.clip(np.asarray(action, dtype=np.float64), -self.cfg.action.clip_actions,
                         self.cfg.action.clip_actions)

        # Action latency: use the action issued ``_latency_steps`` ago.
        self._action_buffer.append(action.copy())
        effective_action = self._action_buffer.pop(0)

        # Roll the action history (used by the regularization reward terms).
        self.prev_prev_action = self.prev_action.copy()
        self.prev_action = self.last_action.copy()
        self.last_action = effective_action.copy()

        # Target joint positions -> optional low-pass filter.
        target = self.default_joint_pos + self.cfg.action.action_scale * effective_action
        if self.cfg.action.use_action_filter:
            a = self.cfg.action.action_filter_alpha
            self.filtered_target = a * target + (1.0 - a) * self.filtered_target
        else:
            self.filtered_target = target

        # Integrate physics at the sim rate, holding the target fixed.
        for _ in range(self.decimation):
            q = self.robot.joint_pos
            qd = self.robot.joint_vel
            torque = self.actuator.compute_torque(self.filtered_target, q, qd)
            self.robot.data.ctrl[:] = torque
            mujoco.mj_step(self.robot.model, self.robot.data)

        self.gait_manager.update(float(np.linalg.norm(self.commands[:2])), self.cfg.reward.desired_feet_clearance)
        self._step_count += 1
        self._update_foot_state()

        state = self._compute_state(terminated=False)
        term = self.termination_manager.check(state, self._step_count, self.max_episode_steps)
        if term.terminated:
            state = replace(state, terminated=True)

        reward = self._compute_reward(state)
        self._episode_return += reward

        # Accumulate metrics
        dt = self.control_dt
        self._ep_distance += float(np.linalg.norm(self.robot.base_lin_vel_body[:2])) * dt
        self._ep_forward_vel += float(self.robot.base_lin_vel_body[0])
        self._ep_target_vel += float(self.commands[0])
        self._ep_vel_tracking_error += float(np.linalg.norm(self.commands[:2] - self.robot.base_lin_vel_body[:2]))
        self._ep_base_height += float(self.robot.base_height)
        self._ep_abs_vy += abs(float(self.robot.base_lin_vel_body[1]))
        self._ep_abs_wz += abs(float(self.robot.base_ang_vel_body[2]))
        
        gx = np.clip(self.robot.projected_gravity_b[0], -1.0, 1.0)
        gy = np.clip(self.robot.projected_gravity_b[1], -1.0, 1.0)
        self._ep_roll_sq += math.asin(gy)**2
        self._ep_pitch_sq += math.asin(-gx)**2
        
        foot_vel = self.robot.foot_linear_velocities()
        foot_xy_speed = np.linalg.norm(foot_vel[:, :2], axis=1)
        in_contact, _ = self.robot.foot_contacts()
        self._ep_foot_slip += float(np.sum(foot_xy_speed * in_contact)) * dt
        
        power = float(np.abs(self.robot.applied_torque * self.robot.joint_vel).sum())
        self._ep_energy += power * dt

        # In-episode disturbances and command resampling.
        self._maybe_push()
        self._maybe_resample_command()

        obs = self.obs_builder.build(state)

        terminated = term.terminated
        truncated = term.truncated
        info: dict[str, Any] = {
            "reward_terms": self.reward_manager.last_terms,
            "curriculum_level": self.curriculum.level,
            "command_speed": float(np.linalg.norm(self.commands[:2])),
            "base_speed": float(np.linalg.norm(self.robot.base_lin_vel_body[:2])),
            "command_vx": float(self.commands[0]),
            "command_wz": float(self.commands[2]),
            "base_vx": float(self.robot.base_lin_vel_body[0]),
            "base_vy": float(self.robot.base_lin_vel_body[1]),
            "base_wz": float(self.robot.base_ang_vel_body[2]),
            "heading": float(yaw_from_quat(self.robot.base_quat)),
            "heading_error": float(wrap_to_pi(yaw_from_quat(self.robot.base_quat) - self._heading_ref_yaw)),
            "reward_heading": float(self.reward_manager.last_terms["heading_hold"]),
            "reward_side": float(self.reward_manager.last_terms["side_velocity"]),
        }
        if truncated:
            info["TimeLimit.truncated"] = True

        if terminated or truncated:
            self._on_episode_end(info, term.reason)

        return obs, float(reward), terminated, truncated, info

    # ---------------------------------------------------------------------
    # Internals
    # ---------------------------------------------------------------------
    def _update_foot_state(self) -> None:
        """Update per-foot air/contact timers and swing-peak heights."""
        in_contact, _ = self.robot.foot_contacts()
        heights = self.robot.foot_heights()
        dt = self.control_dt

        for i in range(self.num_feet):
            if in_contact[i]:
                if not self._prev_contact[i]:  # just landed
                    self.last_air_time[i] = self.current_air_time[i]
                    self.current_air_time[i] = 0.0
                    self._ep_air_time += float(self.last_air_time[i])
                    self._ep_air_time_steps += 1
                self.current_contact_time[i] += dt
            else:
                if self._prev_contact[i]:  # just took off
                    self.last_contact_time[i] = self.current_contact_time[i]
                    self.current_contact_time[i] = 0.0
                self.current_air_time[i] += dt

        # Swing peak: reset on contact, otherwise track the maximum foot height.
        self.swing_peak = self.swing_peak * (~in_contact)
        self.swing_peak = np.maximum(self.swing_peak, heights)
        self._prev_contact = in_contact.copy()

    def _compute_state(self, terminated: bool) -> RobotState:
        """Assemble the :class:`RobotState`."""
        foot_vel = self.robot.foot_linear_velocities()
        return RobotState(
            dt=self.control_dt,
            command=self.commands.copy(),
            base_lin_vel_b=self.robot.base_lin_vel_body,
            base_ang_vel_b=self.robot.base_ang_vel_body,
            projected_gravity_b=self.robot.projected_gravity_b,
            base_quat=self.robot.base_quat,
            heading_error=float(wrap_to_pi(yaw_from_quat(self.robot.base_quat) - self._heading_ref_yaw)),
            base_height=self.robot.base_height,
            joint_pos=self.robot.joint_pos,
            default_joint_pos=self.default_joint_pos,
            joint_vel=self.robot.joint_vel,
            joint_acc=self.robot.data.qacc[self.robot.qvel_adr].copy(),
            applied_torque=self.robot.applied_torque,
            joint_limits=self.robot.joint_limits,
            action=self.last_action.copy(),
            prev_action=self.prev_action.copy(),
            prev_prev_action=self.prev_prev_action.copy(),
            foot_contacts=self._prev_contact.copy(),
            foot_heights=self.robot.foot_heights(),
            foot_xy_speed=np.linalg.norm(foot_vel[:, :2], axis=1),
            foot_pos_w=self.robot.foot_positions(),
            hip_pos_w=self.robot.data.xpos[self.robot.hip_body_ids].copy(),
            swing_peak=self.swing_peak.copy(),
            undesired_contacts=float(self.robot.undesired_floor_contact_count()),
            trunk_contact=self.robot.bodies_in_contact_with_floor(self.robot.termination_body_ids),
            state_valid=self.robot.state_is_valid(),
            terminated=terminated,
            expected_contact=self.gait_manager.expected_contact,
            swing_progress=self.gait_manager.swing_progress,
            stance_progress=self.gait_manager.stance_progress,
            desired_swing_height=self.gait_manager.desired_swing_height,
            phase_obs=self.gait_manager.phase_obs,
        )

    def _compute_reward(self, state: RobotState) -> float:
        """Evaluate all reward terms using the :class:`RobotState`.

        ``RobotState`` and ``RewardContext`` have drifted apart: the state
        carries extra gait fields the reward terms don't consume, while the
        reward terms need per-foot air/contact timers that the env tracks
        separately. So instead of blindly unpacking ``state.__dict__`` (which
        raises on the first mismatched field), build the context from exactly
        the fields ``RewardContext`` declares, then supply the env-tracked
        timers and map the gait-contact field to its reward-side name.
        """
        ctx_fields = {f.name for f in dataclasses.fields(RewardContext) if f.init}
        kwargs = {k: v for k, v in state.__dict__.items() if k in ctx_fields}
        kwargs.update(
            current_air_time=self.current_air_time,
            current_contact_time=self.current_contact_time,
            last_air_time=self.last_air_time,
            last_contact_time=self.last_contact_time,
            desired_contact_states=state.expected_contact,
            heading_ref_yaw=self._heading_ref_yaw,
        )
        reward_ctx = RewardContext(cfg=self.cfg.reward, **kwargs)
        reward = self.reward_manager.compute(reward_ctx)
        # Accumulate normalized tracking for the performance curriculum.
        weight = self.cfg.reward.track_lin_vel_xy
        if weight != 0.0:
            raw_track = self.reward_manager.last_terms["track_lin_vel_xy"] / (weight * self.control_dt)
            self._tracking_sum += raw_track
        return reward

    def _maybe_push(self) -> None:
        self._push_timer += self.control_dt
        interval = self.cfg.randomization.push_interval_s
        if interval > 0.0 and self._push_timer >= interval:
            self.randomizer.apply_push(self.robot, self._rng, self.curriculum.push_scale())
            # Randomize the next interval a little to avoid periodicity.
            self._push_timer = -self._rng.uniform(0.0, interval * 0.25)

    def _maybe_resample_command(self) -> None:
        period = self.cfg.command.resampling_time_s
        if period <= 0.0:
            return
        steps = max(1, int(round(period / self.control_dt)))
        if self._step_count % steps == 0:
            self._sample_command()

    def _on_episode_end(self, info: dict[str, Any], reason: str) -> None:
        """Finalize episode statistics and advance the performance curriculum."""
        length = max(1, self._step_count)
        mean_tracking = self._tracking_sum / length
        self.curriculum.update_from_performance(mean_tracking, self._step_count, self.max_episode_steps)
        info["episode_reason"] = reason
        info["episode_mean_tracking"] = mean_tracking
        info["episode_length"] = self._step_count
        info["episode_return"] = self._episode_return

        info["metrics"] = {
            "Reward": float(self._episode_return),
            "Episode Length": float(self._step_count),
            "Distance Traveled": self._ep_distance,
            "Average Forward Velocity": self._ep_forward_vel / length,
            "Target Velocity": self._ep_target_vel / length,
            "Velocity Tracking Error": self._ep_vel_tracking_error / length,
            "Success Rate": 1.0 if reason == "timeout" else 0.0,
            "Number of Falls": 1.0 if reason == "base_contact" else 0.0,
            "Mean Base Height": self._ep_base_height / length,
            "Roll RMS": math.sqrt(self._ep_roll_sq / length),
            "Pitch RMS": math.sqrt(self._ep_pitch_sq / length),
            "Mean Abs Lateral Velocity": self._ep_abs_vy / length,
            "Mean Abs Yaw Rate": self._ep_abs_wz / length,
            "Feet Air Time": self._ep_air_time / max(1, self._ep_air_time_steps),
            "Foot Slip Distance": self._ep_foot_slip,
            "Energy Consumption": self._ep_energy,
            "Cost of Transport": self._ep_energy / (12.0 * 9.81 * max(self._ep_distance, 1e-3)),
        }

    # ---------------------------------------------------------------------
    # Curriculum control (for the schedule-mode training callback)
    # ---------------------------------------------------------------------
    def set_curriculum_level(self, level: float) -> None:
        """Set the curriculum level externally (``mode="schedule"``)."""
        self.curriculum.set_level(level)

    def get_curriculum_level(self) -> float:
        return self.curriculum.level

    def set_command(self, vx: float, vy: float, wz: float) -> None:
        """Override the current velocity command (used during evaluation)."""
        self.commands = np.array([vx, vy, wz], dtype=np.float64)

    # ---------------------------------------------------------------------
    # Rendering
    # ---------------------------------------------------------------------
    def render(self) -> np.ndarray | None:
        """Render according to ``render_mode`` (``"human"`` or ``"rgb_array"``)."""
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.robot.model, height=480, width=640)
            self._renderer.update_scene(self.robot.data, camera="tracking")
            return self._renderer.render()
        if self.render_mode == "human":
            from mujoco import viewer as mj_viewer  # local alias avoids shadowing `mujoco`

            if self._viewer is None:
                self._viewer = mj_viewer.launch_passive(self.robot.model, self.robot.data)
            self._viewer.sync()
            return None
        return None

    def close(self) -> None:
        """Release rendering resources."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
