"""Domain randomization for sim-to-real robustness.

At each reset the randomizer perturbs (all optional, toggled from config):

* ground/foot friction,
* trunk payload and overall link masses/inertias,
* per-joint PD gains, motor strength, joint friction and armature,
* the initial base pose/velocity and joint state, and
* the action latency (number of control steps the policy output is delayed).

During an episode it also applies random base-velocity *pushes* at intervals.
Observation (sensor) noise is applied separately inside
:class:`~env.observations.ObservationBuilder`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from configs.default_config import RandomizationConfig
from controllers.actuator_model import ActuatorModel
from controllers.pd_controller import PDController
from utils.robot import QuadrupedModel


@dataclass
class InitialState:
    """A sampled reset state for the robot's free joint and actuated joints."""

    base_pos: np.ndarray        # (3,)
    base_quat: np.ndarray       # (4,) w,x,y,z
    base_lin_vel: np.ndarray    # (3,) world frame
    base_ang_vel: np.ndarray    # (3,) world frame
    joint_pos: np.ndarray       # (12,)
    joint_vel: np.ndarray       # (12,)


def _uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    return rng.uniform(low, high, size=size)


class DomainRandomizer:
    """Applies domain randomization to a single environment instance.

    Args:
        cfg: Randomization configuration.
        base_kp: Nominal proportional gain (scalar) to scale from.
        base_kd: Nominal derivative gain (scalar) to scale from.
    """

    def __init__(self, cfg: RandomizationConfig, base_kp: float, base_kd: float) -> None:
        self.cfg = cfg
        self.base_kp = base_kp
        self.base_kd = base_kd

    # -- reset-time randomization -----------------------------------------
    def randomize_dynamics(
        self,
        robot: QuadrupedModel,
        actuator: ActuatorModel,
        pd: PDController,
        rng: np.random.Generator,
    ) -> None:
        """Restore nominal dynamics, then apply fresh per-episode perturbations."""
        robot.restore_nominal_dynamics()
        actuator.reset()
        pd.set_gains(kp=self.base_kp, kd=self.base_kd)
        if not self.cfg.enabled:
            return

        m = robot.model
        n_joints = robot.num_joints

        if self.cfg.randomize_friction:
            scale = rng.uniform(*self.cfg.friction_range)
            # Scale the tangential friction of foot geoms and the floor.
            for gid in robot.foot_geom_ids:
                m.geom_friction[gid, 0] = robot.nominal.geom_friction[gid, 0] * scale
            m.geom_friction[robot.floor_geom_id, 0] = (
                robot.nominal.geom_friction[robot.floor_geom_id, 0] * scale
            )

        if self.cfg.randomize_all_mass:
            scale = rng.uniform(*self.cfg.mass_scale_range)
            m.body_mass[:] = robot.nominal.body_mass * scale
            m.body_inertia[:] = robot.nominal.body_inertia * scale

        if self.cfg.randomize_base_mass:
            added = rng.uniform(*self.cfg.added_mass_range)
            m.body_mass[robot.trunk_body_id] = max(0.1, m.body_mass[robot.trunk_body_id] + added)

        if self.cfg.randomize_joint_properties:
            fscale = _uniform(rng, *self.cfg.joint_friction_scale_range, n_joints)
            ascale = _uniform(rng, *self.cfg.joint_armature_scale_range, n_joints)
            m.dof_frictionloss[robot.qvel_adr] = robot.nominal.dof_frictionloss[robot.qvel_adr] * fscale
            m.dof_armature[robot.qvel_adr] = robot.nominal.dof_armature[robot.qvel_adr] * ascale

        if self.cfg.randomize_pd_gains:
            kp = self.base_kp * _uniform(rng, *self.cfg.kp_scale_range, n_joints)
            kd = self.base_kd * _uniform(rng, *self.cfg.kd_scale_range, n_joints)
            pd.set_gains(kp=kp, kd=kd)

        if self.cfg.randomize_motor_strength:
            strength = _uniform(rng, *self.cfg.motor_strength_range, n_joints)
            actuator.set_motor_strength(strength)

    def sample_latency_steps(self, rng: np.random.Generator) -> int:
        """Sample the action latency (in control steps) for the next episode."""
        if not (self.cfg.enabled and self.cfg.randomize_latency):
            return 0
        return int(rng.integers(0, self.cfg.max_action_latency_steps + 1))

    def sample_initial_state(self, robot: QuadrupedModel, rng: np.random.Generator) -> InitialState:
        """Sample a randomized reset state around the nominal standing pose."""
        cfg = self.cfg
        default_q = robot.default_joint_pos.copy()
        base_pos = np.array([0.0, 0.0, robot.default_base_height])
        joint_vel = np.zeros(robot.num_joints)
        base_lin_vel = np.zeros(3)
        base_ang_vel = np.zeros(3)
        yaw = 0.0

        if cfg.enabled:
            base_pos[2] += cfg.reset_base_height_offset
            default_q = default_q + _uniform(
                rng, -cfg.reset_joint_pos_noise, cfg.reset_joint_pos_noise, robot.num_joints
            )
            joint_vel = _uniform(
                rng, -cfg.reset_joint_vel_noise, cfg.reset_joint_vel_noise, robot.num_joints
            )
            base_lin_vel = _uniform(
                rng, -cfg.reset_base_lin_vel_noise, cfg.reset_base_lin_vel_noise, 3
            )
            base_ang_vel = _uniform(
                rng, -cfg.reset_base_ang_vel_noise, cfg.reset_base_ang_vel_noise, 3
            )
            yaw = float(rng.uniform(-cfg.reset_yaw_noise, cfg.reset_yaw_noise))
        else:
            base_pos[2] += 0.02  # small drop so the feet settle cleanly

        # Clamp joints to their hard limits after adding noise.
        default_q = np.clip(default_q, robot.joint_limits[:, 0], robot.joint_limits[:, 1])
        base_quat = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])
        return InitialState(base_pos, base_quat, base_lin_vel, base_ang_vel, default_q, joint_vel)

    # -- in-episode disturbances ------------------------------------------
    def apply_push(self, robot: QuadrupedModel, rng: np.random.Generator, scale: float) -> None:
        """Add a random horizontal/yaw velocity impulse to the base.

        Args:
            robot: The robot whose base velocity is perturbed.
            rng: Random generator.
            scale: Curriculum scale in ``[0, 1]`` applied to the push magnitude.
        """
        if not (self.cfg.enabled and self.cfg.push_robot):
            return
        vxy = self.cfg.push_velocity_xy * scale
        vyaw = self.cfg.push_velocity_yaw * scale
        robot.data.qvel[0] += rng.uniform(-vxy, vxy)
        robot.data.qvel[1] += rng.uniform(-vxy, vxy)
        robot.data.qvel[5] += rng.uniform(-vyaw, vyaw)
