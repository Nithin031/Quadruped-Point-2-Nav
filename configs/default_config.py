"""Typed configuration for the Go1 MuJoCo locomotion framework.

Every tunable quantity in the project lives in one of the dataclasses below and
is reachable from the top-level :class:`Config`. Defaults reproduce the
behaviour, reward shaping, command ranges, curriculum and PPO settings of the
reference Isaac Lab task, ported to run natively in MuJoCo.

The config can be overridden from a YAML file with :func:`load_config`; see
``configs/go1_flat.yaml`` for the schema (any subset of fields may be given).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any

# Absolute path to the packaged Go1 MJCF scene, resolved relative to this file
# so the project runs from any working directory.
_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROBOT_XML = os.path.join(_PKG_ROOT, "robots", "go1.xml")


@dataclass
class SimConfig:
    """Physics stepping and control timing."""

    xml_path: str = DEFAULT_ROBOT_XML
    sim_dt: float = 1.0 / 200.0          # MuJoCo integration step (200 Hz)
    decimation: int = 4                  # control steps per policy step -> 50 Hz
    keyframe: str = "home"

    @property
    def control_dt(self) -> float:
        """Duration of one policy step in seconds."""
        return self.sim_dt * self.decimation


@dataclass
class PDConfig:
    """Joint-space PD gains applied in Python before torques hit MuJoCo."""

    kp: float = 26.0                     # proportional gain [Nm/rad]
    kd: float = 2.30                     # derivative gain [Nm*s/rad]


@dataclass
class ActionConfig:
    """How raw policy outputs become joint-position targets."""

    action_scale: float = 0.5            # target = default + action_scale * action
    clip_actions: float = 3.0            # policy output clipped to +/- this
    use_action_filter: bool = True       # first-order low-pass on the target
    action_filter_alpha: float = 0.8     # filtered = a*new + (1-a)*prev


@dataclass
class ObservationConfig:
    """Observation assembly, per-group scaling and history length."""

    history_length: int = 5
    include_foot_contacts: bool = True
    clip_observations: float = 100.0

    # Per-group scales keep raw magnitudes O(1) for the network.
    lin_vel_scale: float = 2.0
    ang_vel_scale: float = 0.25
    joint_pos_scale: float = 1.0
    joint_vel_scale: float = 0.05
    command_scale: tuple[float, float, float] = (2.0, 2.0, 0.25)

    # Additive Gaussian sensor noise (std, in *scaled* observation units).
    add_noise: bool = True
    noise_lin_vel: float = 0.1
    noise_ang_vel: float = 0.05
    noise_gravity: float = 0.02
    noise_joint_pos: float = 0.01
    noise_joint_vel: float = 0.75


@dataclass
class CommandConfig:
    """Velocity command sampling ranges (metres/sec and rad/sec)."""

    lin_vel_x: tuple[float, float] = (-0.5, 0.5)
    lin_vel_y: tuple[float, float] = (-0.25, 0.25)
    ang_vel_z: tuple[float, float] = (-0.5, 0.5)
    # Probability that a freshly sampled command is exactly zero (stand still).
    standing_probability: float = 0.1
    # Resample the command mid-episode after this many seconds (0 disables).
    resampling_time_s: float = 6.0
    # A command with norm below this is treated as "stand still".
    zero_command_threshold: float = 0.05


@dataclass
class RewardConfig:
    """Weights for every reward term (per-second; scaled by control_dt).

    Positive weights reward desirable behaviour, negative weights penalize.
    A weight of exactly 0 disables the term (and skips its computation cost is
    negligible, so terms are always evaluated for logging).
    """

    # Task tracking
    track_lin_vel_xy: float = 5.0
    track_ang_vel_z: float = 1.0
    yaw_hold: float = -2.0
    heading_hold: float = 0.1
    side_velocity: float = 1.0
    # Redundant with track_lin_vel_xy; a high value rewards lunging low to cover
    # ground (the crouch-walk cheat). Kept small so tracking alone sets the pace.
    forward_progress: float = 0.5
    # Base regularization
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.25
    flat_orientation: float = -5.0
    base_height: float = 1.0
    # Joint regularization
    joint_torque: float = -2.5e-6
    joint_acceleration: float = -2.5e-7
    joint_energy: float = -1.0e-4
    joint_pos_limits: float = -5.0
    # Penalize straying from the nominal standing pose (anti-crouch/sprawl).
    # Applied as sum of per-joint-type weights * (q - q_default)^2. Raise this
    # (more negative) if the gait still sprawls; lower it if the robot walks
    # too stiffly. Tune by watching the logged "joint_deviation" term.
    joint_deviation: float = -0.5
    # Action regularization
    action_rate: float = -0.02
    action_smoothness: float = -3.0e-3
    # Gait / feet
    feet_air_time: float = 0.35
    feet_air_time_variance: float = -2.0     # gait symmetry across the four legs
    feet_clearance: float = 0.5
    feet_contact_tracking: float = -0.5
    feet_slide: float = -1.2
    feet_to_hip_distance: float = 1.5
    undesired_contacts: float = -1.0
    # Termination
    termination: float = -20.0

    # Shaping constants
    tracking_sigma: float = 0.1              # exp(-err/sigma) for velocity tracking
    height_sigma: float = 0.01               # exp(-err/sigma) for base height
    clearance_sigma: float = 0.01            # exp(-err/sigma) for foot clearance
    desired_base_height: float = 0.27        # metres (Go1 nominal stance)
    desired_feet_clearance: float = 0.06     # target swing-foot apex height [m]
    desired_contact_time: float = 0.47       # s, for air-time shaping
    desired_air_time: float = 0.25           # s, for air-time shaping
    desired_hip_offset: float = 0.08         # lateral foot-under-hip offset [m]
    soft_joint_limit_factor: float = 0.9     # fraction of range before penalty
    # Per-joint-type weights for the joint_deviation penalty: (hip, thigh, calf).
    # Hips (abduction) are penalized hardest -- sideways splay is never needed
    # for a forward gait, so it is almost always a cheat. Calves are penalized
    # least, since they need the most freedom for swing clearance.
    joint_deviation_weights: tuple = (2.0, 0.5, 0.25)


@dataclass
class TerminationConfig:
    """Conditions that end an episode."""

    min_base_height: float = 0.18            # torso below this -> fell over
    max_tilt: float = 0.7                    # |projected gravity xy| threshold
    terminate_on_trunk_contact: bool = True
    episode_length_s: float = 20.0


@dataclass
class CurriculumConfig:
    """Command-range and disturbance curriculum.

    ``mode`` selects how the level in ``[0, 1]`` advances:

    * ``"performance"`` (default): each environment expands its own command
      range when it tracks recent commands well. Self-contained; needs no
      external driver, so the env works standalone.
    * ``"schedule"``: the training loop pushes a level based on total steps.
    * ``"off"``: always use the full command range.
    """

    mode: str = "performance"
    enabled: bool = True
    # Fallback command range at level 0 as a fraction of the full range.
    initial_range_fraction: float = 0.5
    # Staged command curriculum: start with clean forward walking, then unlock
    # backward, lateral, and yaw commands only after the gait is stable.
    initial_lin_vel_x: tuple[float, float] = (0.1, 0.5)
    initial_lin_vel_y: tuple[float, float] = (0.0, 0.0)
    initial_ang_vel_z: tuple[float, float] = (0.0, 0.0)
    lin_vel_x_unlock_level: float = 0.6
    lin_vel_y_unlock_level: float = 0.8
    ang_vel_z_unlock_level: float = 0.9
    # Standing probability is interpolated from this (level 0) to CommandConfig.
    initial_standing_probability: float = 0.4
    # Performance mode: reward-per-step tracking threshold to level up.
    level_up_tracking_threshold: float = 0.8
    level_step: float = 0.05                 # level increment per good episode
    # Schedule mode: reach level 1 after this many total environment steps.
    schedule_total_steps: int = 20_000_000


@dataclass
class RandomizationConfig:
    """Domain randomization toggles and ranges (all optional)."""

    enabled: bool = True
    # Ground/foot friction multiplier range (applied at reset).
    randomize_friction: bool = True
    friction_range: tuple[float, float] = (0.5, 1.25)
    # Additive trunk payload in kg (applied at reset).
    randomize_base_mass: bool = True
    added_mass_range: tuple[float, float] = (-1.0, 2.0)
    # Scale all link masses/inertias (applied at reset).
    randomize_all_mass: bool = True
    mass_scale_range: tuple[float, float] = (0.9, 1.1)
    # Per-joint motor strength multiplier (applied at reset, used every step).
    randomize_motor_strength: bool = True
    motor_strength_range: tuple[float, float] = (0.9, 1.1)
    # Per-joint PD gain multipliers (applied at reset).
    randomize_pd_gains: bool = True
    kp_scale_range: tuple[float, float] = (0.9, 1.1)
    kd_scale_range: tuple[float, float] = (0.9, 1.1)
    # Joint friction / armature scaling (applied at reset).
    randomize_joint_properties: bool = True
    joint_friction_scale_range: tuple[float, float] = (0.8, 1.2)
    joint_armature_scale_range: tuple[float, float] = (0.8, 1.2)
    # Action latency in control steps (0..max), applied every step.
    randomize_latency: bool = True
    max_action_latency_steps: int = 1
    # Random base-velocity pushes at intervals.
    push_robot: bool = True
    push_interval_s: float = 8.0
    push_velocity_xy: float = 0.5            # max |delta v| in x/y [m/s]
    push_velocity_yaw: float = 0.5           # max |delta wz| [rad/s]

    # Reset-state randomization.
    reset_joint_pos_noise: float = 0.1       # rad, added to default joint angles
    reset_joint_vel_noise: float = 0.5       # rad/s
    reset_base_height_offset: float = 0.03   # spawn this far above nominal stance
    reset_base_lin_vel_noise: float = 0.3    # m/s
    reset_base_ang_vel_noise: float = 0.3    # rad/s
    reset_yaw_noise: float = 3.14            # rad, random initial heading


@dataclass
class PPOConfig:
    """Stable-Baselines3 PPO hyperparameters (match the reference RSL-RL setup)."""

    total_timesteps: int = 60_000_000
    num_envs: int = 64
    n_steps: int = 24                        # rollout length per env
    num_mini_batches: int = 4
    n_epochs: int = 5
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 1.0
    learning_rate: float = 3.0e-4
    learning_rate_schedule: str = "linear"   # "constant" or "linear"
    max_grad_norm: float = 1.0
    target_kl: float = 0.01
    init_log_std: float = 0.0                # log(1.0)
    hidden_dims: tuple[int, ...] = (128, 128, 128)
    activation: str = "elu"                  # "elu", "relu", or "tanh"


@dataclass
class TrainConfig:
    """Bookkeeping for training and evaluation runs."""

    seed: int = 1
    device: str = "auto"                     # "auto", "cpu", or "cuda"
    log_dir: str = os.path.join(_PKG_ROOT, "logs")
    run_name: str = "go1_flat"
    save_interval_steps: int = 2_000_000     # checkpoint cadence (per-env-summed)
    eval_interval_steps: int = 2_000_000     # evaluation cadence
    eval_episodes: int = 5
    num_eval_envs: int = 1


@dataclass
class Config:
    """Top-level configuration aggregating every sub-config."""

    sim: SimConfig = field(default_factory=SimConfig)
    pd: PDConfig = field(default_factory=PDConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    obs: ObservationConfig = field(default_factory=ObservationConfig)
    command: CommandConfig = field(default_factory=CommandConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    termination: TerminationConfig = field(default_factory=TerminationConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain nested-dict view of the configuration."""
        return asdict(self)


def default_config() -> Config:
    """Return a fresh :class:`Config` populated with all default values."""
    return Config()


def _update_dataclass(obj: Any, overrides: dict[str, Any]) -> None:
    """Recursively apply ``overrides`` onto dataclass instance ``obj`` in place."""
    valid = {f.name: f for f in fields(obj)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"Unknown config field: {key!r} on {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            # Preserve tuple typing where the default is a tuple.
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(obj, key, value)


def load_config(yaml_path: str | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Build a :class:`Config`, optionally overriding fields from YAML and/or a dict.

    Args:
        yaml_path: Optional path to a YAML file with a subset of fields.
        overrides: Optional nested dict applied after the YAML.

    Returns:
        A fully populated :class:`Config`.
    """
    cfg = default_config()
    if yaml_path:
        import yaml  # imported lazily so the dependency is optional

        with open(yaml_path, "r") as handle:
            data = yaml.safe_load(handle) or {}
        _update_dataclass(cfg, data)
    if overrides:
        _update_dataclass(cfg, overrides)
    return cfg
