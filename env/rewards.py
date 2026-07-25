"""Modular reward terms for quadruped locomotion.

Each term is a small pure function of a :class:`RewardContext` snapshot and
returns an *unweighted* per-step scalar. :class:`RewardManager` multiplies each
term by its configured weight and by the control timestep, sums them, and keeps
the per-term breakdown for logging.

The shaping mirrors the reference Isaac Lab task, specialized to flat ground
(so terrain-height lookups collapse to the constant ground plane at ``z = 0``):

* Positive terms reward velocity/yaw tracking, staying at nominal height, a
  clean swing/stance rhythm, foot clearance and keeping the feet under the hips.
* Negative terms penalize vertical/roll-pitch motion, tilt, joint effort and
  acceleration, energy, action jerk, foot slip, joint-limit violation,
  undesired body contacts and falling.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from configs.default_config import RewardConfig
from utils.math_utils import wrap_to_pi, yaw_from_quat

# Lateral sign of the nominal foot-under-hip offset, per foot (FR, FL, RR, RL).
# Left legs (FL, RL) sit at +y, right legs (FR, RR) at -y in the base frame.
_FOOT_LATERAL_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])


@dataclass
class RewardContext:
    """Immutable per-step snapshot passed to every reward term."""

    cfg: RewardConfig
    dt: float

    command: np.ndarray                      # (3,) vx, vy, wz
    base_lin_vel_b: np.ndarray               # (3,)
    base_ang_vel_b: np.ndarray               # (3,)
    projected_gravity_b: np.ndarray          # (3,)
    base_quat: np.ndarray                    # (4,) w,x,y,z
    heading_ref_yaw: float
    base_height: float

    joint_pos: np.ndarray                    # (12,)
    default_joint_pos: np.ndarray            # (12,)
    joint_vel: np.ndarray                    # (12,)
    joint_acc: np.ndarray                    # (12,)
    applied_torque: np.ndarray               # (12,)
    joint_limits: np.ndarray                 # (12, 2)

    action: np.ndarray                       # (12,)
    prev_action: np.ndarray                  # (12,)
    prev_prev_action: np.ndarray             # (12,)

    foot_contacts: np.ndarray                # (4,) bool
    foot_heights: np.ndarray                 # (4,) world z of foot sites
    foot_xy_speed: np.ndarray                # (4,) horizontal foot speed
    foot_pos_w: np.ndarray                   # (4, 3)
    hip_pos_w: np.ndarray                    # (4, 3)
    swing_peak: np.ndarray                   # (4,) max foot height in current swing

    current_air_time: np.ndarray             # (4,)
    current_contact_time: np.ndarray         # (4,)
    last_air_time: np.ndarray                # (4,)
    last_contact_time: np.ndarray            # (4,)

    undesired_contacts: float                # count of non-foot bodies on floor
    terminated: bool                         # True only on a *failure* termination
    desired_contact_states: np.ndarray       # (4,) bool from GaitManager

    _should_move: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self._should_move = bool(
            np.linalg.norm(self.command[:3]) > self.cfg_zero_threshold
        )

    @property
    def cfg_zero_threshold(self) -> float:
        # A small constant; commands below this are "stand still".
        return 0.05

    @property
    def should_move(self) -> bool:
        return self._should_move


# --- task tracking --------------------------------------------------------
def track_lin_vel_xy(ctx: RewardContext) -> float:
    """Reward tracking the commanded planar velocity, with penalty for large errors."""
    err = np.sum(np.square(ctx.command[:2] - ctx.base_lin_vel_b[:2]))
    # Exponential reward for small errors, linear penalty for large errors.
    return float(np.exp(-err / ctx.cfg.tracking_sigma) - 1.0 * err)

def forward_progress(ctx: RewardContext) -> float:
    """Reward forward velocity when commanded to move forward."""
    if ctx.command[0] > 0.1:
        return float(np.clip(ctx.base_lin_vel_b[0], 0.0, ctx.command[0]))
    return 0.0


def track_ang_vel_z(ctx: RewardContext) -> float:
    """Reward tracking the commanded yaw rate (exponential kernel)."""
    err = np.square(ctx.command[2] - ctx.base_ang_vel_b[2])
    return float(np.exp(-err / ctx.cfg.tracking_sigma))


def yaw_hold(ctx: RewardContext) -> float:
    """Penalize residual yaw rate when the yaw command is ~zero.

    track_ang_vel_z's exp kernel is too forgiving to kill slow drift, so
    this adds a direct quadratic penalty on turning while going straight.
    """
    if abs(ctx.command[2]) > 0.1:
        return 0.0
    return float(np.square(ctx.base_ang_vel_b[2]))


def heading_hold(ctx: RewardContext) -> float:
    """Reward keeping the current heading aligned with the reset heading.

    This complements :func:`yaw_hold` by measuring the absolute heading error
    relative to the episode's initial yaw, so a tiny constant yaw rate cannot
    slowly wind the robot into a circle.
    """
    if abs(ctx.command[2]) > 0.1:
        return 0.0
    heading = yaw_from_quat(ctx.base_quat)
    heading_error = wrap_to_pi(heading - ctx.heading_ref_yaw)
    return float(np.exp(-4.0 * np.square(heading_error)))


def side_velocity(ctx: RewardContext) -> float:
    """Penalize sideways body velocity when no lateral motion is commanded."""
    if abs(ctx.command[1]) > 0.05 or abs(ctx.command[2]) > 0.1:
        return 0.0
    return float(-np.square(ctx.base_lin_vel_b[1]))


# --- base regularization --------------------------------------------------
def lin_vel_z(ctx: RewardContext) -> float:
    """Penalize vertical base velocity."""
    return float(np.square(ctx.base_lin_vel_b[2]))


def ang_vel_xy(ctx: RewardContext) -> float:
    """Penalize roll/pitch angular velocity of the base."""
    return float(np.sum(np.square(ctx.base_ang_vel_b[:2])))


def flat_orientation(ctx: RewardContext) -> float:
    """Penalize base tilt via the horizontal projected-gravity components."""
    return float(np.sum(np.square(ctx.projected_gravity_b[:2])))


def base_height(ctx: RewardContext) -> float:
    """Reward staying near the nominal stance height (exponential kernel)."""
    err = np.square(ctx.base_height - ctx.cfg.desired_base_height)
    return float(np.exp(-err / ctx.cfg.height_sigma))


# --- joint regularization -------------------------------------------------
def joint_torque(ctx: RewardContext) -> float:
    """Penalize squared joint torques."""
    return float(np.sum(np.square(ctx.applied_torque)))


def joint_acceleration(ctx: RewardContext) -> float:
    """Penalize squared joint accelerations."""
    return float(np.sum(np.square(ctx.joint_acc)))


def joint_energy(ctx: RewardContext) -> float:
    """Penalize mechanical power (|torque * velocity|)."""
    return float(np.sum(np.abs(ctx.applied_torque * ctx.joint_vel)))


def joint_pos_limits(ctx: RewardContext) -> float:
    """Penalize joint positions that exceed the soft limits.

    The soft limit shrinks each joint's range about its midpoint by
    ``soft_joint_limit_factor``; only the amount outside the soft band is
    penalized, so the term is zero in the normal operating region.
    """
    lower = ctx.joint_limits[:, 0]
    upper = ctx.joint_limits[:, 1]
    mid = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower) * ctx.cfg.soft_joint_limit_factor
    soft_lower = mid - half
    soft_upper = mid + half
    out_of_range = np.clip(ctx.joint_pos - soft_upper, 0.0, None) + np.clip(
        soft_lower - ctx.joint_pos, 0.0, None
    )
    return float(np.sum(out_of_range))


# --- action regularization ------------------------------------------------
def joint_deviation(ctx: RewardContext) -> float:
    """Penalize joints straying from the nominal standing pose.

    This is the anti-cheat term: without it the policy is free to adopt a
    sprawled/crouched gait (splayed hips, low body) to cover ground, because
    nothing else costs it for leaving the stance. The penalty is a weighted
    sum of squared deviations from ``default_joint_pos``. Per-joint-type
    weights ``(hip, thigh, calf)`` come from the config -- hips are penalized
    hardest (sideways splay is never needed to walk forward), calves least
    (they need freedom for swing clearance).
    """
    dev = ctx.joint_pos - ctx.default_joint_pos                 # (12,)
    w = np.tile(np.asarray(ctx.cfg.joint_deviation_weights, dtype=float), 4)
    return float(np.sum(w * np.square(dev)))


def action_rate(ctx: RewardContext) -> float:
    """Penalize first difference of the action (jerkiness)."""
    return float(np.sum(np.square(ctx.action - ctx.prev_action)))


def action_smoothness(ctx: RewardContext) -> float:
    """Penalize second difference of the action (acceleration of the target)."""
    return float(np.sum(np.square(ctx.action - 2.0 * ctx.prev_action + ctx.prev_prev_action)))


# --- gait / feet ----------------------------------------------------------
def feet_air_time(ctx: RewardContext) -> float:
    """Reward a swing/stance rhythm close to the desired air and contact times.

    Each foot earns a bounded reward as its current air (or contact) time grows
    toward the target, then a penalty for dwelling past it. The term is gated by
    a non-zero command so standing still is not penalized here.
    """
    if not ctx.should_move:
        return 0.0
    in_contact = ctx.current_contact_time > 0.0
    current_time = np.where(in_contact, ctx.current_contact_time, ctx.current_air_time)
    desired = np.where(
        in_contact,
        np.full(4, ctx.cfg.desired_contact_time),
        np.full(4, ctx.cfg.desired_air_time),
    )
    bounded = np.clip(current_time / desired, None, 1.0)
    excess = np.clip((current_time - desired) / desired, 0.0, None)
    per_leg = np.clip(bounded - excess, -1.0, 1.0)
    return float(np.sum(per_leg))


def feet_air_time_variance(ctx: RewardContext) -> float:
    """Penalize asymmetry of swing/stance timing across the four legs.

    Low variance of the per-leg air and contact durations corresponds to a
    symmetric, evenly-phased gait.
    """
    last_air = np.clip(ctx.last_air_time, None, 0.5)
    last_contact = np.clip(ctx.last_contact_time, None, 0.5)
    air_var = np.var(last_air) * 4.0 / 3.0
    contact_var = np.var(last_contact) * 4.0 / 3.0
    return float(air_var + contact_var)


def feet_clearance(ctx: RewardContext) -> float:
    """Reward lifting each swinging foot to the target apex height.

    Uses the per-foot swing *peak* height (reset on touchdown) so the reward is
    earned once per step regardless of the exact swing phase.
    """
    if not ctx.should_move:
        return 0.0
    target = ctx.cfg.desired_feet_clearance
    err = target - ctx.swing_peak  # foot sites rest near z ~ radius on flat ground
    err = np.where(err < 0.0, err * 0.2, err)  # small reward for overshoot
    err = np.clip(np.abs(err), 0.0, target)
    reward_per_foot = np.exp(-err / ctx.cfg.clearance_sigma)
    is_swing = (~ctx.desired_contact_states).astype(np.float64)
    return float(np.sum(reward_per_foot * is_swing))


def feet_contact_tracking(ctx: RewardContext) -> float:
    """Penalize foot contacts that disagree with the commanded gait phase."""
    if not ctx.should_move:
        return 0.0
    mismatch = ctx.foot_contacts != ctx.desired_contact_states
    return float(np.mean(mismatch.astype(np.float64)))


def feet_slide(ctx: RewardContext) -> float:
    """Penalize horizontal foot velocity while the foot is in stance phase."""
    return float(np.sum(ctx.foot_xy_speed * ctx.desired_contact_states.astype(np.float64)))


def feet_to_hip_distance(ctx: RewardContext) -> float:
    """Reward keeping each foot beneath its hip (in the yaw-aligned base frame).

    Penalizes fore-aft displacement and lateral deviation from the nominal
    stance offset; weighted more heavily when standing to encourage a stable
    square stance.
    """
    yaw = yaw_from_quat(ctx.base_quat)
    cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
    rel = ctx.foot_pos_w[:, :2] - ctx.hip_pos_w[:, :2]  # (4, 2) world xy
    # Rotate world xy into the yaw-aligned base frame.
    local_x = cos_y * rel[:, 0] - sin_y * rel[:, 1]
    local_y = sin_y * rel[:, 0] + cos_y * rel[:, 1]
    target_y = _FOOT_LATERAL_SIGN * ctx.cfg.desired_hip_offset
    dist = np.sqrt(np.square(local_x) + np.square(local_y - target_y))
    reward = -float(np.mean(dist))
    return reward if ctx.should_move else reward * 3.0


def undesired_contacts(ctx: RewardContext) -> float:
    """Penalize non-foot bodies (thighs/calves/hips/torso) touching the ground."""
    return float(ctx.undesired_contacts)


def termination(ctx: RewardContext) -> float:
    """Penalize failure terminations (not timeouts)."""
    return 1.0 if ctx.terminated else 0.0


# Ordered registry of ``(term name, function, weight attribute)``.
_REWARD_TERMS: tuple[tuple[str, callable, str], ...] = (
    ("track_lin_vel_xy", track_lin_vel_xy, "track_lin_vel_xy"),
    ("forward_progress", forward_progress, "forward_progress"),
    ("track_ang_vel_z", track_ang_vel_z, "track_ang_vel_z"),
    ("yaw_hold", yaw_hold, "yaw_hold"),
    ("lin_vel_z", lin_vel_z, "lin_vel_z"),
    ("ang_vel_xy", ang_vel_xy, "ang_vel_xy"),
    ("flat_orientation", flat_orientation, "flat_orientation"),
    ("base_height", base_height, "base_height"),
    ("joint_torque", joint_torque, "joint_torque"),
    ("joint_acceleration", joint_acceleration, "joint_acceleration"),
    ("joint_energy", joint_energy, "joint_energy"),
    ("joint_pos_limits", joint_pos_limits, "joint_pos_limits"),
    ("joint_deviation", joint_deviation, "joint_deviation"),
    ("action_rate", action_rate, "action_rate"),
    ("action_smoothness", action_smoothness, "action_smoothness"),
    ("heading_hold", heading_hold, "heading_hold"),
    ("side_velocity", side_velocity, "side_velocity"),
    ("feet_air_time", feet_air_time, "feet_air_time"),
    ("feet_air_time_variance", feet_air_time_variance, "feet_air_time_variance"),
    ("feet_clearance", feet_clearance, "feet_clearance"),
    ("feet_contact_tracking", feet_contact_tracking, "feet_contact_tracking"),
    ("feet_slide", feet_slide, "feet_slide"),
    ("feet_to_hip_distance", feet_to_hip_distance, "feet_to_hip_distance"),
    ("undesired_contacts", undesired_contacts, "undesired_contacts"),
    ("termination", termination, "termination"),
)


class RewardManager:
    """Computes the total weighted reward and per-term breakdown.

    Args:
        cfg: Reward configuration holding the per-term weights and constants.
    """

    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self.term_names = [name for name, _, _ in _REWARD_TERMS]
        self._last_terms: dict[str, float] = {name: 0.0 for name in self.term_names}

    @property
    def last_terms(self) -> dict[str, float]:
        """Weighted contribution of each term from the most recent step."""
        return dict(self._last_terms)

    def compute(self, ctx: RewardContext) -> float:
        """Return the total reward for ``ctx`` and cache the term breakdown."""
        total = 0.0
        for name, func, weight_attr in _REWARD_TERMS:
            weight = getattr(self.cfg, weight_attr)
            value = func(ctx) * weight * ctx.dt
            self._last_terms[name] = value
            total += value
        return total
