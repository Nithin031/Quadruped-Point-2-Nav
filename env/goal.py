"""Goal sampling, goal geometry, and the goal-to-velocity tracking law.

Point navigation sits one level above velocity tracking. The walking policy
already knows how to realize a ``(vx, vy, wz)`` command; this module decides
*which* command gets the robot to a world-frame target ``(gx, gy)``.

Three pieces live here:

* :class:`GoalConfig` - all tunables (sampling ranges, gains, tolerances).
* :class:`GoalManager` - samples goals, converts them into the base frame, and
  reports arrival.
* :func:`goal_to_velocity_command` - the analytic tracking law that maps a
  base-frame goal to a velocity command inside the ranges the walking policy
  was trained on. This is the piece that makes navigation work with a frozen
  locomotion policy and zero retraining.

Frames: ``_w`` suffixes are world frame, ``_b`` are base (yaw-only) frame. The
base frame here is the *heading* frame - the world frame rotated by the robot's
yaw - so ``x_b`` is "in front of the robot" and ``y_b`` is "to its left",
independent of roll/pitch.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from utils.math_utils import wrap_to_pi


@dataclass
class GoalConfig:
    """Configuration for point-navigation goals."""

    # --- sampling ------------------------------------------------------
    # Goal distance from the spawn point, in metres. The upper bound is scaled
    # by the curriculum level (see ``GoalManager.sample``).
    min_distance: float = 1.0
    max_distance: float = 6.0
    # Half-width of the bearing sector the goal is drawn from, relative to the
    # robot's initial heading. ``pi`` means "anywhere on the circle"; smaller
    # values keep early goals roughly in front of the robot.
    bearing_span: float = math.pi
    # Curriculum: at level 0 the sampled distance range is squeezed to this
    # fraction of the full range, and the bearing sector to this fraction of
    # ``bearing_span``.
    initial_distance_fraction: float = 0.35
    initial_bearing_fraction: float = 0.35
    # Resample a fresh goal after arrival instead of ending the episode. Useful
    # for training long multi-waypoint episodes.
    resample_on_arrival: bool = True

    # --- arrival -------------------------------------------------------
    # What counts as reaching the flag:
    #   "proximity" - simply get inside the radius; speed is irrelevant. This is
    #                 the "run up and touch it" definition, and it is what the
    #                 tracking law can deliver with no retraining.
    #   "stop"      - also be slow enough to count as parked. Stricter and more
    #                 useful for real deployment, but a frozen walking policy
    #                 will often coast through the zone and miss it.
    arrival_mode: str = "proximity"
    # Inside this radius the robot is "at" the goal (metres).
    position_tolerance: float = 0.5
    # "stop" mode only: planar speed below which the robot counts as parked.
    speed_tolerance: float = 0.25
    # Consecutive control steps satisfying the condition before success is
    # declared. 1 for proximity (touching is instantaneous); raise it in "stop"
    # mode so a momentary lull does not read as a deliberate halt.
    hold_steps: int = 1

    # --- tracking law --------------------------------------------------
    # Desired approach speed = clip(k_lin * distance, 0, max_speed).
    k_lin: float = 1.2
    max_speed: float = 0.5
    # Desired yaw rate = clip(k_yaw * heading_error, -max_yaw_rate, ...).
    k_yaw: float = 1.5
    max_yaw_rate: float = 0.5
    # Above this heading error the robot turns in place rather than driving
    # forward into the wrong direction (radians).
    turn_in_place_angle: float = 1.0
    # Sideways strafing authority. Default 0.0: in the staged curriculum
    # lateral commands only unlock at level 0.8, so vy is the least-trained
    # skill in the policy and the least trustworthy thing to lean on.
    max_strafe: float = 0.0
    # Start decelerating this far from the goal (metres). Prevents overshoot.
    slowdown_radius: float = 0.8
    # Once inside ``position_tolerance``, hold this heading behaviour:
    #   "free"  - stop turning, just stand
    #   "goal"  - keep facing the goal-approach direction
    arrival_yaw_mode: str = "free"

    # --- heading lock ---------------------------------------------------
    # Once the heading error drops below ``heading_lock_angle``, stop issuing a
    # yaw-rate command and instead point the env's heading reference at the
    # goal. The gait's own ``heading_hold`` / ``yaw_hold`` / ``side_velocity``
    # reward terms all gate off whenever |wz command| > 0.1, so holding wz at
    # zero re-arms exactly the machinery that keeps the robot walking straight -
    # now aimed at the target instead of at the spawn heading.
    heading_lock: bool = True
    heading_lock_angle: float = 0.30

    # --- observation scaling -------------------------------------------
    # Goal distance is fed to the policy as tanh(distance / this).
    distance_obs_scale: float = 3.0

    # --- rewards (used only in the learned/fine-tuned mode) ------------
    goal_progress: float = 2.0        # per (m/s) of closing speed
    goal_heading: float = 0.5         # exp kernel on heading error
    goal_reached: float = 50.0        # one-shot bonus on arrival
    goal_stop: float = 1.0            # reward for being slow inside tolerance
    goal_time_penalty: float = -0.05  # small per-second cost of not arriving
    heading_sigma: float = 0.5


@dataclass
class GoalState:
    """Per-step goal geometry, all derived from one base pose."""

    goal_w: np.ndarray        # (2,) world-frame goal
    delta_b: np.ndarray       # (2,) goal relative to base, in the heading frame
    distance: float           # metres to goal
    heading_error: float      # radians, wrapped to [-pi, pi]
    unit_b: np.ndarray        # (2,) unit vector toward goal in the heading frame


def compute_goal_state(goal_w: np.ndarray, base_xy: np.ndarray, yaw: float) -> GoalState:
    """Project a world-frame goal into the robot's yaw-only heading frame.

    Args:
        goal_w: ``(2,)`` world-frame goal position.
        base_xy: ``(2,)`` world-frame base position.
        yaw: Robot yaw in radians.

    Returns:
        The populated :class:`GoalState`.
    """
    delta_w = np.asarray(goal_w, dtype=np.float64) - np.asarray(base_xy, dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    # Rotate world -> heading frame (inverse of a +yaw rotation about z).
    delta_b = np.array([c * delta_w[0] + s * delta_w[1],
                        -s * delta_w[0] + c * delta_w[1]])
    distance = float(np.linalg.norm(delta_b))
    heading_error = float(wrap_to_pi(math.atan2(delta_b[1], delta_b[0])))
    unit_b = delta_b / distance if distance > 1e-6 else np.zeros(2)
    return GoalState(
        goal_w=np.asarray(goal_w, dtype=np.float64).copy(),
        delta_b=delta_b,
        distance=distance,
        heading_error=heading_error,
        unit_b=unit_b,
    )


def goal_to_velocity_command(gs: GoalState, cfg: GoalConfig) -> np.ndarray:
    """Map a base-frame goal to a ``(vx, vy, wz)`` command.

    The law has three regimes:

    1. **Turn in place** when the heading error exceeds
       ``turn_in_place_angle``: forward speed is suppressed so the robot pivots
       toward the goal instead of arcing wide.
    2. **Approach** otherwise: forward speed is proportional to distance,
       saturated at ``max_speed``, and scaled by ``cos(heading_error)`` so it
       fades out as the robot points away from the target.
    3. **Arrived** inside ``position_tolerance``: zero command, which the
       walking policy already interprets as "stand still".

    Args:
        gs: Current goal geometry.
        cfg: Goal configuration (gains, limits, tolerances).

    Returns:
        ``(3,)`` array ``[vx, vy, wz]`` in the robot's body frame.
    """
    if gs.distance < cfg.position_tolerance:
        if cfg.arrival_yaw_mode == "goal":
            wz = float(np.clip(cfg.k_yaw * gs.heading_error, -cfg.max_yaw_rate, cfg.max_yaw_rate))
            return np.array([0.0, 0.0, wz])
        return np.zeros(3)

    # Yaw: always steer toward the goal.
    wz = float(np.clip(cfg.k_yaw * gs.heading_error, -cfg.max_yaw_rate, cfg.max_yaw_rate))

    # Speed: proportional to distance, with an explicit deceleration ramp so the
    # robot does not sail past the target at full tilt.
    speed = min(cfg.k_lin * gs.distance, cfg.max_speed)
    if gs.distance < cfg.slowdown_radius:
        speed *= gs.distance / cfg.slowdown_radius

    err = abs(gs.heading_error)
    if err > cfg.turn_in_place_angle:
        # Pivot: kill forward motion, keep turning.
        return np.array([0.0, 0.0, wz])

    # Fade forward speed with heading alignment.
    vx = speed * math.cos(gs.heading_error)
    vy = float(np.clip(speed * math.sin(gs.heading_error), -cfg.max_strafe, cfg.max_strafe))
    return np.array([vx, vy, wz])


class GoalManager:
    """Samples goals, tracks arrival, and exposes goal geometry.

    Args:
        cfg: Goal configuration.
    """

    def __init__(self, cfg: GoalConfig) -> None:
        self.cfg = cfg
        self.goal_w = np.zeros(2)
        self.state = GoalState(np.zeros(2), np.zeros(2), 0.0, 0.0, np.zeros(2))
        self._inside_steps = 0
        self.num_reached = 0
        self.arrived_this_step = False

    # -----------------------------------------------------------------
    def sample(
        self,
        base_xy: np.ndarray,
        yaw: float,
        rng: np.random.Generator,
        level: float = 1.0,
    ) -> None:
        """Draw a new goal around the robot, honouring the curriculum ``level``.

        Args:
            base_xy: ``(2,)`` current world-frame base position.
            yaw: Current robot yaw, used to centre the bearing sector.
            rng: Random generator.
            level: Curriculum level in ``[0, 1]``; 0 gives short, mostly-frontal
                goals, 1 gives the full configured range.
        """
        cfg = self.cfg
        level = float(np.clip(level, 0.0, 1.0))
        dist_frac = cfg.initial_distance_fraction + (1.0 - cfg.initial_distance_fraction) * level
        bear_frac = cfg.initial_bearing_fraction + (1.0 - cfg.initial_bearing_fraction) * level

        max_d = cfg.min_distance + (cfg.max_distance - cfg.min_distance) * dist_frac
        distance = rng.uniform(cfg.min_distance, max(cfg.min_distance + 1e-3, max_d))
        span = cfg.bearing_span * bear_frac
        bearing = yaw + rng.uniform(-span, span)

        self.goal_w = np.asarray(base_xy, dtype=np.float64)[:2] + distance * np.array(
            [math.cos(bearing), math.sin(bearing)]
        )
        self._inside_steps = 0
        self.arrived_this_step = False

    def reset(self, base_xy: np.ndarray, yaw: float, rng: np.random.Generator, level: float = 1.0) -> None:
        """Reset counters and sample the first goal of an episode."""
        self.num_reached = 0
        self.sample(base_xy, yaw, rng, level)
        self.update(base_xy, yaw, speed=0.0)

    # -----------------------------------------------------------------
    def update(self, base_xy: np.ndarray, yaw: float, speed: float) -> GoalState:
        """Recompute goal geometry and the arrival latch for the current pose.

        Args:
            base_xy: ``(2,)`` world-frame base position.
            yaw: Current robot yaw.
            speed: Current planar base speed; ignored unless
                ``arrival_mode == "stop"``.

        Returns:
            The refreshed :class:`GoalState`.
        """
        self.state = compute_goal_state(self.goal_w, base_xy, yaw)
        cfg = self.cfg
        inside = self.state.distance < cfg.position_tolerance
        if cfg.arrival_mode == "stop":
            inside = inside and speed < cfg.speed_tolerance
        self._inside_steps = self._inside_steps + 1 if inside else 0
        self.arrived_this_step = self._inside_steps == cfg.hold_steps
        if self.arrived_this_step:
            self.num_reached += 1
        return self.state

    @property
    def arrived(self) -> bool:
        """True once the hold condition has been satisfied for this goal."""
        return self._inside_steps >= self.cfg.hold_steps

    def velocity_command(self) -> np.ndarray:
        """Return the tracking-law velocity command for the current geometry."""
        return goal_to_velocity_command(self.state, self.cfg)

    def observation(self, time_left_frac: float) -> np.ndarray:
        """Return the ``(4,)`` goal observation appended to the policy input.

        Layout: ``[unit_x_b, unit_y_b, tanh(distance / scale), time_left_frac]``.
        The unit vector is scale-free so it stays informative at any range,
        while the squashed distance tells the policy when to start stopping.
        """
        return np.array(
            [
                self.state.unit_b[0],
                self.state.unit_b[1],
                math.tanh(self.state.distance / self.cfg.distance_obs_scale),
                float(np.clip(time_left_frac, 0.0, 1.0)),
            ],
            dtype=np.float64,
        )
