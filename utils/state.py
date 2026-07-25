"""Robot state cache for the quadruped locomotion pipeline.

This module defines a single `RobotState` dataclass that acts as a centralized,
immutable snapshot of the robot and environment for a single timestep. 
It prevents duplicated MuJoCo queries across observations, rewards, and logging.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class RobotState:
    """Immutable per-step snapshot of the robot, commands, and gait manager."""

    dt: float

    command: np.ndarray                      # (3,) vx, vy, wz
    base_lin_vel_b: np.ndarray               # (3,)
    base_ang_vel_b: np.ndarray               # (3,)
    projected_gravity_b: np.ndarray          # (3,)
    base_quat: np.ndarray                    # (4,) w,x,y,z
    heading_error: float                     # yaw error from episode reference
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

    undesired_contacts: float                # count of non-foot bodies on floor
    trunk_contact: bool                      # whether termination bodies touch ground
    state_valid: bool                        # whether simulation state is finite/bounded
    terminated: bool                         # True only on a *failure* termination
    
    # Gait Manager properties
    expected_contact: np.ndarray             # (4,) bool
    swing_progress: np.ndarray               # (4,) float [0, 1)
    stance_progress: np.ndarray              # (4,) float [0, 1)
    desired_swing_height: np.ndarray         # (4,) float
    phase_obs: np.ndarray                    # (8,) float
