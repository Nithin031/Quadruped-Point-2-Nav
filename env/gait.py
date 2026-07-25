"""Phase-based Gait Manager for Quadruped Locomotion."""

import numpy as np


class GaitManager:
    """Tracks and updates a trotting gait phase.
    
    The global phase `theta` wraps in [0, 1). We maintain a phase offset for each leg.
    For a trot, diagonal pairs are synchronized and out-of-phase with the other pair.
    Leg order: FR, FL, RR, RL.
    """
    def __init__(self, dt: float, frequency: float = 2.5):
        """
        Args:
            dt: Control timestep in seconds.
            frequency: Stride frequency in Hz.
        """
        self.dt = dt
        self.frequency = 1.5
        self.phase = 0.0
        # Phase offsets for FR, FL, RR, RL.
        # Trot: FR (0) and RL (3) are in phase. FL (1) and RR (2) are out of phase.
        self.phase_offsets = np.array([0.0, 0.5, 0.5, 0.0])
        self.swing_ratio = 0.5
        
    def update(self, command_speed: float, max_clearance: float = 0.06) -> None:
        """Advance the phase by one control step using adaptive frequency."""
        # Map command speed to stride frequency: 0.0->1.5Hz, 0.2->2.0Hz, 0.5->3.0Hz, 1.0->4.0Hz
        speeds = [0.0, 0.2, 0.5, 1.0]
        freqs = [1.5, 2.0, 3.0, 4.0]
        self.frequency = float(np.interp(command_speed, speeds, freqs))
        self.phase = (self.phase + self.dt * self.frequency) % 1.0
        self.max_clearance = max_clearance
        
    @property
    def leg_phases(self) -> np.ndarray:
        """Return the wrapped [0, 1) phase for each leg."""
        return (self.phase + self.phase_offsets) % 1.0
        
    @property
    def expected_contact(self) -> np.ndarray:
        """Return boolean array of which legs should be in stance phase.
        
        We define the cycle as [0, swing_ratio) -> swing (contact = False)
        and [swing_ratio, 1.0) -> stance (contact = True).
        """
        return self.leg_phases >= self.swing_ratio

    @property
    def swing_progress(self) -> np.ndarray:
        """0 to 1 during swing phase, 0 during stance."""
        progress = self.leg_phases / self.swing_ratio
        return np.where(self.leg_phases < self.swing_ratio, progress, 0.0)

    @property
    def stance_progress(self) -> np.ndarray:
        """0 to 1 during stance phase, 0 during swing."""
        progress = (self.leg_phases - self.swing_ratio) / (1.0 - self.swing_ratio)
        return np.where(self.leg_phases >= self.swing_ratio, progress, 0.0)

    @property
    def desired_swing_height(self) -> np.ndarray:
        """Parabolic height mapping for swing phase."""
        return np.sin(np.pi * self.swing_progress) * getattr(self, "max_clearance", 0.06)
        
    @property
    def phase_obs(self) -> np.ndarray:
        """Continuous variables representing the phase for the neural network.
        
        Returns an array of shape (8,) containing sin and cos of each leg's phase.
        """
        theta = self.leg_phases * 2.0 * np.pi
        return np.concatenate([np.sin(theta), np.cos(theta)])
