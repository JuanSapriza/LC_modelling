from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PowerParameters:
    """Behavioral supply model in SI units. Reversal energy is deliberately zero."""

    idle_amplitudes_V: tuple = (0.0, 1.0)
    idle_power_W: tuple = (0.0, 0.0)
    crossing_energy_J: float = 0.0
    conversion_energy_J: float = 0.0
    description: str = "User-specified behavioral power; not measured supply current"

    def validate(self):
        amplitudes = np.asarray(self.idle_amplitudes_V, dtype=float)
        power = np.asarray(self.idle_power_W, dtype=float)
        if amplitudes.ndim != 1 or len(amplitudes) < 2 or power.shape != amplitudes.shape:
            raise ValueError("Idle power needs matching amplitude/power arrays with at least two points")
        if not np.all(np.isfinite(amplitudes)) or not np.all(np.diff(amplitudes) > 0):
            raise ValueError("Idle-power amplitudes must be finite and strictly increasing")
        if not np.all(np.isfinite(power)) or np.any(power < 0):
            raise ValueError("Idle power must be finite and nonnegative")
        if not np.all(np.isfinite([self.crossing_energy_J, self.conversion_energy_J])) or min(self.crossing_energy_J, self.conversion_energy_J) < 0:
            raise ValueError("Event/conversion energies must be finite and nonnegative")
        return self

    def idle(self, voltage_V):
        voltage = np.asarray(voltage_V, dtype=float)
        if np.any(voltage < self.idle_amplitudes_V[0]) or np.any(voltage > self.idle_amplitudes_V[-1]):
            raise ValueError("Input is outside the characterized idle-power amplitude range")
        return np.interp(voltage, self.idle_amplitudes_V, self.idle_power_W)
