from array import array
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
    extrapolate_idle: bool = False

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
        if not self.extrapolate_idle and (np.any(voltage < self.idle_amplitudes_V[0]) or np.any(voltage > self.idle_amplitudes_V[-1])):
            raise ValueError("Input is outside the characterized idle-power amplitude range")
        result = np.interp(voltage, self.idle_amplitudes_V, self.idle_power_W)
        if self.extrapolate_idle:
            low_slope  = (self.idle_power_W[1] - self.idle_power_W[0]) / (self.idle_amplitudes_V[1] - self.idle_amplitudes_V[0])
            high_slope = (self.idle_power_W[-1] - self.idle_power_W[-2]) / (self.idle_amplitudes_V[-1] - self.idle_amplitudes_V[-2])
            result     = np.where(voltage < self.idle_amplitudes_V[0], self.idle_power_W[0] + low_slope * (voltage - self.idle_amplitudes_V[0]), result)
            result     = np.where(voltage > self.idle_amplitudes_V[-1], self.idle_power_W[-1] + high_slope * (voltage - self.idle_amplitudes_V[-1]), result)
        return result


class PowerTrace:
    """Online, piecewise-constant supply power. Event pulses are scheduled, never fitted.

    Values apply on [time[i], time[i+1]). Idle power is held between numerical
    updates; scheduled pulse endings are inserted even between numerical updates.
    """

    def __init__(self):
        self.time_s = array("d")
        self.power_W = array("d")
        self._pulses = []
        self._idle_W = 0.0

    def _append(self, time_s, power_W):
        if self.time_s and time_s == self.time_s[-1]:
            self.power_W[-1] = power_W
        else:
            self.time_s.append(float(time_s))
            self.power_W.append(float(power_W))

    def record(self, time_s, idle_W, event_energy_J=0.0, pulse_duration_s=1.0, events_n=0):
        if self.time_s and time_s < self.time_s[-1]:
            raise ValueError("Power updates must be chronological")
        for end in sorted({end for end, _ in self._pulses if end <= time_s}):
            self._pulses = [(stop, watts) for stop, watts in self._pulses if stop > end]
            self._append(end, self._idle_W + sum(watts for _, watts in self._pulses))
        if events_n and event_energy_J:
            if not np.isfinite(pulse_duration_s) or pulse_duration_s <= 0:
                raise ValueError("Nonzero event energy requires a positive pulse duration")
            self._pulses.append((float(time_s + pulse_duration_s), events_n * event_energy_J / pulse_duration_s))
        self._idle_W = float(idle_W)
        self._append(time_s, self._idle_W + sum(watts for _, watts in self._pulses))


def crop_power_trace(time_s, power_W, start_s, stop_s):
    """Crop a native left-held trace without dropping pulses crossing either boundary."""
    time, power = np.asarray(time_s, dtype=float), np.asarray(power_W, dtype=float)
    if len(time) == 0 or time[0] > start_s or time[-1] < stop_s or stop_s <= start_s:
        raise ValueError("Power trace must cover the requested recording")
    cropped = np.concatenate(([start_s], time[(time > start_s) & (time < stop_s)], [stop_s]))
    indices = np.clip(np.searchsorted(time, cropped, side="right") - 1, 0, len(time) - 1)
    return cropped, power[indices]
