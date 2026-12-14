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

    Storage: by default every native update is kept in time_s/power_W. With window_s,
    only the average of each fixed window from the trace start is kept (same result as
    average_on_grid on the native trace). With edges_s (characterization only), only the
    average of each given segment is kept. Averages are integrated as the updates arrive.
    """

    def __init__(self, window_s=None, edges_s=None):
        if window_s is not None and edges_s is not None: raise ValueError("Use either fixed power windows or given segment edges, not both")
        if window_s is not None and (not np.isfinite(window_s) or window_s <= 0): raise ValueError("Power averaging window must be a positive time")
        self.time_s          = array("d")
        self.power_W         = array("d")
        self._pulses         = []
        self._idle_W         = 0.0
        self.window_s        = window_s
        self.edges_s         = None if edges_s is None else np.asarray(edges_s, dtype=np.float64)
        self.averaging       = window_s is not None or edges_s is not None
        self.window_starts_s = array("d")   # Start of every closed window or segment.
        self.window_W        = array("d")   # Average power of every closed window or segment.
        self._last_s         = None         # Latest update; its power is held from then on.
        self._held_W         = 0.0
        self._samples_n      = 0            # Native updates, counted even when they are not stored.
        self._energy_J       = 0.0          # Integral of p over the whole trace.
        self._square_J_W     = 0.0          # Integral of p² over the whole trace.

    def _edge(self, index):
        """Start of window or segment index; the end of the last given segment is followed by +inf."""
        if self.window_s is not None: return self._start_s + self.window_s * index
        return self.edges_s[index] if index < len(self.edges_s) else np.inf

    def _advance(self, end_s):
        """Integrate the held power up to end_s, closing every window whose end is reached."""
        start_s, power = self._last_s, self._held_W
        self._energy_J   += power * (end_s - start_s)
        self._square_J_W += power * power * (end_s - start_s)
        while self._next_edge_s <= end_s:
            self._window_J += power * (self._next_edge_s - start_s)
            self.window_starts_s.append(self._window_start_s)
            self.window_W.append(self._window_J / (self._next_edge_s - self._window_start_s))
            start_s, self._window_start_s, self._window_J = self._next_edge_s, self._next_edge_s, 0.0
            self._window_index += 1
            self._next_edge_s   = self._edge(self._window_index + 1)
        self._window_J += power * (end_s - start_s)

    def _append(self, time_s, power_W):
        if not self.averaging:
            if self.time_s and time_s == self.time_s[-1]:
                self.power_W[-1] = power_W
            else:
                self.time_s.append(float(time_s))
                self.power_W.append(float(power_W))
            return
        time_s = float(time_s)
        if self._last_s is None:
            self._start_s = time_s
            if self.edges_s is not None and time_s != self.edges_s[0]: raise ValueError("Power segment edges must start at the first power update")
            self._window_index, self._window_start_s, self._window_J = 0, self._edge(0), 0.0
            self._next_edge_s = self._edge(1)
            self._samples_n   = 1
        elif time_s != self._last_s:
            self._advance(time_s)
            self._samples_n += 1
        self._last_s, self._held_W = time_s, float(power_W)

    def averages(self):
        """Window starts plus the trace end, and window averages (left-held; the final value repeats and has no duration)."""
        starts, averages = list(self.window_starts_s), list(self.window_W)
        remainder_s      = self._last_s - self._window_start_s
        if self.window_s is not None and averages and 0 < remainder_s <= 1e-9 * self.window_s:
            averages[-1] = (averages[-1] * (self._window_start_s - starts[-1]) + self._window_J) / (self._last_s - starts[-1])  # A rounding-sized tail joins the last window, as in average_on_grid.
        elif remainder_s > 0 or not averages:
            starts.append(self._window_start_s)
            averages.append(self._window_J / remainder_s if remainder_s > 0 else self._held_W)
        return np.append(starts, self._last_s), np.append(averages, averages[-1])

    def summary(self):
        """Native update count, energy, and time-weighted mean and standard deviation of the native power."""
        if not self.averaging:
            time, power        = np.asarray(self.time_s), np.asarray(self.power_W)
            samples, duration  = len(time), time[-1] - time[0]
            energy, square     = np.sum(power[:-1] * np.diff(time)), np.sum(power[:-1] ** 2 * np.diff(time))
        else:
            samples, duration  = self._samples_n, self._last_s - self._start_s
            energy, square     = self._energy_J, self._square_J_W
        mean = energy / duration
        return {"samples": samples, "energy_J": float(energy), "mean_W": float(mean), "sigma_W": float(np.sqrt(max(square / duration - mean ** 2, 0.0)))}

    def record(self, time_s, idle_W, event_energy_J=0.0, pulse_duration_s=1.0, events_n=0):
        last_s = self._last_s if self.averaging else (self.time_s[-1] if self.time_s else None)
        if last_s is not None and time_s < last_s:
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


def average_on_grid(time_s, power_W, window_s):
    """Moving mean of a left-held trace sampled once per window: exact energy in each window of a fixed grid from the trace start."""
    time, power = np.asarray(time_s, dtype=float), np.asarray(power_W, dtype=float)
    if not np.isfinite(window_s) or window_s <= 0: raise ValueError("Power averaging window must be a positive time")
    windows_n  = max(1, int(np.ceil((time[-1] - time[0]) / window_s - 1e-9)))       # Tolerance keeps rounding from adding a near-empty last window.
    edges      = np.append(time[0] + window_s * np.arange(windows_n), time[-1])      # The last window ends with the trace and may be shorter.
    cumulative = np.concatenate(([0.0], np.cumsum(power[:-1] * np.diff(time))))      # Exact energy of the left-held trace up to each native timestamp.
    index      = np.clip(np.searchsorted(time, edges, side="right") - 1, 0, len(time) - 1)
    energy     = cumulative[index] + power[index] * (edges - time[index])
    average    = np.diff(energy) / np.diff(edges)
    return edges, np.append(average, average[-1])                                    # Left-held like the native trace; the final value has no duration.


def crop_power_trace(time_s, power_W, start_s, stop_s):
    """Crop a native left-held trace without dropping pulses crossing either boundary."""
    time, power = np.asarray(time_s, dtype=float), np.asarray(power_W, dtype=float)
    if len(time) == 0 or time[0] > start_s or time[-1] < stop_s or stop_s <= start_s:
        raise ValueError("Power trace must cover the requested recording")
    cropped = np.concatenate(([start_s], time[(time > start_s) & (time < stop_s)], [stop_s]))
    indices = np.clip(np.searchsorted(time, cropped, side="right") - 1, 0, len(time) - 1)
    return cropped, power[indices]
