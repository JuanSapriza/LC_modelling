"""Time-domain measurements and a small container for already-computed comparisons.

D1 weighting and model metric extraction live in model/weighting.py.
"""

from dataclasses import dataclass, field
import numpy as np
from tools.timeseries import Timeseries
from model.distributions import normalized_error, three_sigma_reference


METRICS = [
    ("average_power_W", "μ(P)", "µW", 1e6),
    ("median_power_W", "η(P)", "µW", 1e6),
    ("sigma_power_W", "σ(P)", "µW", 1e6),
    ("mean_crossing_frequency_Hz", "μ(fₓ)", "kHz", 1e-3),
    ("median_crossing_frequency_Hz", "η(fₓ)", "kHz", 1e-3),
    ("sigma_crossing_frequency_Hz", "σ(fₓ)", "kHz", 1e-3),
    ("mean_event_rate_Hz", "μ(r)", "kHz", 1e-3),
    ("median_event_rate_Hz", "η(r)", "kHz", 1e-3),
    ("sigma_event_rate_Hz", "σ(r)", "kHz", 1e-3),
    ("crossing_drift", "Crossing drift", "%", 100.0),
    ("drift_rate_levels_s", "Drift / second", "levels/s", 1.0),
    ("drift_rate_V_s", "Drift / second", "mV/s", 1e3),
    ("average_level_width_V", "μ(w), crossing-conditioned", "mV", 1e3),
    ("median_level_width_V", "η(w), crossing-conditioned", "mV", 1e3),
    ("sigma_level_width_V", "σ(w), crossing-conditioned", "mV", 1e3),
    ("positive_level_width_V", "μ(w↑), crossing", "mV", 1e3),
    ("negative_level_width_V", "μ(w↓), crossing", "mV", 1e3),
    ("positive_median_level_width_V", "η(w↑)", "mV", 1e3),
    ("negative_median_level_width_V", "η(w↓)", "mV", 1e3),
    ("directional_width_difference_V", "Width asymmetry", "µV", 1e6),
    ("normalized_width_asymmetry", "Width asymmetry, crossing", "%", 100.0),
]


def metric_reference(metric, measured, reconstruction_step_V):
    """Explicit error denominators. Drift references preserve physical dimensions."""
    if metric in ("average_power_W", "median_power_W", "sigma_power_W"):
        return measured.get(metric, np.nan)
    if metric.endswith("event_rate_Hz") or metric == "average_crossing_rate_Hz":
        return three_sigma_reference(measured.get("mean_event_rate_Hz", np.nan), measured.get("sigma_event_rate_Hz", np.nan))
    if metric.endswith("crossing_frequency_Hz"):
        return three_sigma_reference(measured.get("mean_crossing_frequency_Hz", np.nan), measured.get("sigma_crossing_frequency_Hz", np.nan))
    width = measured.get("average_level_width_V", np.nan)
    if metric in ("crossing_drift", "drift_rate_levels_s"):
        return width / reconstruction_step_V if reconstruction_step_V > 0 else np.nan
    if metric == "normalized_width_asymmetry":
        return np.nan  # The paired display compares its absolute Δw, not this ratio again.
    return width


@dataclass
class ReconstructionObservation:
    input_signal: Timeseries
    reconstruction: Timeseries
    event_times_s: np.ndarray
    event_directions: np.ndarray | None = None
    sample_codes: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)
    power_time_s: np.ndarray | None = None
    instantaneous_power_W: np.ndarray | None = None

    def __getstate__(self):
        # Preserve numerical timestamps rather than casting them to float32 on load.
        return {**vars(self), "input_signal": dict(vars(self.input_signal))}

    def __setstate__(self, state):
        state = state.copy()
        if isinstance(state["input_signal"], dict):
            payload = state["input_signal"]
            series = Timeseries(payload["name"])
            vars(series).update(payload)
            state["input_signal"] = series
        vars(self).update(state)


@dataclass
class ConditionedComparison:
    adc_name: str
    signal_name: str
    predicted: dict
    empirical: dict
    coverage: dict
    arrays: dict
    report: list[str] = field(default_factory=list)
    rate_kind: str = "crossing"
    metadata: dict = field(default_factory=dict)
    unweighted: dict = field(default_factory=dict)

    def rows(self):
        rows = []
        for key, label, unit, scale in METRICS:
            model, measured = self.predicted.get(key, np.nan), self.empirical.get(key, np.nan)
            difference = model - measured
            relative = difference / abs(measured) if np.isfinite(measured) and measured != 0 else np.nan
            reference = metric_reference(key, self.empirical, self.metadata.get("reconstruction_step_V", np.nan))
            error = normalized_error(model, measured, reference)
            uniform_error = normalized_error(self.unweighted.get(key, np.nan), measured, reference)
            error_unit = "%w/s" if key in ("drift_rate_levels_s", "drift_rate_V_s") else "%w/crossing" if key == "crossing_drift" else "%"
            rows.append({"metric": key, "label": label, "unit": unit, "scale": scale, "unweighted": self.unweighted.get(key, np.nan), "predicted": model, "time_domain": measured, "difference": difference, "relative_difference": relative, "reference": reference, "reference_error": error, "uniform_reference_error": uniform_error, "reference_error_unit": error_unit})
        return rows


def measure_width_intervals(input_signal, event_times_s, event_directions):
    """Every complete conversion interval, including direction changes. No event filter."""
    events, directions = np.asarray(event_times_s), np.asarray(event_directions)
    if directions.shape != events.shape or np.any(np.diff(events) <= 0):
        raise ValueError("Widths require aligned signed directions and strictly increasing crossings")
    excursion = np.diff(np.interp(events, input_signal.time, input_signal.data))
    if np.any(np.abs(excursion) == 0):
        raise ValueError("Zero-width conversion interval: inspect ADC same-level recrossing behavior; do not filter it out")
    return np.abs(excursion), directions[1:], np.diff(events)


def measure_crossing_frequencies(event_times_s):
    """One 1/Δt sample per complete interval, without first/last boundary padding."""
    intervals = np.diff(np.asarray(event_times_s, dtype=float))
    if not np.all(np.isfinite(event_times_s)) or np.any(intervals <= 0):
        raise ValueError("Crossing frequencies require strictly increasing event timestamps")
    return 1.0 / intervals


def measure_event_rates(event_times_s):
    """Same interval values as F1, with normalized duration weights Δt/ΣΔt.

    No direction-change filter and no inferred intervals at recording boundaries.
    Fewer than two events supplies an empty (undefined) distribution.
    """
    frequencies = measure_crossing_frequencies(event_times_s)
    durations = np.diff(np.asarray(event_times_s, dtype=float))
    total = durations.sum()
    return frequencies, durations / total if total > 0 else durations


def measure_directional_rates(event_directions, duration_s):
    """All actual events, including reversals; output directions must be signed ±1."""
    directions = np.asarray(event_directions)
    if duration_s <= 0 or not np.all(np.isin(directions, [-1, 1])):
        raise ValueError("Directional rates require positive duration and signed ±1 events")
    return float(np.count_nonzero(directions > 0) / duration_s), float(np.count_nonzero(directions < 0) / duration_s)


def measure_endpoint_change(input_signal):
    return float(input_signal.data[-1] - input_signal.data[0])
