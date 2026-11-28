"""Signal-independent DC retention and effective-width characterization."""

from dataclasses import dataclass
import numpy as np
from signals.generator import generate_hold
from model.matrices import amplitude_cell_indices, implicit_edges
from model.level_observation import run_level_probe, measure_level_intervals


@dataclass
class LevelCharacterization:
    amplitude_V: np.ndarray
    initial_level_V: np.ndarray
    velocity_V_s: np.ndarray
    width_mean_V: np.ndarray  # (amplitude, direction), UP then DOWN
    width_sigma_V: np.ndarray
    interval_count: np.ndarray
    event_rate_Hz: np.ndarray
    settings: dict


def initial_decay_velocity(observation, samples_n=16):
    """Extrapolate the initial derivative of the measured free-decay trace."""
    n = min(samples_n, len(observation.time_s))
    if n < 3:
        raise ValueError("Decay estimation requires at least three samples")
    time = observation.time_s[:n]
    # Scaling makes the quadratic fit well-conditioned at small timesteps.
    scale = time[-1] - time[0]
    fit = np.polynomial.polynomial.polyfit((time - time[0]) / scale, observation.level_V[:n], 2)
    return float(fit[1] / scale)


def characterize_levels(adc, amplitude_V=np.linspace(.15, .85, 7), *, duration_s=.5, decay_duration_s=.3, settling_s=.02, fs_Hz=50_000., repetitions=2, base_seed=4100):
    """Independent initialized DC steps, plus feedback-inhibited retention probes.

    Continuous level motion and effective width are measured from traces; no
    physical decay law or nominal threshold is used to infer their values.
    Missing directional intervals remain NaN, even for a quiet ideal DAC.
    """
    amplitude = np.asarray(amplitude_V, dtype=float)
    if amplitude.ndim != 1 or len(amplitude) < 2 or not np.all(np.isfinite(amplitude)) or np.any(np.diff(amplitude) <= 0):
        raise ValueError("Need at least two increasing finite DC levels")
    if not 0 <= settling_s < duration_s or decay_duration_s <= 0 or int(repetitions) != repetitions or repetitions < 1:
        raise ValueError("Invalid hold duration, settling time, or repetition count")
    shape = (len(amplitude), 2)
    means, sigmas = np.full(shape, np.nan), np.full(shape, np.nan)
    counts, rates = np.zeros(shape, dtype=int), np.zeros(shape)
    velocities, initial_levels, recordings = [], [], []
    for i, voltage in enumerate(amplitude):
        decay = run_level_probe(adc, generate_hold(voltage, decay_duration_s), fs_Hz, feedback=False)
        velocities.append(initial_decay_velocity(decay))
        initial_levels.append(decay.level_V[0])
        widths = [[], []]
        for repetition in range(int(repetitions)):
            observation = run_level_probe(adc, generate_hold(voltage, duration_s), fs_Hz, base_seed + i * int(repetitions) + repetition)
            metrics = measure_level_intervals(observation, settling_s)
            for d, sign in enumerate((1, -1)):
                widths[d].extend(metrics["width_V"][metrics["directions"] == sign])
                rates[i, d] += np.count_nonzero(metrics["event_directions"] == sign) / ((duration_s - settling_s) * repetitions)
            recordings.append({"voltage_V": float(voltage), "repetition": repetition, "closed_loop": observation, "free_decay": decay if repetition == 0 else None, "interpolated_drift_fraction": metrics["drift_interpolated_time_fraction"]})
        for d in range(2):
            counts[i, d] = len(widths[d])
            if counts[i, d]:
                means[i, d], sigmas[i, d] = np.mean(widths[d]), np.std(widths[d])
    settings = dict(duration_s=duration_s, decay_duration_s=decay_duration_s, settling_s=settling_s, fs_Hz=fs_Hz, repetitions=repetitions, base_seed=base_seed, definition="same-direction complete-interval relative excursion excluding reset jumps", format_version=1)
    return LevelCharacterization(amplitude.copy(), np.asarray(initial_levels), np.asarray(velocities), means, sigmas, counts, rates, settings), recordings


def characterize_dc_rates(adc, amplitude_V, *, duration_s=1., settling_s=.05, fs_Hz=50_000., repetitions=3, base_seed=4100):
    """Black-box DC holds: directional event rates from input/events only.

    No internal level traces are consumed. Per-repetition observations are
    returned for separate validation use and must not feed back into rates.
    """
    amplitude = np.atleast_1d(np.asarray(amplitude_V, dtype=float))
    if amplitude.ndim != 1 or len(amplitude) < 1 or not np.all(np.isfinite(amplitude)) or len(amplitude) > 1 and np.any(np.diff(amplitude) <= 0):
        raise ValueError("Need finite increasing DC levels")
    if not 0 <= settling_s < duration_s or int(repetitions) != repetitions or repetitions < 1:
        raise ValueError("Invalid hold duration, settling time, or repetition count")
    up_counts, down_counts, observations = np.zeros(len(amplitude), dtype=int), np.zeros(len(amplitude), dtype=int), []
    for i, voltage in enumerate(amplitude):
        for repetition in range(int(repetitions)):
            observation = run_level_probe(adc, generate_hold(voltage, duration_s), fs_Hz, base_seed + i * int(repetitions) + repetition)
            keep = observation.events_s > settling_s
            up_counts[i] += int(np.sum(observation.directions[keep] > 0))
            down_counts[i] += int(np.sum(observation.directions[keep] < 0))
            observations.append({"voltage_V": float(voltage), "repetition": repetition, "observation": observation})
    observed_s = duration_s - settling_s
    return {"amplitude_V": amplitude, "up_rate_Hz": up_counts / (observed_s * repetitions), "down_rate_Hz": down_counts / (observed_s * repetitions), "up_counts": up_counts, "down_counts": down_counts, "observed_duration_s": observed_s, "repetitions": int(repetitions), "observations": observations}


def ramp_cell_rates(amplitude_centers_V, slope_V_s, observations, settling_s=0.):
    """Per-cell directional event rates from ramp sweeps, using cell dwell time.

    Each sweep must cover every full cell of the center grid; dwell per cell is
    its width divided by abs(slope). Rates pool repetitions by total dwell.
    """
    V = np.asarray(amplitude_centers_V, dtype=float)
    if slope_V_s == 0:
        raise ValueError("Ramp cell rates need a nonzero slope")
    edges = implicit_edges(V)
    dwell = np.clip(np.minimum(edges[1:], edges[-1]) - np.maximum(edges[:-1], edges[0]), 0, None) / abs(slope_V_s)
    if np.any(dwell <= 0):
        raise ValueError("Amplitude cells must have positive width")
    counts = np.zeros((len(V), 2), dtype=int)
    for observation in observations:
        keep = observation.events_s > settling_s
        events, directions = observation.events_s[keep], observation.directions[keep]
        if not len(events):
            continue
        amplitude = np.interp(events, observation.time_s, observation.input_V)
        i = amplitude_cell_indices(amplitude, V)
        inside = (i >= 0) & (i < len(V))
        d = (directions < 0).astype(int)
        np.add.at(counts, (i[inside], d[inside]), 1)
    repetitions = max(1, len(observations))
    return {"counts": counts, "dwell_s": dwell, "repetitions": repetitions, "up_rate_Hz": counts[:, 0] / (dwell * repetitions), "down_rate_Hz": counts[:, 1] / (dwell * repetitions)}


def trace_cell_rates(amplitude_centers_V, observations):
    """Per-cell directional event rates with dwell measured from each run's input trace.

    Unlike ramp_cell_rates the sweep does not need to cover every full cell:
    dwell is the time the input actually spends inside each cell, so partly
    covered or edge cells are normalized correctly. Cells never visited stay
    NaN.
    """
    V = np.asarray(amplitude_centers_V, dtype=float)
    if V.ndim != 1 or len(V) < 2 or not np.all(np.isfinite(V)) or np.any(np.diff(V) <= 0):
        raise ValueError("Need at least two increasing finite amplitude centers")
    edges = implicit_edges(V)
    counts = np.zeros((len(V), 2), dtype=int)
    dwell = np.zeros(len(V))
    for observation in observations:
        t, x = np.asarray(observation.time_s, dtype=float), np.asarray(observation.input_V, dtype=float)
        dwell += np.histogram(0.5 * (x[:-1] + x[1:]), bins=edges, weights=np.diff(t))[0]
        if not len(observation.events_s):
            continue
        amplitude = np.interp(observation.events_s, t, x)
        i = amplitude_cell_indices(amplitude, V)
        inside = (i >= 0) & (i < len(V))
        d = (np.asarray(observation.directions) < 0).astype(int)
        np.add.at(counts, (i[inside], d[inside]), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        up_rate_Hz, down_rate_Hz = counts[:, 0] / dwell, counts[:, 1] / dwell
    return {"counts": counts, "dwell_s": dwell, "up_rate_Hz": up_rate_Hz, "down_rate_Hz": down_rate_Hz}


def solve_width_decay(amplitude_V, dc_up_rate_Hz, ramp_up_rate_Hz, slope_V_s, *, dc_up_counts=None, ramp_up_counts=None, settings=None):
    """Black-box two-measurement solve: w = slope/(ramp rate - DC rate), v = -w*rate_DC.

    Assumes the effective width is shared by the DC and slope conditions and
    that both excite the same (UP) direction. Cells with a quiet DC, or where
    the ramp does not raise the rate, stay unidentifiable instead of being
    filled. The returned artifact reuses LevelCharacterization so existing
    matrix-only predictors work unchanged; its velocity/width are estimates.
    """
    V = np.atleast_1d(np.asarray(amplitude_V, dtype=float))
    dc = np.broadcast_to(np.asarray(dc_up_rate_Hz, dtype=float), V.shape).copy()
    ramp = np.broadcast_to(np.asarray(ramp_up_rate_Hz, dtype=float), V.shape).copy()
    if not np.all(np.isfinite(V)) or len(V) > 1 and np.any(np.diff(V) <= 0):
        raise ValueError("Need finite increasing amplitude centers")
    if slope_V_s == 0:
        raise ValueError("The reference ramp slope must be nonzero")
    identifiable = np.isfinite(dc) & np.isfinite(ramp) & (dc > 0) & (ramp > dc)
    width = np.full(V.shape, np.nan)
    width[identifiable] = abs(slope_V_s) / (ramp[identifiable] - dc[identifiable])
    velocity = np.full(V.shape, np.nan)
    velocity[identifiable] = -dc[identifiable] * width[identifiable]
    counts = np.zeros((len(V), 2), dtype=int)
    if dc_up_counts is not None:
        counts[:, 0] = np.broadcast_to(np.asarray(dc_up_counts), V.shape)
    if ramp_up_counts is not None:
        counts[:, 1] = np.broadcast_to(np.asarray(ramp_up_counts), V.shape)
    artifact = LevelCharacterization(V.copy(), V.copy(), velocity, np.stack([width, np.full(V.shape, np.nan)], axis=-1), np.full((len(V), 2), np.nan), counts, np.stack([dc, ramp], axis=-1), dict(slope_V_s=float(slope_V_s), definition="black-box two-slope solve: width = slope/(ramp rate - DC rate); decay velocity = -width*DC rate", format_version=1, **(settings or {})))
    diagnostics = {"identifiable": identifiable, "low_support": counts[:, 0] < 10 if dc_up_counts is not None else np.zeros(len(V), dtype=bool)}
    return artifact, diagnostics
