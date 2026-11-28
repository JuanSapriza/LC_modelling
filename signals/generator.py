from __future__ import annotations

from pathlib import Path
import numpy as np

from tools.timeseries import Timeseries
from tools.utils import timed

SIGNAL_SOURCE_KEY = "LC-matrix signal source"


def _set_source(series, generator, parameters):
    series.params[SIGNAL_SOURCE_KEY] = {
        "type": "generated",
        "generator": generator,
        "parameters": dict(parameters),
    }
    return series


def generate_sine(frequency_Hz=10.0, sampling_frequency_Hz=50_000.0, duration_s=5.0, amplitude_V=0.35, offset_V=0.5, phase_deg=0.0, name=None):
    samples_n = int(round(float(sampling_frequency_Hz) * float(duration_s))) + 1
    time_s = np.arange(samples_n, dtype=float) / float(sampling_frequency_Hz)
    data_V = float(offset_V) + float(amplitude_V) * np.sin(2 * np.pi * float(frequency_Hz) * time_s + np.deg2rad(float(phase_deg)))
    series = Timeseries(name or f"sine_{frequency_Hz:g}Hz", data=data_V, time=time_s, f_Hz=float(sampling_frequency_Hz))
    return _set_source(series, "generate_sine", {
        "frequency_Hz": float(frequency_Hz),
        "sampling_frequency_Hz": float(sampling_frequency_Hz),
        "duration_s": float(duration_s),
        "amplitude_V": float(amplitude_V),
        "offset_V": float(offset_V),
        "phase_deg": float(phase_deg),
    })


def generate_sinc(sampling_frequency_Hz=50_000.0, duration_s=5.0, width_s=0.1, amplitude_V=0.35, offset_V=0.5, center_s=None, name=None):
    center_s = float(duration_s) / 2 if center_s is None else float(center_s)
    samples_n = int(round(float(sampling_frequency_Hz) * float(duration_s))) + 1
    time_s = np.arange(samples_n, dtype=float) / float(sampling_frequency_Hz)
    data_V = float(offset_V) + float(amplitude_V) * np.sinc((time_s - center_s) / float(width_s))
    series = Timeseries(name or "sinc", data=data_V, time=time_s, f_Hz=float(sampling_frequency_Hz))
    return _set_source(series, "generate_sinc", {
        "sampling_frequency_Hz": float(sampling_frequency_Hz),
        "duration_s": float(duration_s),
        "width_s": float(width_s),
        "amplitude_V": float(amplitude_V),
        "offset_V": float(offset_V),
        "center_s": center_s,
    })


def make_slew_range(slew_range_low_V_s=1, slew_range_high_V_s=4096, slew_range_steps_n=100, slew_range_type="linear"):
    if slew_range_type == "linear":
        return np.linspace(start=slew_range_low_V_s, stop=slew_range_high_V_s, num=slew_range_steps_n)
    if slew_range_type == "log":
        return np.logspace(start=np.log2(slew_range_low_V_s), stop=np.log2(slew_range_high_V_s), num=slew_range_steps_n, base=2)
    raise ValueError("slew_range_type must be 'linear' or 'log'")


def generate_hold(voltage_V, duration_s=0.5, name="DC hold"):
    """One independently initialized DC step/plateau, with exact float64 knots."""
    series = generate_linear_probe(voltage_V, 0.0, duration_s, name=name)
    return _set_source(series, "generate_hold", {"voltage_V": float(voltage_V), "duration_s": float(duration_s)})


def generate_linear_probe(start_V, slope_V_s, duration_s, name="Linear probe", sampling_frequency_Hz=2000.):
    """Finite single ramp (or DC hold); construction belongs to the signal layer."""
    if not np.all(np.isfinite([start_V, slope_V_s, duration_s, sampling_frequency_Hz])) or duration_s <= 0 or sampling_frequency_Hz <= 0:
        raise ValueError("Probe parameters must be finite and duration positive")
    time = np.linspace(0., duration_s, max(1, int(np.ceil(duration_s * sampling_frequency_Hz))) + 1) if slope_V_s != 0 else np.array([0., duration_s], dtype=float)
    values = start_V + slope_V_s * time
    series = Timeseries(name, time=time, data=values)
    series.time, series.data = time, values
    return _set_source(series, "generate_linear_probe", {"start_V": float(start_V), "slope_V_s": float(slope_V_s), "duration_s": float(duration_s), "sampling_frequency_Hz": float(sampling_frequency_Hz)})


def generate_triangle(frequency_Hz=1., amplitude_low_V=.15, amplitude_high_V=.85, periods_n=2, sampling_frequency_Hz=2000.):
    """Continuous triangle with exact knots; abs(slope) = 2*f*(high-low)."""
    if not np.all(np.isfinite([frequency_Hz, amplitude_low_V, amplitude_high_V, periods_n, sampling_frequency_Hz])) or frequency_Hz <= 0 or amplitude_high_V <= amplitude_low_V or periods_n < 1 or int(periods_n) != periods_n or sampling_frequency_Hz <= 0:
        raise ValueError("Triangle needs positive frequency, ordered amplitudes, and integer periods")
    knots = np.arange(2 * int(periods_n) + 1, dtype=float) / (2 * frequency_Hz)
    time = np.unique(np.concatenate([np.linspace(a, b, int(np.ceil((b - a) * sampling_frequency_Hz)) + 1) for a, b in zip(knots[:-1], knots[1:])]))
    values = np.interp(time, knots, np.where(np.arange(len(knots)) % 2, amplitude_high_V, amplitude_low_V))
    series = Timeseries(f"triangle_{frequency_Hz:g}Hz", time=time, data=values)
    series.time, series.data = time, values
    return _set_source(series, "generate_triangle", {"frequency_Hz": float(frequency_Hz), "amplitude_low_V": float(amplitude_low_V), "amplitude_high_V": float(amplitude_high_V), "periods_n": int(periods_n), "sampling_frequency_Hz": float(sampling_frequency_Hz)})


def generate_chirp(amplitude_grids_V, derivative_bins_V_s, periods_n=1, name="Chirp"):
    """Continuous up/down ramps at the signed characterization slopes.

    amplitude_grids_V is a sequence of amplitude-center grids (e.g. width and
    power). Use their shared center range and put knots at every grid's bin
    boundaries so midpoint-based PMFs integrate each ramp's dwell time exactly.
    There are no DC holds or resets between ramps. Return one Timeseries.
    """
    grids = [np.asarray(grid, dtype=float) for grid in amplitude_grids_V]
    if not grids or any(grid.ndim != 1 or len(grid) < 2 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0) for grid in grids):
        raise ValueError("Amplitude grids must have at least two finite increasing centers")
    derivatives = np.asarray(derivative_bins_V_s, dtype=float)
    if derivatives.ndim != 1 or not np.all(np.isfinite(derivatives)) or np.any(np.diff(derivatives) <= 0):
        raise ValueError("Derivative centers must be finite and increasing")
    slopes = derivatives[derivatives > 0]
    if not len(slopes) or not np.array_equal(-derivatives[derivatives < 0][::-1], slopes):
        raise ValueError("The chirp needs matching positive and negative slopes")
    if not np.isfinite(periods_n) or int(periods_n) != periods_n or periods_n < 1:
        raise ValueError("periods_n must be a positive integer")
    low, high = max(grid[0] for grid in grids), min(grid[-1] for grid in grids)
    if high <= low:
        raise ValueError("Amplitude grids must have overlapping center ranges")
    knots = np.unique(np.concatenate(([low, high], *[(grid[:-1] + grid[1:]) / 2 for grid in grids])))
    knots = knots[(knots >= low) & (knots <= high)]
    knots = knots[np.concatenate(([True], np.diff(knots) > 1e-12))]  # Merge roundoff-equivalent boundaries.
    time_s, data_V = [0.0], [low]
    for _ in range(int(periods_n)):
        for slope in slopes:
            for ramp in (knots, knots[::-1]):
                time_s.extend(time_s[-1] + np.cumsum(np.abs(np.diff(ramp)) / slope))
                data_V.extend(ramp[1:])
    series = Timeseries(name, time=time_s, data=data_V)
    # Preserve exact ΔV/Δt despite Timeseries' float32 storage default.
    series.time, series.data = np.asarray(time_s, dtype=float), np.asarray(data_V, dtype=float)
    return _set_source(series, "generate_chirp", {"amplitude_grids_V": [grid.tolist() for grid in grids], "derivative_bins_V_s": derivatives.tolist(), "amplitude_low_V": float(low), "amplitude_high_V": float(high), "periods_n": int(periods_n)})


def generate_ramp_chirp(amplitude_low_V=0.0, amplitude_high_V=1.0, periods_n=5, slew_range_low_V_s=1e1, slew_range_high_V_s=5e4, slew_range_steps_n=5, slew_range_type="linear", fsim_Hz=None):
    slew_range_V_s = make_slew_range(slew_range_low_V_s, slew_range_high_V_s, slew_range_steps_n, slew_range_type)
    fsim_Hz = slew_range_high_V_s * 2 if fsim_Hz is None else fsim_Hz
    amplitude_range_V = amplitude_high_V - amplitude_low_V
    if amplitude_range_V <= 0:
        raise ValueError("amplitude_high_V must be larger than amplitude_low_V")

    single_period_segments = []
    for slew_V_s in slew_range_V_s:
        half_intervals_n = max(1, int(np.ceil(amplitude_range_V / slew_V_s * fsim_Hz)))
        ramp_up_V = np.linspace(amplitude_low_V, amplitude_high_V, half_intervals_n + 1)
        ramp_down_V = np.linspace(amplitude_high_V, amplitude_low_V, half_intervals_n + 1)[1:]
        triangle_V = np.concatenate((ramp_up_V, ramp_down_V))
        if single_period_segments:
            triangle_V = triangle_V[1:]
        single_period_segments.append(triangle_V)

    single_period_V = np.concatenate(single_period_segments)
    signal_segments = [single_period_V]
    for _ in range(1, periods_n):
        signal_segments.append(single_period_V[1:])

    signal_V = np.concatenate(signal_segments)
    time_s = np.arange(signal_V.size) / fsim_Hz
    series = Timeseries("ramp_chirp", data=signal_V, time=time_s, f_Hz=fsim_Hz)
    return _set_source(series, "generate_ramp_chirp", {
        "amplitude_low_V": amplitude_low_V,
        "amplitude_high_V": amplitude_high_V,
        "periods_n": periods_n,
        "slew_range_low_V_s": slew_range_low_V_s,
        "slew_range_high_V_s": slew_range_high_V_s,
        "slew_range_steps_n": slew_range_steps_n,
        "slew_range_type": slew_range_type,
        "fsim_Hz": fsim_Hz,
    }), slew_range_V_s


def generate_ramp(slew_V_s, amplitude_low_V=0.0, amplitude_high_V=1.0, periods_n=20, half_intervals_n=1000):
    amplitude_range_V = amplitude_high_V - amplitude_low_V
    if amplitude_range_V <= 0:
        raise ValueError("amplitude_high_V must be larger than amplitude_low_V")

    fsim_Hz = half_intervals_n * slew_V_s / amplitude_range_V
    single_period_segments = []
    for _ in range(periods_n):
        ramp_up_V = np.linspace(amplitude_low_V, amplitude_high_V, num=half_intervals_n + 1)
        ramp_down_V = np.linspace(amplitude_high_V, amplitude_low_V, half_intervals_n + 1)[1:]
        triangle_V = np.concatenate((ramp_up_V, ramp_down_V))
        if single_period_segments:
            triangle_V = triangle_V[1:]
        single_period_segments.append(triangle_V)

    signal_V = np.concatenate(single_period_segments)
    time_s = np.arange(signal_V.size) / fsim_Hz
    name = f"Ramp (slew:{slew_V_s:.12g} V/s, ampl m/M {amplitude_low_V}/{amplitude_high_V} V, x{periods_n} periods,  n={signal_V.size} samples)"
    series = Timeseries(name, data=signal_V, time=time_s, f_Hz=fsim_Hz)
    return _set_source(series, "generate_ramp", {
        "slew_V_s": float(slew_V_s),
        "amplitude_low_V": float(amplitude_low_V),
        "amplitude_high_V": float(amplitude_high_V),
        "periods_n": int(periods_n),
        "half_intervals_n": int(half_intervals_n),
    })


@timed("generate_individual_ramps")
def generate_individual_ramps(output_dir, amplitude_low_V=0.0, amplitude_high_V=1.0, periods_n=20, slew_range_low_V_s=1, slew_range_high_V_s=4096, slew_range_steps_n=100, slew_range_type="linear", half_intervals_n=1000):
    from signals.loader import save_signal

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    slew_range_V_s = make_slew_range(slew_range_low_V_s, slew_range_high_V_s, slew_range_steps_n, slew_range_type)
    files = []

    for slew_V_s in slew_range_V_s:
        series = generate_ramp(slew_V_s, amplitude_low_V, amplitude_high_V, periods_n, half_intervals_n)
        filename = output_dir / f"ramp_sr_{slew_V_s:.12g}_V_s.pkl"
        save_signal(series, filename=filename, portable=False)
        files.append(filename)

    return slew_range_V_s, files
