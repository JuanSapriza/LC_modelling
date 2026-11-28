"""Paper-style D1, interval-count W1/F1, duration-weighted R1, and power histograms.

Stored axes are bin centers. Amplitude/width centers are uniform; slopes may be nonuniform.
DC uses the same sweep engine but cannot define a positive input-excursion width.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import pickle
import numpy as np

from adc.adc import RES_GEN_TYPE, Source_V
from adc.power import crop_power_trace
from tools.timeseries import Timeseries
from model.distributions import inverse_frequency_distribution


FORMAT_VERSION = 4


def increasing_axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} needs at least two finite bin centers")
    if np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return axis.copy()


def uniform_axis(values, name):
    axis = increasing_axis(values, name)
    step = np.diff(axis)
    if np.any(step <= 0) or not np.allclose(step, step[0], rtol=1e-7, atol=1e-12 * max(1.0, abs(step[0]))):
        raise ValueError(f"{name} must be strictly increasing and uniformly spaced")
    return axis.copy()


def implicit_edges(axis):
    axis = np.asarray(axis, dtype=float)
    return np.concatenate(([axis[0] - 0.5 * (axis[1] - axis[0])], 0.5 * (axis[:-1] + axis[1:]), [axis[-1] + 0.5 * (axis[-1] - axis[-2])]))


@dataclass
class CharacterizationBundle:
    adc_name: str
    amplitude_bins_V: np.ndarray
    derivative_bins_V_s: np.ndarray
    width_bins_V: np.ndarray | None
    W: np.ndarray | None
    P: np.ndarray | None
    cancellation_slope_V_s: np.ndarray
    report: list[str] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    format_version: int = FORMAT_VERSION
    power_bins_W: np.ndarray | None = None
    power_histogram: np.ndarray | None = None  # (amplitude, slope, instantaneous power), time PMFs.
    power_amplitude_bins_V: np.ndarray | None = None
    W1x: np.ndarray | None = None
    W1xs: np.ndarray | None = None
    frequency_bins_Hz: np.ndarray | None = None
    F1: np.ndarray | None = None
    F1xs: np.ndarray | None = None
    R1: np.ndarray | None = None  # (amplitude, slope, fₓ), globally normalized F1/fₓ.
    R1xs: np.ndarray | None = None
    C1: np.ndarray | None = None  # (amplitude, slope), reciprocal mean raw interval in Hz.
    C1xs: np.ndarray | None = None

    @property
    def power_axis_V(self):
        return self.amplitude_bins_V if self.power_amplitude_bins_V is None else self.power_amplitude_bins_V

    @property
    def width_valid(self):
        shape = (len(self.amplitude_bins_V), len(self.derivative_bins_V_s))
        return np.zeros(shape, dtype=bool) if self.W is None else np.all(np.isfinite(self.W), axis=2)

    @property
    def power_valid(self):
        shape = (len(self.power_axis_V), len(self.derivative_bins_V_s))
        return np.zeros(shape, dtype=bool) if self.P is None else np.isfinite(self.P)

    def save(self, filename):
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, filename):
        # As with existing run pickles, load only trusted local files.
        with Path(filename).open("rb") as stream:
            result = pickle.load(stream)
        if not isinstance(result, cls) or result.format_version != FORMAT_VERSION:
            raise ValueError("Not a supported paper-style characterization bundle")
        return result


def separate_characterization_matrices(bundle):
    """Two native-grid views of ONE characterization, without simulation or rebinning."""
    width = replace(bundle, P=None, power_bins_W=None, power_histogram=None, power_amplitude_bins_V=None)
    power = replace(bundle, amplitude_bins_V=bundle.power_axis_V, width_bins_V=None, W=None, W1x=None, W1xs=None, frequency_bins_Hz=None, F1=None, F1xs=None, R1=None, R1xs=None, C1=None, C1xs=None, cancellation_slope_V_s=np.full(len(bundle.power_axis_V), np.nan), power_amplitude_bins_V=None)
    return width, power


@dataclass
class DatasetPMF:
    amplitude_bins_V: np.ndarray
    derivative_bins_V_s: np.ndarray
    D1: np.ndarray
    duration_s: float
    coverage: float
    report: list[str] = field(default_factory=list)


def compute_D1(recordings, amplitude_bins_V, derivative_bins_V_s):
    """Pool occupied time, not per-record PMFs; use interval-midpoint V and ΔV/Δt.

    Out-of-domain time is reported, not silently renormalized out of the dataset.
    Irregularly sampled recordings are supported; input filtering is left unchanged.
    """
    V = uniform_axis(amplitude_bins_V, "Amplitude")
    DV = increasing_axis(derivative_bins_V_s, "Derivative")
    if isinstance(recordings, Timeseries):
        recordings = [recordings]
    counts = np.zeros((len(V), len(DV)))
    duration = 0.0
    for series in recordings:
        t, x = np.asarray(series.time, dtype=float), np.asarray(series.data, dtype=float)
        if t.ndim != 1 or x.shape != t.shape or len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)) or np.any(np.diff(t) <= 0):
            raise ValueError("D1 requires matching finite data/time arrays and strictly increasing time")
        dt = np.diff(t)
        counts += np.histogram2d(0.5 * (x[:-1] + x[1:]), np.diff(x) / dt, bins=(implicit_edges(V), implicit_edges(DV)), weights=dt)[0]
        duration += float(np.sum(dt))
    if duration <= 0:
        raise ValueError("D1 needs at least one nonempty recording")
    coverage = float(counts.sum() / duration)
    report = ["D1 uses interval-midpoint amplitude, forward interval derivative, and duration weighting; no additional filtering."]
    if coverage < 1 - 1e-10:
        report.append(f"{1 - coverage:.3%} of recording time is outside the selected V,V' domain; D1 retains total-duration normalization.")
    return DatasetPMF(V, DV, counts / duration, duration, coverage, report)


def _voltage(t, start, slope, settling):
    return start + slope * np.maximum(np.asarray(t) - settling, 0.0)


def validate_characterization_budget(derivative_bins_V_s, simulation_frequency_Hz, full_scale_V, settling_time_s, dc_max_duration_s, max_samples_per_run):
    """Check the longest ramp/DC hold before any characterization run is started."""
    slopes = np.abs(np.asarray(derivative_bins_V_s, dtype=float))
    moving = slopes[slopes > 0]
    span = float(full_scale_V[1] - full_scale_V[0])
    if not np.isfinite(simulation_frequency_Hz) or simulation_frequency_Hz <= 0 or not np.isfinite(span) or span <= 0 or not np.all(np.isfinite(slopes)) or not np.isfinite(settling_time_s) or not np.isfinite(dc_max_duration_s) or settling_time_s < 0 or dc_max_duration_s <= 0:
        raise ValueError("Characterization needs finite slopes, positive frequency/span/DC duration and nonnegative settling")
    if not np.isfinite(max_samples_per_run) or int(max_samples_per_run) != max_samples_per_run or max_samples_per_run < 2:
        raise ValueError("max_samples_per_run must be an integer >= 2")
    ramp_duration_s = span / moving.min() if len(moving) else 0.0
    required = int(np.ceil((settling_time_s + max(ramp_duration_s, dc_max_duration_s)) * simulation_frequency_Hz)) + 1
    if required > max_samples_per_run:
        raise ValueError(f"Characterization needs up to {required:,} samples per sweep, exceeding max_samples_per_run={max_samples_per_run:,}; raise MAX_CHARACTERIZATION_SAMPLES_PER_RUN before starting any sweeps")
    return required


def _simulate(adc, start, slope, duration, fs, settling, seed, stop_after_two, max_samples, *, return_power=False, return_input=False, power_parameters=None):
    """Use existing LC circuit equations at exact numerical timesteps, without run files."""
    samples = int(np.ceil(duration * fs))
    if samples + 1 > max_samples:
        raise RuntimeError(f"needs {samples + 1} simulation samples, exceeding max_samples_per_run={max_samples}; increase the limit or narrow the sweep")
    model = deepcopy(adc)
    if not return_power:
        model.power_parameters = None  # Width characterization must not depend on power settings.
    elif power_parameters is not None:
        model.power_parameters = power_parameters
    model.verbose = False
    model.reset()
    model.comps.noise.seed = int(seed)
    model.comps.noise.reset()
    source = Timeseries("characterization", time=[0.0, duration], data=[start, start + slope * max(0.0, duration - settling)], f_Hz=fs)
    model.load_input_signal(source)
    fixed_rate = model.sampling_kind == "fixed_rate"
    if fixed_rate:
        period = 1.0 / model.dp.sampling_frequency_Hz
        # Observe complete conversion periods: stopping exactly at the second sample
        # would bias mean power according to the phase of the settling boundary.
        if stop_after_two:
            duration = min(duration, settling + 2 * period)
        clock_times = np.arange(int(np.floor(duration / period)) + 1) * period
        clock = set(clock_times)
        times = np.unique(np.concatenate((np.minimum(np.arange(int(np.ceil(duration * fs)) + 1) / fs, duration), clock_times)))
        for t in times:
            voltage = float(_voltage(t, start, slope, settling))
            if t in clock:
                model.sample(float(t), voltage)
            else:
                model.record_power(float(t), voltage)
        events = np.asarray(model.sample_times_s, dtype=float)
        result = (duration, events[(events > settling) & (events < duration)], None)
        if return_power:
            result += (model.power_trace,)
        if return_input:
            result += ((times, _voltage(times, start, slope, settling)),)
        return result

    # Initialize the held state, rather than counting the reset-to-input step as data.
    if model.dp.res_gen_type == RES_GEN_TYPE.RETURN_TO_VM:
        if float(model.dp.e_l_discharge_tau_s) <= 0:
            raise ValueError("S/H retention time must be positive; use np.inf for no decay")
        model.comps.snh.out_V = start
        model.comps.e_l.v0_V = start
        model.lvl_V = start
    control_t = [0.0, duration] if settling == 0 else [0.0, settling, duration]
    model.comps.Vin = Source_V(np.asarray(control_t), _voltage(control_t, start, slope, settling))
    up = dn = 0
    model._power_step_s = 1.0 / fs
    after_settling = 0
    input_time, input_values = [], []
    for index in range(samples + 1):
        t = min(index / fs, duration)
        previous_count = len(model.eb_txs_s)
        residue = model.residue_generation(t, up, dn)
        up, dn = model.comparison(t, residue)
        if return_input:
            input_time.append(t)
            input_values.append(model.comps.Vin.out_V)
        if t > settling:
            after_settling += len(model.eb_txs_s) - previous_count
        if stop_after_two and after_settling >= 2:
            duration = t
            break
    events = np.asarray(model.eb_txs_s, dtype=float)
    mask = events > settling
    result = (duration, events[mask], model.get_eb_dirs()[mask])
    if return_power:
        result += (model.power_trace,)
    if return_input:
        result += ((np.asarray(input_time), np.asarray(input_values)),)
    return result


def crossing_intervals(events_s, ramp_start_V, slope_V_s, ramp_start_s, input_time_s, input_values_V):
    """One sample per complete interval; the first crossing is only its time/amplitude anchor."""
    events = np.asarray(events_s, dtype=float)
    dt = np.diff(events)
    if np.any(dt <= 0):
        raise ValueError("Characterization crossing times must be strictly increasing")
    if len(events) < 2:
        return np.array([]), np.array([]), dt, dt, dt
    widths = abs(slope_V_s) * dt
    anchor = ramp_start_V + slope_V_s * (events[0] - ramp_start_s)
    amplitudes_x = anchor + np.sign(slope_V_s) * np.cumsum(widths)
    amplitudes_xs = np.interp(events[1:], input_time_s, input_values_V)
    return amplitudes_x, amplitudes_xs, widths, 1.0 / dt, dt


def amplitude_cell_indices(amplitudes_V, amplitude_bins_V):
    """Right-edge convention with roundoff snapping, shared by W/F/R assignment."""
    amplitudes = np.asarray(amplitudes_V, dtype=float).copy()
    edges = implicit_edges(amplitude_bins_V)
    for edge in edges:
        amplitudes[np.isclose(amplitudes, edge, rtol=0, atol=1e-12)] = edge
    indices = np.searchsorted(edges, amplitudes, side="right") - 1
    indices[amplitudes == edges[-1]] = len(amplitude_bins_V) - 1
    return indices


def interval_histogram(amplitudes_V, slope_indices, values, amplitude_bins_V, slopes_n, value_bins=None, bins_n=127):
    """Each interval votes in exactly ONE operating-point/value box, with weight one."""
    amplitudes, indices, values = np.asarray(amplitudes_V), np.asarray(slope_indices), np.asarray(values)
    if value_bins is None:
        if int(bins_n) != bins_n or bins_n < 2:
            raise ValueError("Histogram resolution must be an integer >= 2")
        low, high = (float(values.min()), float(values.max())) if len(values) else (1e-9, 2e-9)
        padding = max((high - low) * 1e-6, high * 1e-6, 1e-15)
        low, high = max(np.nextafter(0.0, 1.0), low - padding), high + padding
        step = (high - low) / bins_n
        value_bins = low + (np.arange(bins_n) + .5) * step
    else:
        value_bins = uniform_axis(value_bins, "Interval value")
        if value_bins[0] <= 0:
            raise ValueError("Interval histogram centers must be positive")
    i = amplitude_cell_indices(amplitudes, amplitude_bins_V)
    edges = implicit_edges(value_bins)
    k = np.searchsorted(edges, values, side="right") - 1
    k[values == edges[-1]] = len(value_bins) - 1
    occupied = (i >= 0) & (i < len(amplitude_bins_V))
    supported = occupied & (k >= 0) & (k < len(value_bins))
    counts = np.zeros((len(amplitude_bins_V), slopes_n, len(value_bins)))
    np.add.at(counts, (i[supported], indices[supported].astype(int), k[supported]), 1.0)
    total = counts.sum(axis=2, keepdims=True)
    pmf = np.divide(counts, total, out=np.full_like(counts, np.nan), where=total > 0)
    # A restricted value axis must not silently truncate and renormalize a cell.
    outside = occupied & ~supported
    pmf[i[outside], indices[outside].astype(int)] = np.nan
    return value_bins, pmf, int(outside.sum())


def rate_matrix(amplitudes_V, slope_indices, intervals_s, amplitude_bins_V, slopes_n):
    """C1 = interval count / accumulated interval duration, never mean(1/Δt)."""
    amplitudes, indices, dt = np.asarray(amplitudes_V), np.asarray(slope_indices), np.asarray(intervals_s)
    i = amplitude_cell_indices(amplitudes, amplitude_bins_V)
    valid = (i >= 0) & (i < len(amplitude_bins_V))
    count = np.zeros((len(amplitude_bins_V), slopes_n))
    duration = np.zeros_like(count)
    np.add.at(count, (i[valid], indices[valid].astype(int)), 1)
    np.add.at(duration, (i[valid], indices[valid].astype(int)), dt[valid])
    return np.divide(count, duration, out=np.full_like(count, np.nan), where=duration > 0)


def _power_histogram(trace, start_s, stop_s, start_V, slope_V_s, V, power_bins_W):
    """Bin native simulated power by elapsed time and ramp operating point."""
    time, power = crop_power_trace(trace.time_s, trace.power_W, start_s, stop_s)
    # Split at amplitude edges too, so narrow amplitude bins do not lose exposure.
    if slope_V_s != 0:
        crossings = start_s + (implicit_edges(V) - start_V) / slope_V_s
        extra = crossings[(crossings > start_s) & (crossings < stop_s)]
        refined = np.unique(np.concatenate((time, extra)))
        indices = np.clip(np.searchsorted(time, refined, side="right") - 1, 0, len(time) - 1)
        power, time = power[indices], refined
    dt = np.diff(time)
    amplitude = start_V + slope_V_s * (0.5 * (time[:-1] + time[1:]) - start_s)
    counts = np.histogram2d(amplitude, power[:-1], bins=(implicit_edges(V), implicit_edges(power_bins_W)), weights=dt)[0]
    dwell = np.histogram(amplitude, bins=implicit_edges(V), weights=dt)[0]
    energy = np.histogram(amplitude, bins=implicit_edges(V), weights=dt * power[:-1])[0]
    if not np.allclose(counts.sum(axis=1), dwell, rtol=1e-9, atol=1e-14):
        raise ValueError("Power bins do not cover the native simulated power")
    return counts, dwell, energy


def _time_in_cells(V, start, stop, duration):
    edges = implicit_edges(V)
    if start == stop:
        result = np.zeros(len(V))
        index = np.searchsorted(edges, start, side="right") - 1
        if start == edges[-1]:
            index = len(V) - 1
        if 0 <= index < len(V):
            result[index] = duration
        return result
    low, high = sorted((start, stop))
    return np.maximum(0.0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low)) * duration / (high - low)


def _path_energy(V, start, stop, duration, power):
    """Exact integration of piecewise-linear idle power on a monotonic path."""
    times = _time_in_cells(V, start, stop, duration)
    if start == stop:
        return times, times * float(power.idle(start))
    low, high = sorted((start, stop))
    partition = np.unique(np.concatenate(([low, high], implicit_edges(V), power.idle_amplitudes_V)))
    partition = partition[(partition >= low) & (partition <= high)]
    mid = 0.5 * (partition[:-1] + partition[1:])
    weights = np.diff(partition) * duration / (high - low)
    energy = np.histogram(mid, bins=implicit_edges(V), weights=weights * power.idle(mid))[0]
    return times, energy


def _interpolate_supported(source_V, values, target_V):
    """Linear interpolation only between adjacent valid measurements; no gap bridging."""
    output = np.full(len(target_V), np.nan)
    for i, target in enumerate(target_V):
        exact = np.flatnonzero(np.isclose(source_V, target, rtol=0, atol=1e-12))
        if len(exact):
            output[i] = values[exact[0]]
            continue
        right = np.searchsorted(source_V, target)
        if 0 < right < len(source_V) and np.all(np.isfinite(values[right - 1:right + 1])):
            output[i] = np.interp(target, source_V[right - 1:right + 1], values[right - 1:right + 1])
    return output


def _width_histogram(observations, V, DV, width_bins_V, bins_n):
    """Legacy overlap accumulator retained only for FR static transfer intervals."""
    if width_bins_V is None:
        if int(bins_n) != bins_n or bins_n < 2:
            raise ValueError("width_bins_n must be an integer >= 2")
        widths = np.asarray([row[2] for row in observations])
        if len(widths):
            low, high = float(widths.min()), float(widths.max())
            padding = max((high - low) * 1e-6, high * 1e-6, 1e-15)
            low, high = max(np.nextafter(0.0, 1.0), low - padding), high + padding
        else:
            low, high = 1e-9, 2e-9
        # Uniform centers, with all observed widths inside their implicit edges.
        step = (high - low) / bins_n
        widths = low + (np.arange(bins_n) + 0.5) * step
    else:
        widths = uniform_axis(width_bins_V, "Width")
        if widths[0] <= 0:
            raise ValueError("Width bin centers must be positive")
    W = np.zeros((len(V), len(DV), len(widths)))
    outside = 0
    edges = implicit_edges(widths)
    for cells, j, width in observations:
        m = np.searchsorted(edges, width, side="right") - 1
        if width == edges[-1]:
            m = len(widths) - 1
        if 0 <= m < len(widths):
            W[:, j, m] += cells
        else:
            outside += 1
    mass = W.sum(axis=2, keepdims=True)
    W = np.divide(W, mass, out=np.full_like(W, np.nan), where=mass > 0)
    if outside:
        for cells, j, width in observations:
            if width < edges[0] or width > edges[-1]:
                W[cells > 0, j] = np.nan
    return widths, W, outside


def characterize_adc(adc, amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=None, *, power_amplitude_bins_V=None, include_widths=True, include_power=True, power_parameters=None, width_bins_V=None, width_bins_n=127, frequency_bins_Hz=None, frequency_bins_n=1025, power_bins_W=None, power_bins_n=1025, settling_time_s=0.001, dc_max_duration_s=0.1, max_samples_per_run=250_000, base_seed=0, progress=False, observation_callback=None):
    """Characterize one converter with full-scale signed ramps and bounded DC holds.

    W1x/W1xs and F1/F1xs are count-normalized within each operating-point cell.
    R1/R1xs globally normalize F1/fₓ; C1/C1xs store reciprocal mean raw interval.
    W aliases W1x for plotting compatibility.
    P retains native mean power; power_histogram stores instantaneous-power PMFs.
    Each ramp/hold is simulated once. Width intervals and native power from that
    same run are post-processed on their independently specified amplitude grids.
    Cancellation is a local circuit-law estimate, interpolated from DC amplitudes;
    it is not inferred as an exact zero-rate boundary from finite noisy records.
    progress=True updates one terminal line; a callable receives (completed, total, label).
    observation_callback optionally receives each successful raw sweep as keyword
    arguments for independent validation. It must not mutate the observations.
    """
    V = uniform_axis(amplitude_bins_V, "Amplitude")
    PV = V if power_amplitude_bins_V is None else uniform_axis(power_amplitude_bins_V, "Power amplitude")
    DV = increasing_axis(derivative_bins_V_s, "Derivative")
    full_scale = np.asarray(full_scale_V, dtype=float)
    if full_scale.shape != (2,) or not np.all(np.isfinite(full_scale)) or full_scale[1] <= full_scale[0]:
        raise ValueError("full_scale_V must be [min_voltage, max_voltage]")
    if full_scale[0] < adc.dp.Vss_V or full_scale[1] > adc.dp.Vdd_V:
        raise ValueError("Characterization full scale must be inside the ADC supply/input range")
    fs = float(simulation_frequency_Hz)
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(runs_n) or int(runs_n) != runs_n or runs_n < 1:
        raise ValueError("Simulation frequency must be positive and runs_n a positive integer")
    if not np.isfinite(settling_time_s) or settling_time_s < 0 or not np.isfinite(dc_max_duration_s) or dc_max_duration_s <= 0:
        raise ValueError("Settling time must be nonnegative and DC observation duration positive")
    if int(max_samples_per_run) != max_samples_per_run or max_samples_per_run < 2:
        raise ValueError("max_samples_per_run must be an integer >= 2")
    if int(base_seed) != base_seed or base_seed < 0:
        raise ValueError("base_seed must be a nonnegative integer")
    if not include_widths and not include_power:
        raise ValueError("Request at least one characterization matrix")
    if include_widths and width_bins_V is not None:
        width_bins_V = uniform_axis(width_bins_V, "Width")
        if width_bins_V[0] <= 0:
            raise ValueError("Width bin centers must be positive")
    dc = V.copy() if dc_values_V is None else np.asarray(dc_values_V, dtype=float)
    if dc.ndim != 1 or len(dc) == 0 or not np.all(np.isfinite(dc)) or np.any(np.diff(dc) <= 0):
        raise ValueError("DC amplitudes must be finite and strictly increasing (not necessarily uniform)")
    if np.any(dc < adc.dp.Vss_V) or np.any(dc > adc.dp.Vdd_V):
        raise ValueError("DC amplitudes must be inside the ADC supply/input range")
    power = power_parameters if power_parameters is not None else getattr(adc, "power_parameters", None)
    if include_power:
        if power is None:
            raise ValueError("Power characterization requires explicit behavioral PowerParameters")
        power.validate()
        if np.any(PV < adc.dp.Vss_V) or np.any(PV > adc.dp.Vdd_V):
            raise ValueError("Power amplitude centers must be inside the ADC supply/input range")
        power.idle([min(full_scale[0], dc[0], PV[0]), max(full_scale[1], dc[-1], PV[-1])])
    fixed_rate = adc.sampling_kind == "fixed_rate"
    if fixed_rate and fs < adc.dp.sampling_frequency_Hz:
        raise ValueError("Simulation frequency must resolve the fixed-rate conversion clock")
    power_counts = None
    if include_power:
        pulse_duration_s = adc.dp.conversion_time_s if fixed_rate else max(adc.dp.loop_delay_s, 1.0 / fs)
        event_energy = power.conversion_energy_J if fixed_rate else power.crossing_energy_J
        if power_bins_W is None:
            if int(power_bins_n) != power_bins_n or power_bins_n < 2:
                raise ValueError("power_bins_n must be an integer >= 2")
            overlap = 1 if fixed_rate else int(np.ceil(pulse_duration_s * fs)) + 1
            maximum = max(power.idle_power_W) + overlap * event_energy / pulse_duration_s
            power_bins_W = np.linspace(0.0, max(maximum * (1 + 1e-9), 1e-15), int(power_bins_n))
        else:
            power_bins_W = uniform_axis(power_bins_W, "Power")
            if power_bins_W[0] < 0:
                raise ValueError("Power centers must be nonnegative")
        power_counts = np.zeros((len(PV), len(DV), len(power_bins_W)))
    observations = []
    interval_samples = []  # amplitude_x, amplitude_xs, slope index, w, 1/Δt, Δt.
    dc_zero_activity = []
    report = ["LC W1x/W1xs and F1/F1xs use one vote per complete crossing interval in exactly one amplitude cell; each cell is normalized independently. Undefined cells are NaN."]
    if not fixed_rate:
        for label, delay in (("loop delay", adc.dp.loop_delay_s), ("comparator time constant", adc.dp.cmp_tau_s)):
            if delay > 0 and fs * delay < 5:
                report.append(f"Numerical resolution warning: {label} spans only {fs * delay:g} timesteps; repeat at higher simulation frequency to check convergence.")
    energy = np.zeros((len(PV), len(DV)))
    exposure = np.zeros_like(energy)
    # Measure power directly at every target amplitude, rather than inventing DC
    # variance by mixing histograms from different idle voltages.
    measured_dc = np.unique(np.concatenate((dc, PV))) if include_power else dc
    seeds = []
    stimulus = 0
    zero_index = np.flatnonzero(np.isclose(DV, 0.0, rtol=0, atol=1e-12))
    total_runs = (len(DV) - len(zero_index) + len(measured_dc)) * int(runs_n)
    completed_runs = 0
    failed_runs = 0
    progress_width = 0

    def update_progress(label):
        nonlocal progress_width
        if callable(progress):
            progress(completed_runs, total_runs, label)
        elif progress:
            text = f"{adc.name}: {100 * completed_runs / total_runs:6.2f}% | {completed_runs}/{total_runs} | {label}"
            progress_width = max(progress_width, len(text))
            print("\r" + text.ljust(progress_width), end="", flush=True)

    for j, slope in enumerate(DV):
        if len(zero_index) and j == zero_index[0]:
            continue
        start = full_scale[0] if slope > 0 else full_scale[1]
        duration = settling_time_s + (full_scale[1] - full_scale[0]) / abs(slope)
        for repetition in range(int(runs_n)):
            seed = int(np.random.SeedSequence([int(base_seed), stimulus, repetition]).generate_state(1)[0])
            seeds.append(seed)
            label = f"slope={slope:g} V/s, run={repetition + 1}"
            update_progress(label)
            try:
                result = _simulate(adc, start, slope, duration, fs, settling_time_s, seed, False, max_samples_per_run, return_power=include_power, return_input=(include_widths and not fixed_rate) or observation_callback is not None, power_parameters=power)
                end, events, directions = result[:3]
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                failed_runs += 1
                report.append(f"{label}: {type(exc).__name__}: {exc}; matrices left unsupported for this run.")
                continue
            finally:
                completed_runs += 1
                update_progress(label)
            stop = float(_voltage(end, start, slope, settling_time_s))
            if observation_callback is not None:
                observation_callback(start_V=float(start), slope_V_s=float(slope), settling_time_s=settling_time_s, end_s=end, seed=seed, repetition=repetition, events_s=events.copy(), directions=None if directions is None else directions.copy(), input_time_s=result[-1][0].copy(), input_values_V=result[-1][1].copy(), power_trace=deepcopy(result[3]) if include_power else None)
            if include_power:
                counts, dwell, measured_energy = _power_histogram(result[3], settling_time_s, end, start, slope, PV, power_bins_W)
                power_counts[:, j] += counts
                energy[:, j] += measured_energy
                exposure[:, j] += dwell
            if fixed_rate:
                if include_widths:
                    boundaries = np.concatenate(([adc.dp.Vss_V], adc.transition_voltages_V, [adc.dp.Vdd_V]))
                    for left, right in zip(boundaries[:-1], boundaries[1:]):
                        low, high = max(left, full_scale[0]), min(right, full_scale[1])
                        if high > low:
                            observations.append((_time_in_cells(V, low, high, (high - low) / abs(slope)), j, right - left))
            else:
                if len(events) < 2:
                    report.append(f"{label}: fewer than two crossings during {end - settling_time_s:g} s; no complete width interval.")
                if include_widths:
                    amplitude_x, amplitude_xs, widths_run, frequencies, intervals = crossing_intervals(events, start, slope, settling_time_s, *result[-1])
                    interval_samples.extend(zip(amplitude_x, amplitude_xs, np.full(len(intervals), j), widths_run, frequencies, intervals))
        stimulus += 1

    # Fixed-duration DC observations avoid activity-dependent stopping bias.
    for i, voltage in enumerate(measured_dc):
        for repetition in range(int(runs_n)):
            seed = int(np.random.SeedSequence([int(base_seed), stimulus + i, repetition]).generate_state(1)[0])
            seeds.append(seed)
            label = f"DC={voltage:g} V, run={repetition + 1}"
            update_progress(label)
            try:
                result = _simulate(adc, voltage, 0.0, settling_time_s + dc_max_duration_s, fs, settling_time_s, seed, False, max_samples_per_run, return_power=include_power, return_input=observation_callback is not None, power_parameters=power)
                end, events, _ = result[:3]
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                failed_runs += 1
                report.append(f"{label}: {type(exc).__name__}: {exc}; measurement unavailable.")
                continue
            finally:
                completed_runs += 1
                update_progress(label)
            if len(events) < 2:
                report.append(f"{label}: only {len(events)} crossings in {end - settling_time_s:g} s (target >=2); finite observation does not prove zero activity.")
            if observation_callback is not None:
                observation_callback(start_V=float(voltage), slope_V_s=0.0, settling_time_s=settling_time_s, end_s=end, seed=seed, repetition=repetition, events_s=events.copy(), directions=None if result[2] is None else result[2].copy(), input_time_s=result[-1][0].copy(), input_values_V=result[-1][1].copy(), power_trace=deepcopy(result[3]) if include_power else None)
            if include_widths and not fixed_rate and len(zero_index):
                intervals = np.diff(events)
                interval_samples.extend((voltage, voltage, int(zero_index[0]), 0.0, 1.0 / dt, dt) for dt in intervals)
                if len(events) == 0:
                    dc_zero_activity.append(voltage)
            if include_power and len(zero_index) and np.any(np.isclose(PV, voltage, rtol=0, atol=1e-12)):
                counts, dwell, measured_energy = _power_histogram(result[3], settling_time_s, end, voltage, 0.0, PV, power_bins_W)
                j = zero_index[0]
                power_counts[:, j] += counts
                exposure[:, j] += dwell
                energy[:, j] += measured_energy

    W = widths = W1xs = F1 = F1xs = R1 = R1xs = C1 = C1xs = None
    if include_widths:
        if fixed_rate and len(zero_index):
            # Static transfer intervals remain defined at DC. Include them before
            # choosing common width support, even if no ramp simulation succeeded.
            boundaries = np.concatenate(([adc.dp.Vss_V], adc.transition_voltages_V, [adc.dp.Vdd_V]))
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                low, high = max(left, full_scale[0]), min(right, full_scale[1])
                if high > low:
                    observations.append((_time_in_cells(V, low, high, high - low), int(zero_index[0]), right - left))
        if fixed_rate:
            widths, W, outside = _width_histogram(observations, V, DV, width_bins_V, width_bins_n)
            W1xs = W.copy()
            clock = adc.dp.sampling_frequency_Hz
            frequency_bins_Hz = np.array([clock * (1 - 1e-6), clock, clock * (1 + 1e-6)]) if frequency_bins_Hz is None else uniform_axis(frequency_bins_Hz, "Frequency")
            clock_bin = np.searchsorted(implicit_edges(frequency_bins_Hz), clock, side="right") - 1
            if clock == implicit_edges(frequency_bins_Hz)[-1]:
                clock_bin = len(frequency_bins_Hz) - 1
            if not 0 <= clock_bin < len(frequency_bins_Hz):
                raise ValueError("Frequency bins must cover the fixed-rate conversion clock")
            F1 = np.zeros((len(V), len(DV), len(frequency_bins_Hz)))
            F1[:, :, clock_bin] = 1
            F1xs = F1.copy()
            C1 = np.full((len(V), len(DV)), clock)
            C1xs = C1.copy()
        else:
            samples = np.asarray(interval_samples, dtype=float).reshape(-1, 6)
            moving = samples[:, 3] > 0
            widths, W, outside = interval_histogram(samples[moving, 0], samples[moving, 2], samples[moving, 3], V, len(DV), width_bins_V, width_bins_n)
            _, W1xs, outside_xs = interval_histogram(samples[moving, 1], samples[moving, 2], samples[moving, 3], V, len(DV), widths)
            frequency_bins_Hz, F1, outside_f = interval_histogram(samples[:, 0], samples[:, 2], samples[:, 4], V, len(DV), frequency_bins_Hz, frequency_bins_n)
            _, F1xs, outside_fxs = interval_histogram(samples[:, 1], samples[:, 2], samples[:, 4], V, len(DV), frequency_bins_Hz)
            C1 = rate_matrix(samples[:, 0], samples[:, 2], samples[:, 5], V, len(DV))
            C1xs = rate_matrix(samples[:, 1], samples[:, 2], samples[:, 5], V, len(DV))
            if len(zero_index):
                for voltage in dc_zero_activity:
                    exact = np.flatnonzero(np.isclose(V, voltage, rtol=0, atol=1e-12))
                    for rates in [C1, C1xs]:
                        cells = exact[~np.isfinite(rates[exact, zero_index[0]])]
                        rates[cells, zero_index[0]] = 0.0
            if outside_xs or outside_f or outside_fxs:
                report.append(f"Restricted histogram support: W1xs={outside_xs}, F1={outside_f}, F1xs={outside_fxs} excluded samples; affected cells are invalidated, not silently renormalized.")
        R1 = inverse_frequency_distribution(F1, frequency_bins_Hz)
        R1xs = inverse_frequency_distribution(F1xs, frequency_bins_Hz)
        report.append("R1/R1xs divide F1/F1xs by fₓ and normalize globally across all supported amplitude/slope/frequency entries, not per cell. C1/C1xs retain reciprocal mean raw interval in Hz.")
        if not observations and not interval_samples and width_bins_V is None:
            report.append("No valid width observations: the automatic width axis is only a placeholder; every W cell is undefined.")
        if outside:
            report.append(f"{outside} measured width intervals lie outside the requested width bins; affected cells are invalidated rather than renormalized.")
        for j, slope in enumerate(DV):
            if len(zero_index) and j == zero_index[0]:
                continue
            missing = V[~np.all(np.isfinite(W[:, j]), axis=1)]
            if len(missing):
                report.append(f"slope={slope:g} V/s: no supported width PMF at amplitudes {missing.tolist()} V; no interpolation through missing/cancellation states.")
    P = None
    power_histogram = None
    if include_power:
        P = np.divide(energy, exposure, out=np.full_like(energy, np.nan), where=exposure > 0)
        power_histogram = np.divide(power_counts, exposure[:, :, None], out=np.full_like(power_counts, np.nan), where=exposure[:, :, None] > 0)
        if not len(zero_index):
            report.append("Derivative centers do not contain zero: DC sweeps ran, but their power has no output column. Include a zero-slope center to retain DC power.")
        if np.any(~np.isfinite(P)):
            report.append(f"P has {np.count_nonzero(~np.isfinite(P))} unsupported cells; no power distribution is interpolated through a missing measurement.")
        report.append("P is the native simulated mean power; power_histogram contains time-conditioned instantaneous-power PMFs. Histogram-center moments have finite power-bin quantization error. DC power is measured directly at all target amplitudes; finite holds are not stopped at the second event. " + power.description)
        report.append(f"Behavioral power uses rectangular {pulse_duration_s:g} s pulses of {event_energy:g} J, plus numerical-step-held idle power. Pulses are emitted online; in-record energy includes boundary clipping and carry-in, not whole-event counting.")

    if fixed_rate:
        cancellation = np.full(len(V), np.nan)
        report.append("FR W describes static quantizer intervals, not voltage movement between clocked samples. Endpoint codes have half-width intervals under endpoint-spanning reconstruction. Input noise affects sampled codes, not this static transfer-width definition. Cancellation is not applicable; DC targets two conversions, not two code changes.")
    else:
        cancellation = _interpolate_supported(dc, adc.local_level_velocity_V_s(dc), V)
        if np.any(~np.isfinite(cancellation)):
            report.append(f"Cancellation estimate is unsupported at amplitudes {V[~np.isfinite(cancellation)].tolist()} V; DC-point interpolation does not extrapolate.")
        report.append("DC width is undefined: |input slope|*interval=0 even when leakage/noise causes crossings. No separate decay dataset is stored.")
        report.append("Cancellation is the local circuit-law estimate V'=dVlevel/dt just after initialization/update, linearly interpolated from DC amplitudes, not an experimentally proven no-event boundary. Noise may still generate events; analog history can move this locus.")
    settings = {
        "format_version": FORMAT_VERSION, "adc_parameters": asdict(adc.dp), "sampling_kind": adc.sampling_kind,
        "simulation_frequency_Hz": fs, "runs_n": int(runs_n), "full_scale_V": full_scale.tolist(), "dc_values_V": dc.tolist(),
        "settling_time_s": settling_time_s, "dc_max_duration_s": dc_max_duration_s, "max_samples_per_run": max_samples_per_run,
        "base_seed": int(base_seed), "noise_seeds": seeds, "power_parameters": None if not include_power else asdict(power),
        "failed_runs": failed_runs,
        "width_conditioning": "static_transfer" if fixed_rate else "interval_count", "amplitude_conditioning": "static_interval_overlap" if fixed_rate else "crossing_endpoint", "cancellation_method": "not_applicable" if fixed_rate else "local_circuit_law_interpolated",
        "power_bins_W": None if not include_power else power_bins_W.tolist(), "power_dc_values_V": measured_dc.tolist(),
        "power_pulse_duration_s": None if not include_power else pulse_duration_s,
        "amplitude_bins_V": V.tolist(), "power_amplitude_bins_V": PV.tolist(), "shared_sweeps": True,
        "frequency_bins_Hz": None if not include_widths else frequency_bins_Hz.tolist(), "width_variants": ["x", "xs"], "primary_width_variant": "x", "R1_definition": "globally_normalized_F1_over_frequency", "C1_definition": "reciprocal_mean_measured_interval",
    }
    if progress and not callable(progress):
        update_progress("done")
        print(flush=True)
    return CharacterizationBundle(adc.name, V, DV, widths, W, P, cancellation, report, settings, power_bins_W=power_bins_W if include_power else None, power_histogram=power_histogram, power_amplitude_bins_V=PV if include_power else None, W1x=W, W1xs=W1xs, frequency_bins_Hz=frequency_bins_Hz if include_widths else None, F1=F1, F1xs=F1xs, R1=R1, R1xs=R1xs, C1=C1, C1xs=C1xs)
