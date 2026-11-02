"""Paper-style D1, time-conditioned W1, and mean P1, separate from legacy caches.

All stored axes are uniformly spaced bin centers. No bin edges are persisted.
DC uses the same sweep engine but cannot define a positive input-excursion width.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
import pickle
import numpy as np

from adc.adc import RES_GEN_TYPE, Source_V
from tools.timeseries import Timeseries


FORMAT_VERSION = 1


def uniform_axis(values, name):
    axis = np.asarray(values, dtype=float)
    if axis.ndim != 1 or len(axis) < 2 or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} needs at least two finite bin centers")
    step = np.diff(axis)
    if np.any(step <= 0) or not np.allclose(step, step[0], rtol=1e-7, atol=1e-12 * max(1.0, abs(step[0]))):
        raise ValueError(f"{name} must be strictly increasing and uniformly spaced")
    return axis.copy()


def implicit_edges(axis):
    half_step = 0.5 * (axis[1] - axis[0])
    return np.concatenate((axis - half_step, [axis[-1] + half_step]))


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

    @property
    def width_valid(self):
        shape = (len(self.amplitude_bins_V), len(self.derivative_bins_V_s))
        return np.zeros(shape, dtype=bool) if self.W is None else np.all(np.isfinite(self.W), axis=2)

    @property
    def power_valid(self):
        shape = (len(self.amplitude_bins_V), len(self.derivative_bins_V_s))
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
    DV = uniform_axis(derivative_bins_V_s, "Derivative")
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


def _simulate(adc, start, slope, duration, fs, settling, seed, stop_after_two, max_samples):
    """Use existing LC circuit equations at exact numerical timesteps, without run files."""
    samples = int(np.ceil(duration * fs))
    if samples + 1 > max_samples:
        raise RuntimeError(f"needs {samples + 1} simulation samples, exceeding max_samples_per_run={max_samples}; increase the limit or narrow the sweep")
    model = deepcopy(adc)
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
        times = np.arange(int(np.floor(duration / period)) + 1) * period
        for t in times:
            model.sample(float(t), float(_voltage(t, start, slope, settling)))
        events = np.asarray(model.sample_times_s, dtype=float)
        return duration, events[events > settling], None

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
    after_settling = 0
    for index in range(samples + 1):
        t = min(index / fs, duration)
        previous_count = len(model.eb_txs_s)
        residue = model.residue_generation(t, up, dn)
        up, dn = model.comparison(t, residue)
        if t > settling:
            after_settling += len(model.eb_txs_s) - previous_count
        if stop_after_two and after_settling >= 2:
            duration = t
            break
    events = np.asarray(model.eb_txs_s, dtype=float)
    mask = events > settling
    return duration, events[mask], model.get_eb_dirs()[mask]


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


def characterize_adc(adc, amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=None, *, include_widths=True, include_power=True, power_parameters=None, width_bins_V=None, width_bins_n=127, settling_time_s=0.001, dc_max_duration_s=0.1, max_samples_per_run=250_000, base_seed=0, progress=False):
    """Characterize one converter with full-scale signed ramps and bounded DC holds.

    W is interval-duration conditioned, P is mean supply power (never a histogram).
    Call characterize() to share sweeps, or the model's width/power-only wrappers.
    Cancellation is a local circuit-law estimate, interpolated from DC amplitudes;
    it is not inferred as an exact zero-rate boundary from finite noisy records.
    progress=True updates one terminal line; a callable receives (completed, total, label).
    """
    V = uniform_axis(amplitude_bins_V, "Amplitude")
    DV = uniform_axis(derivative_bins_V_s, "Derivative")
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
        power.idle([min(full_scale[0], dc[0]), max(full_scale[1], dc[-1])])
    fixed_rate = adc.sampling_kind == "fixed_rate"
    if fixed_rate and fs < adc.dp.sampling_frequency_Hz:
        raise ValueError("Simulation frequency must resolve the fixed-rate conversion clock")
    observations = []
    report = ["W uses interval-duration weighting; undefined cells are NaN, not zero-width or zero-probability distributions."]
    if not fixed_rate:
        for label, delay in (("loop delay", adc.dp.loop_delay_s), ("comparator time constant", adc.dp.cmp_tau_s)):
            if delay > 0 and fs * delay < 5:
                report.append(f"Numerical resolution warning: {label} spans only {fs * delay:g} timesteps; repeat at higher simulation frequency to check convergence.")
    energy = np.zeros((len(V), len(DV)))
    exposure = np.zeros_like(energy)
    dc_energy = np.zeros(len(dc))
    dc_exposure = np.zeros(len(dc))
    seeds = []
    stimulus = 0
    zero_index = np.flatnonzero(np.isclose(DV, 0.0, rtol=0, atol=1e-12))
    total_runs = (len(DV) - len(zero_index) + len(dc)) * int(runs_n)
    completed_runs = 0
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
                end, events, directions = _simulate(adc, start, slope, duration, fs, settling_time_s, seed, False, max_samples_per_run)
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                report.append(f"{label}: {type(exc).__name__}: {exc}; matrices left unsupported for this run.")
                continue
            finally:
                completed_runs += 1
                update_progress(label)
            stop = float(_voltage(end, start, slope, settling_time_s))
            if include_power:
                dwell, idle_energy = _path_energy(V, start, stop, end - settling_time_s, power)
                if fixed_rate:
                    # Average over conversion-clock phase. Counting only the few
                    # samples landing in a narrow ramp cell would falsely make a
                    # fixed-rate converter's mean power derivative-dependent.
                    dynamic_energy = dwell * adc.dp.sampling_frequency_Hz * power.conversion_energy_J
                else:
                    dynamic_energy = np.histogram(_voltage(events, start, slope, settling_time_s), bins=implicit_edges(V))[0] * power.crossing_energy_J
                energy[:, j] += idle_energy + dynamic_energy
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
                    for i in range(1, len(events)):
                        if directions[i] != directions[i - 1]:
                            continue
                        dt = events[i] - events[i - 1]
                        a, b = _voltage(events[i - 1:i + 1], start, slope, settling_time_s)
                        observations.append((_time_in_cells(V, float(a), float(b), dt), j, abs(slope) * dt))
        stimulus += 1

    # DC is a zero-slope stimulus, with the same initialization, event counting and cap.
    for i, voltage in enumerate(dc):
        for repetition in range(int(runs_n)):
            seed = int(np.random.SeedSequence([int(base_seed), stimulus + i, repetition]).generate_state(1)[0])
            seeds.append(seed)
            label = f"DC={voltage:g} V, run={repetition + 1}"
            update_progress(label)
            try:
                end, events, _ = _simulate(adc, voltage, 0.0, settling_time_s + dc_max_duration_s, fs, settling_time_s, seed, True, max_samples_per_run)
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                report.append(f"{label}: {type(exc).__name__}: {exc}; measurement unavailable.")
                continue
            finally:
                completed_runs += 1
                update_progress(label)
            if len(events) < 2:
                report.append(f"{label}: only {len(events)} crossings in {end - settling_time_s:g} s (target >=2); finite observation does not prove zero activity.")
            if include_power:
                dc_exposure[i] += end - settling_time_s
                dynamic_energy = (end - settling_time_s) * adc.dp.sampling_frequency_Hz * power.conversion_energy_J if fixed_rate else len(events) * power.crossing_energy_J
                dc_energy[i] += float(power.idle(voltage)) * (end - settling_time_s) + dynamic_energy

    W = widths = None
    if include_widths:
        if fixed_rate and len(zero_index):
            # Static transfer intervals remain defined at DC. Include them before
            # choosing common width support, even if no ramp simulation succeeded.
            boundaries = np.concatenate(([adc.dp.Vss_V], adc.transition_voltages_V, [adc.dp.Vdd_V]))
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                low, high = max(left, full_scale[0]), min(right, full_scale[1])
                if high > low:
                    observations.append((_time_in_cells(V, low, high, high - low), int(zero_index[0]), right - left))
        widths, W, outside = _width_histogram(observations, V, DV, width_bins_V, width_bins_n)
        if not observations and width_bins_V is None:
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
    if include_power:
        P = np.divide(energy, exposure, out=np.full_like(energy, np.nan), where=exposure > 0)
        if len(zero_index):
            dc_mean = np.divide(dc_energy, dc_exposure, out=np.full_like(dc_energy, np.nan), where=dc_exposure > 0)
            P[:, zero_index[0]] = _interpolate_supported(dc, dc_mean, V)
        else:
            report.append("Derivative centers do not contain zero: DC sweeps ran, but their power has no output column. Include a zero-slope center to retain DC power.")
        if np.any(~np.isfinite(P)):
            report.append(f"P has {np.count_nonzero(~np.isfinite(P))} unsupported cells; DC interpolation never extrapolates or bridges failed measurements.")
        report.append("P is mean supply power: amplitude-dependent idle energy plus actual LC crossing energy or clock-phase-averaged FR conversion energy; reversal energy Ed=0. " + power.description)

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
        "width_conditioning": "interval_duration", "amplitude_conditioning": "interval_overlap", "cancellation_method": "not_applicable" if fixed_rate else "local_circuit_law_interpolated",
    }
    if progress and not callable(progress):
        update_progress("done")
        print(flush=True)
    return CharacterizationBundle(adc.name, V, DV, widths, W, P, cancellation, report, settings)
