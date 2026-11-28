"""Exact-recording diagnostics; observed counts never enter production prediction."""

from dataclasses import replace
import numpy as np
from adc.power import crop_power_trace
from model.matrices import DatasetPMF, implicit_edges, separate_characterization_matrices, interval_histogram, rate_matrix, compute_D1
from model.weighting import get_weighted_characterization, extract_directional_rates
from model.distributions import inverse_frequency_distribution
from adc.adc import LC_ADC, RES_GEN_TYPE
from model.matrices import _simulate
from tools.timeseries import Timeseries
from signals.generator import generate_chirp
from model.reconstruction import reconstruct_adc
from model.exposure_diagnostic import characterize_exposure, predict_exposure


def moments(values, weights):
    values, weights = np.asarray(values), np.asarray(weights)
    total = weights.sum()
    if total <= 0:
        return {"mean": None, "median": None, "sigma": None}
    mean = float(np.dot(values, weights) / total)
    keep = weights > 0
    order = np.argsort(values[keep])
    ordered_values, cumulative = values[keep][order], np.cumsum(weights[keep][order])
    half = np.flatnonzero(np.isclose(cumulative, total / 2, rtol=1e-12, atol=0))
    median = .5 * (ordered_values[half[0]] + ordered_values[half[0] + 1]) if len(half) and half[0] + 1 < len(cumulative) else ordered_values[min(np.searchsorted(cumulative, total / 2), len(cumulative) - 1)]
    return {"mean": mean, "median": float(median), "sigma": float(np.sqrt(np.dot((values - mean)**2, weights) / total))}


def interval_samples(recordings):
    """Retain recording boundaries: never form an interval between repetitions."""
    rows = []
    maximum_width_error = 0.0
    for record in recordings:
        if record["slope_V_s"] == 0:
            continue
        events = record["events_s"]
        dt = np.diff(events)
        amplitude = np.interp(events, record["input_time_s"], record["input_values_V"])
        width = abs(np.diff(amplitude))
        if len(width):
            maximum_width_error = max(maximum_width_error, float(np.max(abs(width - abs(record["slope_V_s"]) * dt))))
        rows.extend(zip(amplitude[1:], np.full(len(dt), record["slope_V_s"]), width, 1 / dt, dt, record["directions"][1:]))
    return np.asarray(rows, dtype=float).reshape(-1, 6), maximum_width_error


def replay_matrices(bundle, recordings, amplitude_bins_V=None, width_bins_n=None, frequency_bins_n=None):
    """Rebin existing observations for resolution tests; no new ADC simulations."""
    samples, _ = interval_samples(recordings)
    V = bundle.amplitude_bins_V if amplitude_bins_V is None else np.asarray(amplitude_bins_V)
    j = np.searchsorted(bundle.derivative_bins_V_s, samples[:, 1])
    w, W, _ = interval_histogram(samples[:, 0], j, samples[:, 2], V, len(bundle.derivative_bins_V_s), None if width_bins_n else bundle.width_bins_V, width_bins_n or len(bundle.width_bins_V))
    f, F, _ = interval_histogram(samples[:, 0], j, samples[:, 3], V, len(bundle.derivative_bins_V_s), None if frequency_bins_n else bundle.frequency_bins_Hz, frequency_bins_n or len(bundle.frequency_bins_Hz))
    C = rate_matrix(samples[:, 0], j, samples[:, 4], V, len(bundle.derivative_bins_V_s))
    R = inverse_frequency_distribution(F, f)
    return replace(bundle, amplitude_bins_V=V, width_bins_V=w, W=W, W1x=W, W1xs=W, F1=F, F1xs=F, R1=R, R1xs=R, C1=C, C1xs=C, frequency_bins_Hz=f)


def occupancy(recordings, amplitude, slopes):
    """Analytical time PMF of the prescribed ramps within this grid's domain."""
    edges = implicit_edges(amplitude)
    dwell = np.zeros((len(amplitude), len(slopes)))
    for record in recordings:
        slope = record["slope_V_s"]
        start = record["start_V"]
        stop = start + slope * (record["end_s"] - record["settling_time_s"])
        low, high = sorted((start, stop))
        dwell[:, np.searchsorted(slopes, slope)] += np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low)) / abs(slope)
    duration = dwell.sum()
    return DatasetPMF(amplitude, slopes, dwell / duration, float(duration), 1.0)


def audit_bundle(bundle, recordings):
    """Report raw → equally binned → predicted metrics, per slope and pooled.

    Width/activity observations use the same ending-amplitude assignment as W1.
    Power and D1 use the exact time window inside their respective grid domains.
    Observed interval-duration weights below are an explicitly diagnostic oracle,
    never substituted for input D1 in get_weighted_characterization.
    """
    samples, width_error = interval_samples(recordings)
    moving = [record for record in recordings if record["slope_V_s"] != 0]
    width, power = separate_characterization_matrices(bundle)
    result = {"adc": bundle.adc_name, "maximum_ramp_width_identity_error_V": width_error, "rows": []}
    inputs = []
    duplicate_timestamps = 0
    for record in moving:
        keep = record["input_time_s"] > record["settling_time_s"]
        time = np.concatenate(([record["settling_time_s"]], record["input_time_s"][keep]))
        values = np.interp(time, record["input_time_s"], record["input_values_V"])
        duplicate_timestamps += int(np.count_nonzero(np.diff(time) == 0))
        # Record repeated simulator timestamps explicitly; zero-duration duplicate
        # input points carry no occupancy. Event observations remain untouched.
        time, unique = np.unique(time, return_index=True)
        values = values[unique]
        series = Timeseries("captured input", time=time, data=values)
        series.time, series.data = time, values
        inputs.append(series)
    numerical_D1 = compute_D1(inputs, width.amplitude_bins_V, width.derivative_bins_V_s)
    analytic_D1 = occupancy(moving, width.amplitude_bins_V, width.derivative_bins_V_s)
    result["numerical_vs_analytic_D1_max_cell_error"] = float(np.max(abs(numerical_D1.D1 / numerical_D1.coverage - analytic_D1.D1)))
    result["numerical_D1_coverage"] = numerical_D1.coverage
    result["duplicate_input_timestamps"] = duplicate_timestamps
    for slope in [*np.unique(samples[:, 1]), None]:
        selected = moving if slope is None else [record for record in moving if record["slope_V_s"] == slope]
        data = samples if slope is None else samples[samples[:, 1] == slope]
        D = {"width": occupancy(selected, width.amplitude_bins_V, width.derivative_bins_V_s), "power": occupancy(selected, power.amplitude_bins_V, power.derivative_bins_V_s)}
        W, P, F, R = get_weighted_characterization(D, width, power)
        edges = implicit_edges(width.amplitude_bins_V)
        endpoints = data[:, 0].copy()
        for edge in edges:
            endpoints[np.isclose(endpoints, edge, rtol=0, atol=1e-12)] = edge
        i = np.searchsorted(edges, endpoints, side="right") - 1
        i[endpoints == edges[-1]] = len(edges) - 2
        keep = (i >= 0) & (i < len(edges) - 1)
        data, i = data[keep], i[keep]
        j = np.searchsorted(width.derivative_bins_V_s, data[:, 1])
        count = np.zeros_like(width.C1)
        duration = np.zeros_like(count)
        np.add.at(count, (i, j), 1)
        np.add.at(duration, (i, j), data[:, 4])
        valid = count > 0
        np.testing.assert_allclose(width.C1[valid], count[valid] / duration[valid], rtol=1e-10, atol=1e-10)
        row = {"slope_V_s": slope, "recordings": len(selected), "intervals": len(data), "width_coverage": W.supported_time, "power_coverage": float(P.time_mass.sum()), "input_domain_duration_s": D["width"].duration_s}
        row["opposite_direction_fraction"] = float(np.mean(data[:, 5] != np.sign(data[:, 1]))) if len(data) else None
        row["predicted_interval_rate_Hz"] = float(W.C1_Hz.sum())
        row["observed_endpoint_interval_rate_Hz"] = len(data) / D["width"].duration_s
        predicted_directions = extract_directional_rates(W)
        row["predicted_directional_rates_Hz"] = list(predicted_directions)
        row["observed_endpoint_interval_directional_rates_Hz"] = [float(np.count_nonzero(data[:, 5] == sign) / D["width"].duration_s) for sign in (1, -1)]
        all_directions = np.concatenate([record["directions"] for record in selected])
        full_duration = sum(record["end_s"] - record["settling_time_s"] for record in selected)
        row["full_record_count_rate_Hz"] = len(all_directions) / full_duration
        row["full_record_directional_count_rates_Hz"] = [float(np.count_nonzero(all_directions == sign) / full_duration) for sign in (1, -1)]
        row["full_record_crossing_drift"] = float(np.mean(all_directions)) if len(all_directions) else None
        row["predicted_crossing_drift"] = float((predicted_directions[0] - predicted_directions[1]) / sum(predicted_directions)) if sum(predicted_directions) else None
        row["directional_widths"] = {}
        for sign in (1, -1):
            observed_widths = data[data[:, 5] == sign, 2]
            predicted_mass = W.crossing_rate_mass_Hz[np.sign(width.derivative_bins_V_s) == sign].sum(axis=0)
            row["directional_widths"][str(sign)] = {"raw": moments(observed_widths, np.ones(len(observed_widths))), "predicted": moments(width.width_bins_V, predicted_mass)}
        row["count_weight_total_variation"] = float(.5 * np.sum(abs(W.C1_Hz / W.C1_Hz.sum() - count / count.sum()))) if count.sum() and W.C1_Hz.sum() else None
        for label, column, axis, matrix, predicted in [("width", 2, width.width_bins_V, width.W1x, W.crossing_rate_mass_Hz.sum(axis=0)), ("frequency", 3, width.frequency_bins_Hz, width.F1, F.crossing_rate_mass_Hz.sum(axis=0))]:
            k = np.searchsorted(implicit_edges(axis), data[:, column], side="right") - 1
            np.testing.assert_array_less(k, len(axis))
            assert np.all(k >= 0)
            hist = np.zeros_like(matrix)
            np.add.at(hist, (i, j, k), 1)
            np.testing.assert_allclose(hist[valid] / count[valid, None], matrix[valid], rtol=1e-10, atol=1e-10)
            pooled = hist.sum(axis=(0, 1))
            # Exact-count reassembly is solely a check of matrix information loss.
            oracle = np.nansum(matrix * count[:, :, None], axis=(0, 1))
            np.testing.assert_allclose(oracle, pooled, rtol=1e-10, atol=1e-10)
            row[label] = {"raw": moments(data[:, column], np.ones(len(data))), "same_bins": moments(axis, pooled), "predicted": moments(axis, predicted)}
            if label == "frequency":
                row["rate"] = {"raw": moments(data[:, 3], data[:, 4]), "same_bins_raw_duration": moments(axis[k], data[:, 4]), "same_bins_inverse_center": moments(axis, pooled / axis), "predicted": moments(axis, R.time_mass_by_slope.sum(axis=0))}
        raw_power_values, raw_power_dt = [], []
        pedges = implicit_edges(power.amplitude_bins_V)
        for record in selected:
            entry, exit = sorted(record["settling_time_s"] + (pedges[[0, -1]] - record["start_V"]) / record["slope_V_s"])
            entry, exit = max(entry, record["settling_time_s"]), min(exit, record["end_s"])
            t, p = crop_power_trace(record["power_trace"].time_s, record["power_trace"].power_W, entry, exit)
            raw_power_values.extend(p[:-1])
            raw_power_dt.extend(np.diff(t))
        phist = np.histogram(raw_power_values, implicit_edges(power.power_bins_W), weights=raw_power_dt)[0]
        row["power"] = {"raw": moments(raw_power_values, raw_power_dt), "same_bins": moments(power.power_bins_W, phist), "predicted": moments(power.power_bins_W, P.time_mass)}
        np.testing.assert_allclose(P.time_mass, phist / phist.sum(), rtol=1e-7, atol=1e-9)
        result["rows"].append(row)
    return result


def audit_simulation_paths(factory, slope_V_s, fs_Hz=50_000, initialized=False, noise=True):
    """Replay the exact captured input through LC_ADC.run with matched noise seed."""
    adc = factory()
    if not noise:
        adc = LC_ADC(adc.name, replace(adc.dp, max_noise_V=0), verbose=False, power_parameters=adc.power_parameters)
    start = .9 if slope_V_s < 0 else .1
    hold, stop, seed = .001, .001 + .8 / abs(slope_V_s), 123
    _, events, directions, trace, source = _simulate(adc, start, slope_V_s, stop, fs_Hz, hold, seed, False, 200_000, return_power=True, return_input=True)
    signal = Timeseries("captured characterization", time=source[0], data=source[1], f_Hz=fs_Hz)
    signal.time, signal.data = source[0].copy(), source[1].copy()
    adc.reset()
    adc.comps.noise.seed = seed
    adc.comps.noise.reset()
    adc.load_input_signal(signal)
    if initialized and adc.dp.res_gen_type == RES_GEN_TYPE.RETURN_TO_VM:
        adc.comps.snh.out_V = start
        adc.comps.e_l.v0_V = start
        adc.lvl_V = start
    adc.run(fs_Hz=fs_Hz, progress=False)
    normal_events = np.asarray(adc.eb_txs_s)
    normal_directions = adc.get_eb_dirs()[normal_events > hold]
    normal_events = normal_events[normal_events > hold]
    return {"adc": adc.name, "slope_V_s": slope_V_s, "fs_Hz": fs_Hz, "matched_held_state": initialized, "noise": noise, "characterization_events": len(events), "normal_events": len(normal_events), "characterization_up": int(np.sum(directions > 0)), "normal_up": int(np.sum(normal_directions > 0)), "paired_event_max_error_s": float(np.max(abs(events - normal_events))) if len(events) == len(normal_events) and len(events) else None, "input_endpoint_error_V": float(adc.sim_input_signal.data[-1] - source[1][-1]), "characterization_steps": len(source[0]), "normal_steps": len(adc.sim_input_signal.time)}


def audit_periodic_history(factory):
    """Three identical noiseless chirp cycles: input D1 repeats, analog history persists."""
    base = factory()
    adc = LC_ADC(base.name, replace(base.dp, max_noise_V=0), verbose=False, power_parameters=base.power_parameters)
    V, DV = np.linspace(.4, .6, 9), np.array([-5., -.5, 0., .5, 5.])
    signal = generate_chirp((V,), DV, periods_n=3)
    observation = reconstruct_adc(adc, signal, 50_000, initial_hold_s=.001, max_samples=200_000, progress=False, return_observation=True)
    period = signal.time[-1] / 3
    results, reference_D1 = [], None
    for cycle in range(3):
        start, stop = cycle * period, (cycle + 1) * period
        inside = (signal.time > start) & (signal.time < stop)
        time = np.concatenate(([start], signal.time[inside], [stop]))
        values = np.interp(time, signal.time, signal.data)
        series = Timeseries("cycle", time=time, data=values)
        series.time, series.data = time, values
        D = compute_D1(series, V, DV).D1
        if reference_D1 is None:
            reference_D1 = D
        np.testing.assert_allclose(D, reference_D1, rtol=0, atol=1e-12)
        keep = (observation.event_times_s > start) & (observation.event_times_s < stop)
        events = observation.event_times_s[keep]
        directions = observation.event_directions[keep]
        widths = abs(np.diff(np.interp(events, observation.input_signal.time, observation.input_signal.data)))
        results.append({"cycle": cycle + 1, "event_count": len(events), "up_count": int(np.sum(directions > 0)), "width": moments(widths, np.ones(len(widths))), "input_D1_max_difference": float(np.max(abs(D - reference_D1)))})
    return {"adc": adc.name, "noise": False, "period_s": period, "cycles": results}


def audit_exposure_candidate(bundle, recordings):
    """Test a separately named candidate, including fixed-axis leave-one-repeat-out."""
    moving = [record for record in recordings if record["slope_V_s"] != 0]
    results = []
    for repetition in [None, *sorted({record["repetition"] for record in moving})]:
        training = moving if repetition is None else [record for record in moving if record["repetition"] != repetition]
        evaluation = moving if repetition is None else [record for record in moving if record["repetition"] == repetition]
        artifact = characterize_exposure(bundle, training)
        D = occupancy(evaluation, bundle.amplitude_bins_V, bundle.derivative_bins_V_s)
        prediction = predict_exposure(artifact, D)
        data, _ = interval_samples(evaluation)
        edges = implicit_edges(bundle.amplitude_bins_V)
        inside = (data[:, 0] >= edges[0]) & (data[:, 0] <= edges[-1])
        data = data[inside]
        width_counts = np.histogram(data[:, 2], implicit_edges(bundle.width_bins_V))[0]
        frequency_counts = np.histogram(data[:, 3], implicit_edges(bundle.frequency_bins_Hz))[0]
        direction_counts = np.zeros(2)
        for record in evaluation:
            amplitudes = np.interp(record["events_s"], record["input_time_s"], record["input_values_V"])
            in_domain = (amplitudes >= edges[0]) & (amplitudes <= edges[-1])
            for index, sign in enumerate((1, -1)):
                direction_counts[index] += np.sum(in_domain & (record["directions"] == sign))
        width_mass = prediction["width_mass_Hz"].sum(axis=0)
        frequency_mass = prediction["frequency_mass_Hz"]
        if repetition is None:
            np.testing.assert_allclose(width_mass * D.duration_s, width_counts, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(frequency_mass * D.duration_s, frequency_counts, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(prediction["directional_event_rates_Hz"] * D.duration_s, direction_counts, rtol=1e-10, atol=1e-10)
        row = {"held_out_repetition": repetition, "supported_time": prediction["supported_time"], "width": {"observed_same_bins": moments(bundle.width_bins_V, width_counts), "candidate": moments(bundle.width_bins_V, width_mass)}, "frequency": {"observed_same_bins": moments(bundle.frequency_bins_Hz, frequency_counts), "candidate": moments(bundle.frequency_bins_Hz, frequency_mass)}, "rate": {"observed_inverse_bin_center": moments(bundle.frequency_bins_Hz, frequency_counts / bundle.frequency_bins_Hz), "candidate": moments(bundle.frequency_bins_Hz, frequency_mass / bundle.frequency_bins_Hz)}, "observed_directional_event_rates_Hz": (direction_counts / D.duration_s).tolist(), "candidate_directional_event_rates_Hz": prediction["directional_event_rates_Hz"].tolist()}
        results.append(row)
    return {"adc": bundle.adc_name, "note": "Candidate uses physical dwell and actual output directions. Leave-one-repetition-out uses fixed axes from the pooled bundle; it is not independent full-pipeline validation.", "rows": results}


def audit_independent_candidate(bundle, training_recordings, factory):
    """Freeze candidate and predictions before running fresh-seed validation ramps."""
    artifact = characterize_exposure(bundle, training_recordings)
    settings = bundle.settings
    low, high = settings["full_scale_V"]
    hold, fs = settings["settling_time_s"], settings["simulation_frequency_Hz"]
    planned = []
    for index, slope in enumerate(bundle.derivative_bins_V_s):
        if slope != 0:
            planned.append(dict(start_V=low if slope > 0 else high, slope_V_s=float(slope), settling_time_s=hold, end_s=hold + (high - low) / abs(slope), seed=900_000 + index))
    D = occupancy(planned, bundle.amplitude_bins_V, bundle.derivative_bins_V_s)
    prediction = predict_exposure(artifact, D)
    recordings = []
    for plan in planned:
        end, events, directions, power, source = _simulate(factory(), plan["start_V"], plan["slope_V_s"], plan["end_s"], fs, hold, plan["seed"], False, settings["max_samples_per_run"], return_power=True, return_input=True)
        recordings.append({**plan, "events_s": events, "directions": directions, "power_trace": power, "input_time_s": source[0], "input_values_V": source[1]})
    data, _ = interval_samples(recordings)
    edges = implicit_edges(bundle.amplitude_bins_V)
    data = data[(data[:, 0] >= edges[0]) & (data[:, 0] <= edges[-1])]
    result = {"adc": bundle.adc_name, "seeds": [plan["seed"] for plan in planned], "note": "All predictions were computed before fresh validation simulations; no axes were fitted to validation observations.", "metrics": {}}
    for label, column, axis, mass in [("width", 2, bundle.width_bins_V, prediction["width_mass_Hz"].sum(axis=0)), ("frequency", 3, bundle.frequency_bins_Hz, prediction["frequency_mass_Hz"])]:
        counts = np.histogram(data[:, column], implicit_edges(axis))[0]
        outside = len(data) - int(counts.sum())
        result["metrics"][label] = {"raw": moments(data[:, column], np.ones(len(data))), "same_bins": moments(axis, counts) if outside == 0 else None, "out_of_axis_intervals": outside, "candidate": moments(axis, mass)}
    directions = np.concatenate([record["directions"] for record in recordings])
    result["observed_directional_event_rates_Hz"] = [float(np.sum(directions == sign) / D.duration_s) for sign in (1, -1)]
    result["candidate_directional_event_rates_Hz"] = prediction["directional_event_rates_Hz"].tolist()
    return result
