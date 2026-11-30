"""Time-domain simulation and nominal digital-output reconstruction."""

from dataclasses import asdict
import numpy as np
from adc.adc import RES_GEN_TYPE
from model.empirical import run_adc
from model.conditioned import ReconstructionObservation
from tools.timeseries import Timeseries
from tools.utils import signal_id
from adc.power import crop_power_trace


OBSERVATION_VERSION = 2


def zoh_from_crossings(input_signal, crossings, baseline_width_V):
    """Start at the initial input voltage and hold cumulative signed baseline-width steps."""
    if baseline_width_V is None or not np.isfinite(baseline_width_V) or baseline_width_V == 0: return None
    initial_V = float(input_signal.data[0])
    levels_V  = initial_V + baseline_width_V * np.cumsum(crossings.data, dtype=float)
    final_V   = float(levels_V[-1]) if len(levels_V) else initial_V
    time_s    = np.concatenate(([input_signal.time[0]], crossings.time, [input_signal.time[-1]]))
    values_V  = np.concatenate(([initial_V], levels_V, [final_V]))
    return Timeseries("ZOH reconstruction", time=time_s, data=values_V, f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)


def validate_reconstruction(adc, signal, simulation_frequency_Hz=250_000.0, initial_hold_s=0.002, max_samples=1_000_000):
    """Validate inputs and return the planned sample count without running a simulation."""
    time = np.asarray(signal.time, dtype=float)
    values = np.asarray(signal.data, dtype=float)
    if time.ndim != 1 or len(time) < 2 or values.shape != time.shape or not np.all(np.isfinite(time)) or not np.all(np.isfinite(values)) or np.any(np.diff(time) <= 0):
        raise ValueError("Input needs matching finite arrays with strictly increasing timestamps")
    if np.min(values) < adc.dp.Vss_V or np.max(values) > adc.dp.Vdd_V:
        raise ValueError(f"{signal.name} is outside {adc.name}'s input range; edit input amplitude/offset")
    if not np.isfinite(simulation_frequency_Hz) or simulation_frequency_Hz <= 0 or not np.isfinite(initial_hold_s) or initial_hold_s < 0:
        raise ValueError("Simulation frequency must be positive and initial hold nonnegative")
    if not np.isfinite(max_samples) or max_samples < 1 or int(max_samples) != max_samples:
        raise ValueError("max_samples must be a positive integer")
    duration = float(time[-1] - time[0])
    samples_n = int(np.ceil((duration + initial_hold_s) * simulation_frequency_Hz)) + 1
    if samples_n > max_samples:
        raise ValueError(f"{adc.name} / {signal.name}: run needs {samples_n:,} samples, exceeding max_samples={max_samples:,} at {simulation_frequency_Hz:g} Hz (including {initial_hold_s:g} s initial hold); raise MAX_SAMPLES_PER_RUN and pass max_samples=MAX_SAMPLES_PER_RUN, or shorten the extract")
    return samples_n


def reconstruct_adc(adc, signal, simulation_frequency_Hz=250_000.0, initial_hold_s=0.002, max_samples=1_000_000, progress=False, return_observation=False):
    """Simulate, then decode nominal steps/codes without gain/offset fitting.

    The initial DC hold is excluded from the returned input/output. Set
    return_observation=True to retain event timing/directions for comparison.
    """
    samples_n = validate_reconstruction(adc, signal, simulation_frequency_Hz, initial_hold_s, max_samples)
    time = np.asarray(signal.time, dtype=float)
    values = np.asarray(signal.data, dtype=float)
    duration = float(time[-1] - time[0])
    source_time = np.arange(samples_n, dtype=float) / simulation_frequency_Hz
    source_values = np.interp(np.maximum(source_time - initial_hold_s, 0.0), time - time[0], values)
    source = Timeseries(signal.name, time=source_time, data=source_values, f_Hz=simulation_frequency_Hz)
    # Float32 storage must not round the simulation end below the exact crop end.
    # Extend only the numerical endpoint; observation duration remains unchanged.
    if float(source.time[-1]) < initial_hold_s + duration:
        source.time[-1] = np.nextafter(source.time[-1], np.float32(np.inf))
    adc.verbose = False
    run = run_adc(adc, source, fs_Hz=simulation_frequency_Hz, progress=progress)
    if adc.sampling_kind == "fixed_rate":
        output_time = np.asarray(run.sample_times_s, dtype=float)
        output_values = adc.dp.Vss_V + np.asarray(run.sample_codes) * adc.dp.lsb_V
        initial_index = np.searchsorted(output_time, initial_hold_s, side="right") - 1
        initial_value = float(output_values[max(initial_index, 0)])
        keep = (output_time > initial_hold_s) & (output_time < initial_hold_s + duration)
        event_time = output_time[keep] - initial_hold_s
        levels = output_values[keep]
    else:
        output_time = np.asarray(run.get_eb_tx_s(), dtype=float)
        directions = np.asarray(run.get_eb_dirs(), dtype=float)
        step = adc.dp.lsb_V
        if adc.dp.res_gen_type == RES_GEN_TYPE.RETURN_TO_VM:
            step *= adc.dp.lvl_distance_lsbs
        initial_value = adc.dp.Vss_V + np.rint((values[0] - adc.dp.Vss_V) / step) * step
        keep = (output_time > initial_hold_s) & (output_time < initial_hold_s + duration)
        event_time = output_time[keep] - initial_hold_s
        levels = initial_value + np.cumsum(directions[keep] * step)
    final_value = float(levels[-1]) if len(levels) else initial_value
    rec = Timeseries(f"{adc.name}: {signal.name}", time=np.concatenate(([time[0]], time[0] + event_time, [time[-1]])), data=np.concatenate(([initial_value], levels, [final_value])))
    if not return_observation:
        return rec
    metadata = {"observation_version": OBSERVATION_VERSION, "adc_parameters": asdict(adc.dp), "power_parameters": asdict(adc.power_parameters), "source_signal_id": signal_id(signal), "simulation_frequency_Hz": simulation_frequency_Hz, "initial_hold_s": initial_hold_s}
    power_time, power_values = crop_power_trace(run.power_trace.time_s, run.power_trace.power_W, initial_hold_s, initial_hold_s + duration)
    power_time = time[0] + power_time - initial_hold_s
    numerical_input = source if adc.sampling_kind == "fixed_rate" else run.sim_input_signal
    numerical_time = np.asarray(numerical_input.time, dtype=float)
    inside = (numerical_time > initial_hold_s) & (numerical_time < initial_hold_s + duration)
    cropped_time = np.concatenate(([initial_hold_s], numerical_time[inside], [initial_hold_s + duration]))
    cropped_values = np.interp(cropped_time, numerical_time, numerical_input.data)
    measured_input = Timeseries(signal.name, time=time[0] + cropped_time - initial_hold_s, data=cropped_values, f_Hz=simulation_frequency_Hz)
    measured_input.time = np.concatenate(([time[0]], time[0] + numerical_time[inside] - initial_hold_s, [time[-1]]))
    if adc.sampling_kind == "fixed_rate":
        measured = (output_time >= initial_hold_s) & (output_time < initial_hold_s + duration)
        return ReconstructionObservation(measured_input, rec, time[0] + output_time[measured] - initial_hold_s, sample_codes=np.asarray(run.sample_codes)[measured], metadata=metadata, power_time_s=power_time, instantaneous_power_W=power_values)
    return ReconstructionObservation(measured_input, rec, time[0] + event_time, event_directions=directions[keep], metadata=metadata, power_time_s=power_time, instantaneous_power_W=power_values)
