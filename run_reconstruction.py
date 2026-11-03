#In[]:
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from adc.adc import RES_GEN_TYPE
from adc.definitions.mock_dac_adc import make_adc as make_dac
from adc.definitions.mock_offinj_adc import make_adc as make_offinj
from adc.definitions.mock_sh_adc import make_adc as make_sh
from adc.definitions.mock_fr_adc import make_adc as make_fr
from figures.format import paper
from model.empirical import run_adc
from signals.generator import generate_sine
from signals.loader import load_signal
from tools.timeseries import Timeseries


#In[]:
# Input conditioning is common to all ADCs; the plotted raw trace is this ADC input.
INPUT_AMPLITUDE_VPP = 0.70
INPUT_OFFSET_V = 0.50
ECG_START_S = 0.0
ECG_DURATION_S = 1.2
GSR_START_S = 0.0
GSR_DURATION_S = 2.0
GSR_SOURCE_FREQUENCY_HZ = 200.0  # User-estimated source rate; the pickle contains no timing metadata.
GSR_ARRAY_INDEX = 0
SINE_FREQUENCY_HZ = 10.0
SINE_DURATION_S = 0.3
SINE_SAMPLING_FREQUENCY_HZ = 10_000.0

SIMULATION_FREQUENCY_HZ = 250_000.0
INITIAL_HOLD_S = 0.002
MAX_SAMPLES_PER_RUN = 1_000_000
PROGRESS = True
ADC_FACTORIES = [("DAC LC", make_dac), ("Offset-injection LC", make_offinj), ("S/H LC", make_sh), ("Fixed-rate", make_fr)]


#In[]:
# Plotting and output controls.
PLOT_RESULTS = True
PLOT_AFTER_EACH_ADC = True
SAVE_FIGURE = True
FIGURE_FILE = ROOT / "figures" / "figs" / "adc_signal_reconstructions.pdf"
FIGURE_ROW_HEIGHT_IN = 2.1
RAW_COLOR = paper.BLACK
RECONSTRUCTION_COLOR = paper.BLOOD_RED


#In[]:
def build_signals():
    ecg = load_signal("ecg", start_s=ECG_START_S, end_s=ECG_START_S + ECG_DURATION_S, amplitude_Vpp=INPUT_AMPLITUDE_VPP, offset_V=INPUT_OFFSET_V, output_name="ECG")
    gsr = load_signal("gsr", start_s=GSR_START_S, end_s=GSR_START_S + GSR_DURATION_S, amplitude_Vpp=INPUT_AMPLITUDE_VPP, offset_V=INPUT_OFFSET_V, source_sampling_frequency_Hz=GSR_SOURCE_FREQUENCY_HZ, source_array_index=GSR_ARRAY_INDEX, output_name="GSR")
    sine = generate_sine(frequency_Hz=SINE_FREQUENCY_HZ, duration_s=SINE_DURATION_S, sampling_frequency_Hz=SINE_SAMPLING_FREQUENCY_HZ, amplitude_V=0.5 * INPUT_AMPLITUDE_VPP, offset_V=INPUT_OFFSET_V, name="Sine")
    return {"ECG": ecg, "GSR": gsr, "Sine": sine}


def reconstruct_adc(adc, signal, simulation_frequency_Hz=SIMULATION_FREQUENCY_HZ, initial_hold_s=INITIAL_HOLD_S, max_samples=MAX_SAMPLES_PER_RUN, progress=False):
    """Decode nominal digital outputs, never internal analog levels or measured crossing voltages.

    A DC pre-hold settles reset transients. The decoder is initialized once from the
    quantized first input; no subsequent offset/gain fitting or delay correction is applied.
    LC UP/DOWN events each advance one nominal step, including direction reversals.
    A progress callback receives (completed_steps, total_steps) during simulation.
    """
    time = np.asarray(signal.time, dtype=float)
    values = np.asarray(signal.data, dtype=float)
    if time.ndim != 1 or len(time) < 2 or values.shape != time.shape or not np.all(np.isfinite(time)) or not np.all(np.isfinite(values)) or np.any(np.diff(time) <= 0):
        raise ValueError("Input needs matching finite arrays with strictly increasing timestamps")
    if np.min(values) < adc.dp.Vss_V or np.max(values) > adc.dp.Vdd_V:
        raise ValueError(f"{signal.name} is outside {adc.name}'s input range; edit input amplitude/offset")
    if not np.isfinite(simulation_frequency_Hz) or simulation_frequency_Hz <= 0 or not np.isfinite(initial_hold_s) or initial_hold_s < 0:
        raise ValueError("Simulation frequency must be positive and initial hold nonnegative")
    duration = float(time[-1] - time[0])
    samples_n = int(np.ceil((duration + initial_hold_s) * simulation_frequency_Hz)) + 1
    if samples_n > max_samples:
        raise ValueError(f"Run needs {samples_n} samples; shorten the extract or raise MAX_SAMPLES_PER_RUN")
    source_time = np.arange(samples_n, dtype=float) / simulation_frequency_Hz
    source_values = np.interp(np.maximum(source_time - initial_hold_s, 0.0), time - time[0], values)
    source = Timeseries(signal.name, time=source_time, data=source_values, f_Hz=simulation_frequency_Hz)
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
    return Timeseries(f"{adc.name}: {signal.name}", time=np.concatenate(([time[0]], time[0] + event_time, [time[-1]])), data=np.concatenate(([initial_value], levels, [final_value])))


#In[]:
def plot_reconstructions(signals, results):
    """Rows are completed ADCs; columns share the exact same input and time axis."""
    fig, axes = paper.subplots(nrows=len(results), ncols=len(signals), columns=2, height_in=FIGURE_ROW_HEIGHT_IN * len(results) + 0.6, squeeze=False, sharex="col", constrained_layout=True)
    for row, (adc_label, reconstructions) in enumerate(results.items()):
        for column, (signal_label, signal) in enumerate(signals.items()):
            ax = axes[row, column]
            reconstruction = reconstructions[signal_label]
            ax.plot(signal.time, signal.data, color=RAW_COLOR, linewidth=0.9, label="Raw ADC input")
            ax.step(reconstruction.time, reconstruction.data, where="post", color=RECONSTRUCTION_COLOR, linewidth=1.0, label="Reconstructed")
            ax.set_xlim(float(signal.time[0]), float(signal.time[-1]))
            if row == 0:
                ax.set_title(signal_label)
            if column == 0:
                ax.set_ylabel(f"{adc_label}\nAmplitude (V)")
            if row == len(results) - 1:
                ax.set_xlabel("Time (s)")
    paper.style_legend(axes[0, 0].legend(loc="best"))
    return fig, axes


#In[]:
def run_reconstructions(signals=None):
    signals = build_signals() if signals is None else signals
    results = {}
    durations = {name: float(signal.time[-1] - signal.time[0]) + INITIAL_HOLD_S for name, signal in signals.items()}
    adc_duration = sum(durations.values())
    for adc_index, (label, factory) in enumerate(ADC_FACTORIES):
        results[label] = {}
        completed_duration = 0.0
        line_width = 0

        def show_progress(completed, total):
            nonlocal line_width
            fraction = completed / total
            adc_fraction = (completed_duration + durations[signal_label] * fraction) / adc_duration
            overall = 100 * (adc_index + adc_fraction) / len(ADC_FACTORIES)
            text = f"{label}: overall {overall:6.2f}% | ADC {100 * adc_fraction:6.2f}% | {signal_label} ({signal_index + 1}/{len(signals)}): {100 * fraction:6.2f}% ({completed}/{total} steps) | t={durations[signal_label] * fraction:.3f}/{durations[signal_label]:.3f} s"
            line_width = max(line_width, len(text))
            print("\r" + text.ljust(line_width), end="", flush=True)

        for signal_index, (signal_label, signal) in enumerate(signals.items()):
            if PROGRESS:
                show_progress(0, 1)
            results[label][signal_label] = reconstruct_adc(factory(), signal, simulation_frequency_Hz=SIMULATION_FREQUENCY_HZ, initial_hold_s=INITIAL_HOLD_S, max_samples=MAX_SAMPLES_PER_RUN, progress=show_progress if PROGRESS else False)
            completed_duration += durations[signal_label]
        overall = 100 * (adc_index + 1) / len(ADC_FACTORIES)
        summary = f"{label}: overall {overall:6.2f}% | ADC 100.00% | done | signals: {len(signals)}/{len(signals)}"
        print(("\r" if PROGRESS else "") + summary.ljust(line_width), flush=True)
        final_adc = adc_index == len(ADC_FACTORIES) - 1
        if (PLOT_RESULTS and PLOT_AFTER_EACH_ADC) or (final_adc and (PLOT_RESULTS or SAVE_FIGURE)):
            fig, _ = plot_reconstructions(signals, results)
            if SAVE_FIGURE:
                paper.savefig(fig, FIGURE_FILE)
            if PLOT_RESULTS:
                plt.show(block=True)
            plt.close(fig)
    return signals, results


#In[]:
if __name__ == "__main__":
    SIGNALS, RECONSTRUCTIONS = run_reconstructions()
