#In[]:
# Imports and settings
%reload_ext autoreload
%autoreload 2
%matplotlib inline

import multiprocessing
import pathlib
import pickle
from concurrent import futures
import numpy as np
import matplotlib.pyplot as plt

from signals import generator as signal_generator
from adc import adc as adc_model
from model import storage
from model import simulation
from model import chirp_characterization as characterization
from model import chirp_plots
from model import empirical_plots
from model import reconstruction
from model import chirp_prediction
from model import time_domain
from tools import timeseries
from tools import utils

ROOT                        = pathlib.Path(__file__).resolve().parent       # Repository root used to locate the ADC definition.
ADC_NAME                    = "mock/snh"                                    # Factory path in adc/definitions, without .py.
RESULTS_DIR                 = ROOT / "results" / ADC_NAME                   # All stored results of this ADC: characterization, and per signal its input, D1, and time-domain runs.
CHARACTERIZATION_RUNS_FILE  = RESULTS_DIR / "characterization_runs.pkl"     # Chirp, crossings of every chirp run, and each run's power totals per fine cell.
CHARACTERIZATION_FILE       = RESULTS_DIR / "characterization.pkl"          # Compact matrices (W1, F1, R1, C1, P) and their coordinates; independent of the runs.
SIGNALS_DIR                 = ROOT / "signals" / "data"                     # Stored input signals.
CHIRP_FILE                  = SIGNALS_DIR / "chirp.pkl"                     # Generated characterization chirp, stored as a Timeseries so it can also be evaluated as a signal.

# Characterization
FORCE_CHARACTERIZATION_RUNS = False                                         # Simulate the chirp runs again even when saved runs exist.
FORCE_MATRICES              = False                                         # Rebuild the matrices from the saved chirp runs even when saved matrices exist.
AMPLITUDE_LOW_V             = 0.0                                           # Minimum chirp voltage.
AMPLITUDE_HIGH_V            = 1.0                                           # Maximum chirp voltage.
SLOPES_V_S                  = np.logspace(-1, 3, 20)                        # Positive ramp slopes; each produces one upward/downward triangle.
CHARAC_VIN_BINS_V           = np.linspace(0.1, 1.0, 40)                     # Amplitude bin centers; midpoint limits, outermost bins extend to ±inf.
CHARAC_DVIN_BINS_V_S        = SLOPES_V_S                                    # Slope bin centers; geometric midpoint edges, innermost bins reach zero, mirrored.
RUNS_N                      = 16                                            # Number of independent runs of the complete chirp.
NEW_NOISE_SEED              = True                                          # Advance the reproducible noise-seed sequence before each run.
CHARACTERIZATION_WORKERS    = 8                                             # Parallel processes for the chirp runs; 1 runs them one after another in this process.
WIDTH_BINS_N                = 128                                           # Evenly spaced |width| bins in W1.
WIDTH_RANGE_NOMINAL         = 2                                             # The width bins span 0 to this many nominal widths (the definition's LSB); the last bin also counts wider intervals.
EXCLUDE_MIXED_CELLS         = True                                         # True: cells with UP and DOWN intervals are invalid and carry no weight in W1/F1/R1/C1 metrics. False: keep each cell's majority direction.
POWER_BIN_RATIO             = 1                                             # Group this many amplitude and slope bins for the power matrix.

# Input signals
SIGNALS                     = ["sine", "ecg", "eeg", "gsr"]                 # "sine" is generated; the others are stored inputs in SIGNALS_DIR (file names without .pkl), conditioned by name in the input cell.
SINE_REFERENCE              = "ecg"                                         # The sine takes this stored signal's conditioned amplitude and maximum slew rate; it is centered at SINE_OFFSET_V.
SINE_OFFSET_V               = 0.5                                           # Sine center voltage.
SINE_SAMPLING_Hz            = 50_000                                        # Sine sampling frequency.
SINE_DURATION_s             = 5.0                                           # Sine duration.
SIGNAL_VIN_BINS_V           = np.linspace(0.1, 1.0, 40)                     # Independent signal amplitude centers; arithmetic midpoint limits with overflow bins.
SIGNAL_DVIN_BINS_V_S        = np.logspace(-1, 3, 20)                        # Independent positive slope centers; geometric limits mirrored about zero.

# Time-domain simulation
FORCE_TIME_DOMAIN           = False                                         # Simulate again even when a saved run with the same settings exists.
TEST_NOISE_SEED             = 20261201                                      # Noise seed of every time-domain run; the same for all signals.
POWER_WINDOW_S              = 100e-6                                        # Fixed power averaging window: the ADC stores the moving mean once per window. Same for every ADC and signal.

EMPIRICAL = simulation.EmpiricalSimulationParameters(
    sampling_frequency_Hz   = 100_000,                  # Fixed-step frequency when adaptive sampling is None.
    adaptive_sampling       = [0.05, 0.45, 1e5, 1e6],   # [V0, V1, fs0, fs1] for comparator-controlled timesteps.
)

# Plots
PLOT_MATRICES               = True                                          # Show and save matrices, inputs, and comparison histograms.
COLOR_MODE                  = "relative"                                    # Hue: "relative" (0–200%), "difference" (deviation), or "difference signed" (direction times deviation).
PLOT_HISTORGRAMS            = False

PLOTTING = simulation.PlottingParameters(
    enabled  = True,                                         # Plot empirical traces of the last chirp run, only when the chirp runs are simulated.
    subplots = [                                             # One shared-time row per list; all traces use marked post-step lines.
        ["self.comps.Vin.outs_V", "self.lvls_V", "self.zoh.data"],  # Input, held level, and baseline-width ZOH reconstruction.
        ["self.ress_V"],                                     # Residue into the comparators.
    ],
)


#In[]:
# Characterization: simulate the chirp runs once, reduce them to the W1/F1/R1/C1/P matrices, and save both

amplitude_edges_V = characterization.bin_limits(CHARAC_VIN_BINS_V)
slope_edges_V_s   = characterization.bin_limits(CHARAC_DVIN_BINS_V_S, mirrored=True, logarithmic=True)
fine_shape        = (len(amplitude_edges_V) - 1, len(slope_edges_V_s) - 1)
build_matrices    = FORCE_CHARACTERIZATION_RUNS or FORCE_MATRICES or not CHARACTERIZATION_FILE.exists()
simulate_chirp    = FORCE_CHARACTERIZATION_RUNS or (build_matrices and not CHARACTERIZATION_RUNS_FILE.exists())  # Saved matrices need no chirp runs.

# Simulate: keep only the crossings and each run's power totals per fine cell. Characterization only: the ADC averages power over the chirp's
# input-cell segments while it simulates, so the native power history is never stored.
if simulate_chirp:
    chirp = signal_generator.generate_ramp_chirp(amplitude_low_V=AMPLITUDE_LOW_V, amplitude_high_V=AMPLITUDE_HIGH_V, slopes_V_s=SLOPES_V_S)
    CHIRP_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHIRP_FILE.open("wb") as stream:
        pickle.dump(chirp, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Chirp: {chirp.time[-1] - chirp.time[0]:g} s, {len(SLOPES_V_S)} slope settings; saved {CHIRP_FILE}")
    definition, _, _ = storage.load_adc_definition(ROOT, ADC_NAME)
    power_parameters = definition.power_parameters
    nominal_width_V  = definition.dp.lsb_V                                                 # Declared nominal width (input range over the LSB count); sets the W1 width bins.
    noise_seeds      = [definition.comps.noise.seed]                                       # The definition's seed; each run first advances it when NEW_NOISE_SEED.
    for run_index in range(RUNS_N): noise_seeds.append(adc_model.next_noise_seed(noise_seeds[-1]) if NEW_NOISE_SEED else noise_seeds[-1])
    noise_seeds      = noise_seeds[1:]                                                     # One explicit seed per run: same seeds and results as one ADC reset before each run.
    chirp_cells      = characterization.assign_run_cells(chirp, chirp.time[[0, -1]], amplitude_edges_V, slope_edges_V_s)  # Input-only partition of the chirp into fine-cell segments; shared by all runs.
    run_indices      = list(range(RUNS_N))
    inline_indices   = run_indices if CHARACTERIZATION_WORKERS == 1 else run_indices[-1:] if PLOTTING.enabled else []  # The last run stays in this process when its traces are plotted.
    pool_indices     = [run_index for run_index in run_indices if run_index not in inline_indices]
    results          = {}
    manager          = multiprocessing.get_context("fork").Manager()
    fractions        = manager.list([0.0] * RUNS_N)                                        # Completed fraction of every run, written by the run itself, in any process.
    progress         = utils.timed_progress(f"Chirp runs ({CHARACTERIZATION_WORKERS} processes)", RUNS_N)

    def show_progress():
        """Print one in-place line: total runs completed (fractional) and the percentage of every active run."""
        values = list(fractions)
        active = " ".join(f"#{run_index + 1}:{100 * value:.0f}%" for run_index, value in enumerate(values) if 0 < value < 1)
        progress(sum(values) - 1, f"done {sum(value >= 1 for value in values)}/{RUNS_N} | {active}")

    print(f"Simulating {RUNS_N} chirp runs: {len(pool_indices)} in {min(CHARACTERIZATION_WORKERS, max(1, len(pool_indices)))} processes" + (f", {len(inline_indices)} in this process (last run kept for the trace plot)" if inline_indices else ""), flush=True)
    with utils.timed_block("Characterize: simulate chirp runs"):                           # Wall-clock time of all runs together.
        with futures.ProcessPoolExecutor(max_workers=max(1, min(CHARACTERIZATION_WORKERS, len(pool_indices))), mp_context=multiprocessing.get_context("fork")) as pool:  # fork: workers inherit the session; the script is never re-imported.
            submitted = {pool.submit(characterization.simulate_chirp_run, ROOT, ADC_NAME, chirp, noise_seeds[run_index], EMPIRICAL, chirp_cells, fine_shape, run_index, fractions=fractions): run_index for run_index in pool_indices}
            for run_index in inline_indices:                                               # Runs alongside the pool; its progress callback also refreshes the line.
                results[run_index] = characterization.simulate_chirp_run(ROOT, ADC_NAME, chirp, noise_seeds[run_index], EMPIRICAL, chirp_cells, fine_shape, run_index, keep_adc=True, fractions=fractions, on_progress=show_progress)
            running = set(submitted)
            while running:                                                                 # Refresh about once per second until every worker run is back.
                finished, running = futures.wait(running, timeout=1.0)
                for future in finished: results[submitted[future]] = future.result()
                show_progress()
        show_progress()
        print("")
    manager.shutdown()
    chirp_runs = [results[run_index]["run"] for run_index in run_indices]
    adc        = results[run_indices[-1]]["adc"]                                           # None when every run was simulated in a worker process.
    for run_index, run in enumerate(chirp_runs): print(f"Run {run_index + 1}/{RUNS_N}: seed {run['crossings'].params['noise_seed']}; simulation {utils.format_duration(results[run_index]['simulation_s'])}; UP {np.count_nonzero(run['crossings'].data == 1)}, DOWN {np.count_nonzero(run['crossings'].data == -1)}")
    CHARACTERIZATION_RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHARACTERIZATION_RUNS_FILE.open("wb") as stream:
        pickle.dump({"adc_name": ADC_NAME, "input_signal": chirp, "runs": chirp_runs, "amplitude_edges_V": amplitude_edges_V, "slope_edges_V_s": slope_edges_V_s, "power_parameters": power_parameters, "nominal_width_V": nominal_width_V, "empirical": EMPIRICAL}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved chirp runs: {CHARACTERIZATION_RUNS_FILE} ({CHARACTERIZATION_RUNS_FILE.stat().st_size / 1e6:.3g} MB)")

# Load the saved runs when only the matrices are rebuilt; their power totals fix the fine grid.
if build_matrices and not simulate_chirp:
    with CHARACTERIZATION_RUNS_FILE.open("rb") as stream:
        saved_runs = pickle.load(stream)
    chirp            = saved_runs["input_signal"]
    chirp_runs       = saved_runs["runs"]
    power_parameters = saved_runs["power_parameters"]
    nominal_width_V  = saved_runs["nominal_width_V"]
    if not (np.array_equal(saved_runs["amplitude_edges_V"], amplitude_edges_V) and np.array_equal(saved_runs["slope_edges_V_s"], slope_edges_V_s)): raise ValueError("Characterization bins differ from the saved chirp runs; set FORCE_CHARACTERIZATION_RUNS = True")
    del saved_runs
    print(f"Loaded {len(chirp_runs)} chirp runs: {CHARACTERIZATION_RUNS_FILE}")

if build_matrices:
    # Reduce consecutive same-direction crossings to (Vin, Vin', width, direction) and group them into amplitude/slope cells.
    with utils.timed_block("Characterize: reduce crossing runs"):
        records      = []
        record_cells = []
        for run in chirp_runs:
            records.extend(characterization.interval_records(chirp, run["crossings"]))
            record_cells.extend(characterization.ending_cells(chirp, run["crossings"], amplitude_edges_V, slope_edges_V_s))
        cells, undefined_reasons = characterization.group_records(records, amplitude_edges_V, slope_edges_V_s, return_reasons=True, cell_indices=record_cells, majority=not EXCLUDE_MIXED_CELLS)
    excluded_cells = np.asarray([[EXCLUDE_MIXED_CELLS and reason == "mixed crossings" for reason in row] for row in undefined_reasons])  # Invalid cells: no weight in crossing-based metrics.
    kept_n         = sum(len(cell) for row in cells for cell in row)
    print(f"Same-direction intervals: {len(records)}; kept {kept_n}; removed (minority direction in a cell, tied cells, nonfinite widths) {len(records) - kept_n}")
    print(f"Mixed cells: {'excluded' if EXCLUDE_MIXED_CELLS else 'majority direction kept'}; excluded cells {excluded_cells.sum()}")

    # Baseline width, |width| histograms on fixed bins up to WIDTH_RANGE_NOMINAL nominal widths, and their global (W1_global) and per-cell (W1) normalizations.
    with utils.timed_block("Characterize: width histograms"):
        width_centers_V                   = characterization.width_bin_centers(nominal_width_V, WIDTH_RANGE_NOMINAL, WIDTH_BINS_N)
        baseline_width_V                  = characterization.median_width(cells)
        counts, width_edges_V, directions = characterization.width_histograms(cells, width_centers_V)
        W1_global                         = characterization.normalize_histograms(counts, globally=True)  # WC in the heatmaps.
        W1                                = characterization.normalize_histograms(counts)                 # WW in the heatmaps.
        cell_medians_V, cell_sigma_V      = characterization.cell_statistics(cells)
    for amplitude_index, row in enumerate(counts):
        for slope_index, cell in enumerate(row):
            if cell is None and undefined_reasons[amplitude_index][slope_index] is None: undefined_reasons[amplitude_index][slope_index] = "undefined baseline width"
    wide_n = sum(record[2] >= WIDTH_RANGE_NOMINAL * nominal_width_V for row in cells for cell in row for record in cell)
    print(f"Width bins: {WIDTH_BINS_N} from 0 to {WIDTH_RANGE_NOMINAL} × {nominal_width_V * 1e3:.4g} mV; intervals wider than the range (counted in the last bin) {wide_n} ({wide_n / max(kept_n, 1):.3%})")
    print(f"Median-of-medians width: {baseline_width_V} V; defined cells {sum(cell is not None for row in counts for cell in row)}; count in defined cells {sum(int(cell.sum()) for row in counts for cell in row if cell is not None)}")
    for message in chirp_plots.undefined_cell_messages(undefined_reasons, amplitude_edges_V, slope_edges_V_s): print(message)

    # Frequency and time-weighted rate matrices from the width probabilities.
    slope_centers_V_s        = np.concatenate((-np.asarray(CHARAC_DVIN_BINS_V_S)[::-1], CHARAC_DVIN_BINS_V_S))
    frequency_Hz, F1, R1, C1 = chirp_prediction.frequency_matrices(W1, width_centers_V, slope_centers_V_s, undefined_reasons)

    # Power: add energy and time over all runs, then combine neighboring fine cells.
    fine_energy_J = sum(run["energy_J"] for run in chirp_runs)
    fine_time_s   = sum(run["time_s"] for run in chirp_runs)
    P, power_energy_J, power_time_s, power_amplitude_edges_V, power_slope_edges_V_s = characterization.coarse_power(fine_energy_J, fine_time_s, amplitude_edges_V, slope_edges_V_s, POWER_BIN_RATIO)
    print(f"Power grid: {P.shape}; mean over characterization time: {fine_energy_J.sum() / fine_time_s.sum() * 1e6:g} µW")

    CHARACTERIZATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHARACTERIZATION_FILE.open("wb") as stream:
        pickle.dump({"adc_name": ADC_NAME, "amplitude_edges_V": amplitude_edges_V, "slope_edges_V_s": slope_edges_V_s, "nominal_width_V": nominal_width_V, "width_centers_V": width_centers_V, "baseline_width_V": baseline_width_V, "width_edges_V": width_edges_V, "directions": directions, "counts": counts, "W1_global": W1_global, "C1": C1, "F1": F1, "R1": R1, "frequency_Hz": frequency_Hz, "slope_centers_V_s": slope_centers_V_s, "W1": W1, "cell_medians_V": cell_medians_V, "cell_sigma_V": cell_sigma_V, "undefined_reasons": undefined_reasons, "excluded_cells": excluded_cells, "exclude_mixed_cells": EXCLUDE_MIXED_CELLS, "P": P, "fine_energy_J": fine_energy_J, "fine_time_s": fine_time_s, "power_energy_J": power_energy_J, "power_time_s": power_time_s, "power_amplitude_edges_V": power_amplitude_edges_V, "power_slope_edges_V_s": power_slope_edges_V_s, "power_bin_ratio": POWER_BIN_RATIO, "power_parameters": power_parameters, "noise_seeds": [run["crossings"].params["noise_seed"] for run in chirp_runs]}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved characterization: {CHARACTERIZATION_FILE} ({CHARACTERIZATION_FILE.stat().st_size / 1e6:.3g} MB)")

# Plot the last chirp run, with the characterized baseline for ZOH steps.
if simulate_chirp and PLOTTING.enabled and adc is not None:
    adc.zoh      = reconstruction.zoh_from_crossings(chirp, chirp_runs[-1]["crossings"], baseline_width_V)  # Start at Vin(0) and step by direction times the baseline width.
    subplot_rows = PLOTTING.validate(adc)              # Drop unavailable traces with a printed notice.
    empirical_plots.plot_run(adc, subplot_rows)

if not build_matrices: print(f"Characterization exists: {CHARACTERIZATION_FILE}; nothing to do")


#In[]:
# Load the characterization from disk (evaluation uses only what it contains) and show its matrices

with CHARACTERIZATION_FILE.open("rb") as stream:
    matrices = pickle.load(stream)
print(f"Loaded matrices: {CHARACTERIZATION_FILE}")

if PLOT_MATRICES:
    figures = {
        "W1":    chirp_plots.plot_width_matrices(matrices["W1"], matrices["cell_medians_V"], matrices["cell_sigma_V"], matrices["baseline_width_V"], matrices["directions"], matrices["amplitude_edges_V"], matrices["slope_edges_V_s"], color_mode=COLOR_MODE, nominal_width_V=matrices["nominal_width_V"])[0],
        "P":     chirp_plots.plot_power_matrix(matrices["P"], matrices["power_amplitude_edges_V"], matrices["power_slope_edges_V_s"])[0],
    }
    for matrix_name, (figure, axis) in chirp_plots.plot_frequency_matrices(matrices["frequency_Hz"], matrices["F1"], matrices["R1"], matrices["C1"], matrices["amplitude_edges_V"], matrices["slope_edges_V_s"]).items(): figures[matrix_name] = figure
    for matrix_name, figure in figures.items():
        plot_file = RESULTS_DIR / f"characterization_{matrix_name}.png"
        chirp_plots.save_matrix(figure, plot_file)
        print(f"Saved {matrix_name} plot: {plot_file}")
    plt.show()


#In[]:
# Input signals: load and condition each signal, then build (or load) its D1 time-occupancy matrix

signal_amplitude_edges_V = characterization.bin_limits(SIGNAL_VIN_BINS_V)
signal_slope_edges_V_s   = characterization.bin_limits(SIGNAL_DVIN_BINS_V_S, mirrored=True, logarithmic=True)
signal_shape             = (len(signal_amplitude_edges_V) - 1, len(signal_slope_edges_V_s) - 1)
inputs                   = globals().get("inputs", {})  # Per signal: conditioned input Timeseries, its D1, and the D1 grid.

def load_conditioned(signal_name):
    """Load a stored signal and scale it into the ADC input range."""
    with (SIGNALS_DIR / f"{signal_name}.pkl").open("rb") as stream:
        signal = pickle.load(stream)
    if "ecg" in signal.name.lower():
        signal.data *= 0.8
        signal.data += 0.2
    if "eeg" in signal.name.lower():
        signal.data *= 0.08
        signal.data += 0.5
    if "gsr" in signal.name.lower():
        signal.data  = signal.data[500000:600000]   # Take a fraction of the recording.
        signal.time  = signal.time[500000:600000]
        signal.time -= signal.time[0]
        signal.time  = signal.time[::5]             # Sub-sample.
        signal.data  = signal.data[::5]
        signal.data *= 0.13                         # Re-scale.
        signal.data += +0.05
    return signal


for signal_name in SIGNALS:
    if signal_name == "sine":
        reference   = load_conditioned(SINE_REFERENCE)
        amplitude_V = (reference.data.max() - reference.data.min()) / 2                                          # Half the peak-to-peak of the reference.
        slew_V_s    = np.abs(np.gradient(reference.data, reference.time)).max()                                  # Reference maximum slew rate.
        signal      = signal_generator.generate_sine(frequency_Hz=slew_V_s / (2 * np.pi * amplitude_V), sampling_frequency_Hz=SINE_SAMPLING_Hz, duration_s=SINE_DURATION_s, amplitude_V=amplitude_V, offset_V=SINE_OFFSET_V)  # A sine's maximum slew rate is 2π·f·amplitude.
        print(f"sine (matches {SINE_REFERENCE}): amplitude {amplitude_V:.4f} V, frequency {slew_V_s / (2 * np.pi * amplitude_V):.3f} Hz, maximum slew rate {np.abs(np.gradient(signal.data, signal.time)).max():.2f} V/s (reference {slew_V_s:.2f} V/s)")
    else:
        signal = load_conditioned(signal_name)

    signal_id  = utils.stable_id({"time": signal.time, "data": signal.data, "amplitude_edges_V": signal_amplitude_edges_V, "slope_edges_V_s": signal_slope_edges_V_s})
    input_file = RESULTS_DIR / signal_name / "input.pkl"
    if input_file.exists():
        with input_file.open("rb") as stream:
            saved_input = pickle.load(stream)
        if saved_input["signal_id"] == signal_id:
            inputs[signal_name] = saved_input
            print(f"{signal_name}: loaded input and D1 {input_file}")
            continue
        print(f"{signal_name}: input or D1 grid changed; rebuilding {input_file}")
    with utils.timed_block(f"Statistical: input occupancy {signal_name}"):
        signal_cells  = characterization.assign_run_cells(signal, signal.time, signal_amplitude_edges_V, signal_slope_edges_V_s)
        signal_time_s = characterization.cell_time_totals(signal_cells, signal_shape)
        D1            = signal_time_s / signal_time_s.sum()
    inputs[signal_name] = {"signal_name": signal_name, "signal_id": signal_id, "input_signal": signal, "D1": D1, "amplitude_edges_V": signal_amplitude_edges_V, "slope_edges_V_s": signal_slope_edges_V_s}
    input_file.parent.mkdir(parents=True, exist_ok=True)
    with input_file.open("wb") as stream:
        pickle.dump(inputs[signal_name], stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"{signal_name}: {signal_time_s.sum():g} s; D1 {D1.shape}; total probability {D1.sum():g}; saved {input_file} ({input_file.stat().st_size / 1e6:.3g} MB)")

if PLOT_MATRICES:
    for signal_name in SIGNALS:
        signal = inputs[signal_name]["input_signal"]
        D1     = inputs[signal_name]["D1"]
        plt.figure(figsize=(10, 3))
        plt.plot(signal.time, signal.data)
        plt.ylim(0, 1)
        plt.title(signal_name)
        plt.show()
        signal_slope_V_s  = np.concatenate((SIGNAL_DVIN_BINS_V_S[::-1], SIGNAL_DVIN_BINS_V_S))  # |slope| at each mirrored slope-bin center.
        crossing_weighted = D1 * signal_slope_V_s[np.newaxis, :]                                # Crossing rate scales with time spent times |slope|.
        crossing_weighted = crossing_weighted / crossing_weighted.sum()
        signal_figure, _  = chirp_plots.plot_signal_matrices({"Time-weighted": (D1, "time-weighted, globally normalized"), "Crossing-weighted": (crossing_weighted, "time × |slope|, globally normalized")}, signal_amplitude_edges_V, signal_slope_edges_V_s)
        signal_plot_file  = RESULTS_DIR / signal_name / "D1.png"
        chirp_plots.save_matrix(signal_figure, signal_plot_file)
        print(f"Saved D1 matrix plot: {signal_plot_file}")
    plt.show()


#In[]:
# Time-domain simulation: run (or load) each signal through the ADC; store its crossings and the windowed power trace

if "matrices" not in globals():
    with CHARACTERIZATION_FILE.open("rb") as stream: matrices = pickle.load(stream)  # Only to keep test seeds distinct from the characterization seeds.
inputs         = globals().get("inputs", {})   # Filled by the input cell; anything missing is loaded from disk below.
td_runs        = globals().get("td_runs", {})  # Per signal: crossings, windowed power, seed, and run settings.
_, adc_hash, _ = storage.load_adc_definition(ROOT, ADC_NAME)

# Load saved runs; list the runs that must be simulated.
pending = {}  # signal name -> (seed, run_id, run_file)
for signal_name in SIGNALS:
    if signal_name not in inputs:
        with (RESULTS_DIR / signal_name / "input.pkl").open("rb") as stream: inputs[signal_name] = pickle.load(stream)
    signal    = inputs[signal_name]["input_signal"]
    test_seed = TEST_NOISE_SEED
    if test_seed in matrices["noise_seeds"]: raise ValueError("Test seed must differ from characterization seeds")
    run_id    = utils.stable_id({"adc_definition": adc_hash, "signal_time": signal.time, "signal_data": signal.data, "noise_seed": test_seed, "empirical": EMPIRICAL, "power_window_s": POWER_WINDOW_S})  # Changes with the ADC file, the input samples, the seed, or the simulation settings.
    run_file  = RESULTS_DIR / signal_name / f"time_domain_seed{test_seed}.pkl"
    if run_file.exists() and not FORCE_TIME_DOMAIN:
        with run_file.open("rb") as stream:
            saved_run = pickle.load(stream)
        if saved_run["run_id"] == run_id:
            td_runs[signal_name] = saved_run
            print(f"{signal_name}: loaded {run_file}; seed {test_seed}; UP {np.count_nonzero(saved_run['crossings'].data == 1)}, DOWN {np.count_nonzero(saved_run['crossings'].data == -1)}")
            continue
        print(f"{signal_name}: ADC, input, or simulation settings changed; simulating again")
    pending[signal_name] = (test_seed, run_id, run_file)

# Simulate the pending runs one after another, each with its own progress bar.
results = {}
for signal_name, (test_seed, run_id, run_file) in pending.items():
    print(f"Simulating {signal_name}: seed {test_seed}", flush=True)                      # Newline-terminated stage line; visible in any console.
    run_progress = utils.timed_progress(f"Simulating {signal_name}", 100)
    with utils.timed_block("Time-domain: simulate test signals"):
        results[signal_name] = time_domain.run_signal(ROOT, ADC_NAME, signal_name, inputs[signal_name]["input_signal"], test_seed, EMPIRICAL, POWER_WINDOW_S, progress=lambda done, total, bar=run_progress: bar(100 * done / total - 1))  # Fractional progress, including zero before the first step.
    print("")

# Report and save in signal order. What the windowed power keeps: the energy of every window is exact, so only variations faster than the window are lost.
for signal_name, (test_seed, run_id, run_file) in pending.items():
    result               = results[signal_name]
    crossings, power     = result["crossings"], result["power"]
    native               = result["native"]
    stored_metrics       = chirp_prediction.weighted_metrics(power.data[:-1], np.diff(power.time))
    stored_J             = np.sum(power.data[:-1] * np.diff(power.time))
    td_runs[signal_name] = {"adc_name": ADC_NAME, "signal_name": signal_name, "signal_id": inputs[signal_name]["signal_id"], "run_id": run_id, "adc_definition": adc_hash, "noise_seed": test_seed, "empirical": EMPIRICAL, "power_window_s": POWER_WINDOW_S, "crossings": crossings, "power": power}
    print(f"{signal_name}: seed {test_seed}; simulation {utils.format_duration(result['simulation_s'])}; UP {np.count_nonzero(crossings.data == 1)}, DOWN {np.count_nonzero(crossings.data == -1)}")
    print(f"Power trace: {native['samples']} native samples -> {len(power.data)} windows of {POWER_WINDOW_S * 1e6:g} µs; energy relative difference {(stored_J - native['energy_J']) / native['energy_J']:.3g}")
    print(f"Power sigma: native {native['sigma_W'] * 1e6:.4g} µW, windowed {stored_metrics['sigma'] * 1e6:.4g} µW; mean {native['mean_W'] * 1e6:.6g} / {stored_metrics['mean'] * 1e6:.6g} µW")
    run_file.parent.mkdir(parents=True, exist_ok=True)
    with run_file.open("wb") as stream:
        pickle.dump(td_runs[signal_name], stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved time-domain run: {run_file} ({run_file.stat().st_size / 1e6:.3g} MB)")


#In[]:
# Metrics and comparison: predict from the matrices and D1 first, then measure the time-domain runs, then compare

if "matrices" not in globals():
    with CHARACTERIZATION_FILE.open("rb") as stream: matrices = pickle.load(stream)
signal_amplitude_edges_V = characterization.bin_limits(SIGNAL_VIN_BINS_V)
signal_slope_edges_V_s   = characterization.bin_limits(SIGNAL_DVIN_BINS_V_S, mirrored=True, logarithmic=True)
signal_shape             = (len(signal_amplitude_edges_V) - 1, len(signal_slope_edges_V_s) - 1)
_, adc_hash, _           = storage.load_adc_definition(ROOT, ADC_NAME)

# Every signal stored for this ADC (not only SIGNALS), with its latest time-domain run that matches the current ADC file and settings.
inputs  = {}
td_runs = {}
for input_file in sorted(RESULTS_DIR.glob("*/input.pkl")):
    signal_name = input_file.parent.name
    with input_file.open("rb") as stream:
        saved_input = pickle.load(stream)
    if not (np.array_equal(saved_input["amplitude_edges_V"], signal_amplitude_edges_V) and np.array_equal(saved_input["slope_edges_V_s"], signal_slope_edges_V_s)):
        print(f"{signal_name}: skipped; its D1 grid differs from SIGNAL_VIN_BINS_V / SIGNAL_DVIN_BINS_V_S (run the input cell for it)")
        continue
    current_runs = []
    for run_file in sorted(input_file.parent.glob("time_domain_seed*.pkl"), key=lambda path: path.stat().st_mtime):
        with run_file.open("rb") as stream:
            saved_run = pickle.load(stream)
        if saved_run["signal_id"] == saved_input["signal_id"] and saved_run["adc_definition"] == adc_hash and saved_run["empirical"] == EMPIRICAL and saved_run["power_window_s"] == POWER_WINDOW_S: current_runs.append(saved_run)
    if not current_runs:
        print(f"{signal_name}: skipped; no time-domain run matches the current input, ADC file, and simulation settings (run the time-domain cell for it)")
        continue
    inputs[signal_name]  = saved_input
    td_runs[signal_name] = current_runs[-1]
    if len(current_runs) > 1: print(f"{signal_name}: {len(current_runs)} matching runs; using the latest (seed {current_runs[-1]['noise_seed']})")
available_signals = [name for name in SIGNALS if name in td_runs] + [name for name in td_runs if name not in SIGNALS]  # SIGNALS order first, then any other stored signal.
print(f"Signals with results: {', '.join(available_signals)}")

# Predictions: transfer each signal PMF to the ADC grids and weight the matrices.
# 𝒰t (uniform time) = 1/N on the complete signal grid. 𝒰x (uniform crossings) = time ∝ 1/C1 on the ADC grid, so D1·C1 is equal in every cell with crossings; cells without crossings or undefined C1 get no time.
crossing_cells = np.isfinite(matrices["C1"]) & (matrices["C1"] > 0)
uniform_x      = np.divide(1, matrices["C1"], out=np.zeros(matrices["C1"].shape), where=crossing_cells)
occupancies    = {
    "𝒰t": {"D1": np.full(signal_shape, 1 / np.prod(signal_shape)), "amplitude_edges_V": signal_amplitude_edges_V, "slope_edges_V_s": signal_slope_edges_V_s},
    "𝒰x": {"D1": uniform_x / uniform_x.sum(), "amplitude_edges_V": matrices["amplitude_edges_V"], "slope_edges_V_s": matrices["slope_edges_V_s"]},
}
occupancies.update({signal_name: inputs[signal_name] for signal_name in available_signals})
W1_array      = np.array([[np.full(len(matrices["width_centers_V"]), np.nan) if cell is None else cell for cell in row] for row in matrices["W1"]])  # W1 as one (amplitude, slope, width) array; NaN where a cell is undefined.
width_V       = np.broadcast_to(matrices["width_centers_V"], W1_array.shape)  # Width |ΔVin| at each width-bin center; the same in every cell.
matrix_inputs = {
    "power":     {"values": matrices["P"],            "probabilities": None,          "rates": None,          "excluded": None,                       "grid": "power", "label": "POWER, D1·P1", "unit": "µW", "scale": 1e6},              # P holds one time-averaged power per cell (P1); defined in mixed cells, never excluded.
    "rate":      {"values": matrices["frequency_Hz"], "probabilities": matrices["R1"], "rates": None,          "excluded": matrices["excluded_cells"], "grid": "adc",   "label": "RATE (time-weighted frequency), D1·R1", "unit": "Hz", "scale": 1},
    "frequency": {"values": matrices["frequency_Hz"], "probabilities": matrices["F1"], "rates": matrices["C1"], "excluded": matrices["excluded_cells"], "grid": "adc",   "label": "FREQUENCY (per crossing), D1·C1·F1", "unit": "Hz", "scale": 1},
    "width":     {"values": width_V,                  "probabilities": W1_array,      "rates": matrices["C1"], "excluded": matrices["excluded_cells"], "grid": "adc",   "label": "WIDTH (per same-direction interval), D1·C1·W1", "unit": "mV", "scale": 1e3},  # Global distortion: crossing-weighted width distribution.
}
width_directions = np.broadcast_to(np.array([[0 if direction is None else direction for direction in row] for row in matrices["directions"]])[..., None], W1_array.shape).ravel()  # Event direction (+1 UP, -1 DOWN, 0 undefined) of each (cell, width bin) weight.

def drift_metrics(widths_V, weights, directions, rate_Hz, coverage=1.0):
    """Drift of a constant-width reconstruction from the UP/DOWN mean widths: in steps (any width) and in volts at the midpoint width."""
    if not np.isclose(coverage, 1, rtol=0, atol=1e-10): return dict.fromkeys(("up_V", "down_V", "steps_per_crossing", "steps_per_s", "V_per_s"), np.nan)
    up_V               = np.sum(weights[directions > 0] * widths_V[directions > 0]) / np.sum(weights[directions > 0])  # Crossing-weighted mean UP width.
    down_V             = np.sum(weights[directions < 0] * widths_V[directions < 0]) / np.sum(weights[directions < 0])  # Crossing-weighted mean DOWN width.
    steps_per_crossing = -(up_V - down_V) / (up_V + down_V)                                                            # η: reconstruction drift per same-direction interval in units of the reconstruction width; positive drifts up.
    return {"up_V": up_V, "down_V": down_V, "steps_per_crossing": steps_per_crossing, "steps_per_s": steps_per_crossing * rate_Hz, "V_per_s": -(up_V - down_V) / 2 * rate_Hz}  # V/s at the midpoint width (w̄↑ + w̄↓)/2, the only width with no gain-error term.

matrix_results = {}
with utils.timed_block("Statistical: matrix predictions"):
    for occupancy_name, occupancy in occupancies.items():
        adc_grids = {
            "power": chirp_prediction.remap_occupancy(occupancy["D1"], occupancy["amplitude_edges_V"], occupancy["slope_edges_V_s"], matrices["power_amplitude_edges_V"], matrices["power_slope_edges_V_s"]),
            "adc":   chirp_prediction.remap_occupancy(occupancy["D1"], occupancy["amplitude_edges_V"], occupancy["slope_edges_V_s"], matrices["amplitude_edges_V"], matrices["slope_edges_V_s"]),
        }
        matrix_results[occupancy_name] = {}
        for magnitude, settings in matrix_inputs.items():
            sample            = chirp_prediction.matrix_samples(adc_grids[settings["grid"]], settings["values"], settings["probabilities"], settings["rates"], settings["excluded"])
            sample["metrics"] = chirp_prediction.weighted_metrics(sample["values"], sample["weights"], sample["coverage"])
            matrix_results[occupancy_name][magnitude] = sample
            print(f"{occupancy_name}: {settings['label']} characterization support {sample['coverage']:.6%}; time in excluded mixed cells {sample['excluded_mass']:.6%}")
        width_sample = matrix_results[occupancy_name]["width"]
        matrix_results[occupancy_name]["drift"] = drift_metrics(width_sample["values"], width_sample["weights"], width_directions, width_sample["weights"].sum(), width_sample["coverage"])  # Σ D1·C1·W1 = Σ D1·C1: same-direction interval rate.

# Time-domain measurements: frequency statistics include reversals and use complete intervals; widths skip reversals (same as characterization); power is the stored windowed trace.
td_results = {}
for signal_name in available_signals:
    run         = td_runs[signal_name]
    intervals_s = np.diff(run["crossings"].time)
    frequency   = 1 / intervals_s
    records     = characterization.interval_records(inputs[signal_name]["input_signal"], run["crossings"])
    widths_V    = np.array([record[2] for record in records])  # |ΔVin| between consecutive same-direction crossings.
    directions  = np.array([record[3] for record in records])  # Direction of each same-direction interval.
    power       = run["power"]
    duration_s  = power.time[-1] - power.time[0]
    td_results[signal_name] = {
        "power":     {"values": power.data[:-1], "weights": np.diff(power.time)},  # Left-held windows; the final value has no duration.
        "rate":      {"values": frequency, "weights": intervals_s},
        "frequency": {"values": frequency, "weights": np.ones_like(frequency)},
        "width":     {"values": widths_V, "weights": np.ones_like(widths_V)},     # One weight per same-direction interval: crossing-weighted.
    }
    if len(run["crossings"].time) == 0: td_results[signal_name]["rate"] = {"values": np.array([0.0]), "weights": np.array([duration_s])}
    for sample in td_results[signal_name].values(): sample["metrics"] = chirp_prediction.weighted_metrics(sample["values"], sample["weights"])
    td_results[signal_name]["drift"] = drift_metrics(widths_V, np.ones_like(widths_V), directions, len(widths_V) / duration_s)
    print(f"\n{signal_name}: measured full-record event rate {len(run['crossings'].time) / duration_s:g} Hz; complete inter-event intervals cover {intervals_s.sum() / duration_s:.6%} of recording time; same-direction intervals {len(widths_V)}, reversals skipped {len(intervals_s) - len(widths_V)}; power windows {run['power_window_s'] * 1e6:g} µs")

# Comparison: 𝒰t, 𝒰x, D1-weighted matrices, and time domain for each signal and magnitude.
for signal_name in available_signals:
    for magnitude, settings in matrix_inputs.items():
        options = {"𝒰t": matrix_results["𝒰t"][magnitude], "𝒰x": matrix_results["𝒰x"][magnitude], "D1": matrix_results[signal_name][magnitude], "TD": td_results[signal_name][magnitude]}
        if 0:
            print(f"\n{signal_name} — {settings['label']} ({settings['unit']})")
            print(f"{'metric':>8}" + "".join(f"{name:>18}" for name in options))
            for metric in ("mean", "median", "sigma"):
                print(f"{metric:>8}" + "".join(f"{sample['metrics'][metric] * settings['scale']:18.6g}" for sample in options.values()))
        if PLOT_HISTORGRAMS:
            all_values = np.concatenate([sample["values"][np.isfinite(sample["values"]) & (sample["weights"] > 0)] for sample in options.values()])
            if not len(all_values): continue
            edges = np.histogram_bin_edges(all_values, bins=128)
            plt.figure(figsize=(6, 3))
            for name, sample in options.items():
                valid = np.isfinite(sample["values"]) & (sample["weights"] > 0)
                total = sample["weights"].sum()
                if total <= 0: continue
                mass, _ = np.histogram(sample["values"][valid], bins=edges, weights=sample["weights"][valid] / total)
                plt.stairs(mass, edges * settings["scale"], label=f"{name} (support {sample.get('coverage', 1):.1%})")
            plt.title(signal_name)
            plt.xlabel(f"{settings['label']} ({settings['unit']})")
            plt.ylabel("Probability per bin (supported values)")
            plt.legend()
            plt.tight_layout()
            plt.show()

# Summary table: 𝒰t, 𝒰x, then per signal its D1 properties above the TD column and Model beside it; every row comes from the same fixed-width layout.
uniform_column = [("𝒰t", matrix_results["𝒰t"]), ("𝒰x", matrix_results["𝒰x"])]
signal_columns = [(name, td_results[name], matrix_results[name]) for name in available_signals]
label_width    = 10                                   # Row labels.
width          = 12                                   # Every value column.

def table_row(label, uniform_cells, signal_cells, bar="|"):
    """One row: label, uniform cells, then per signal ' | ' + TD cell + Model cell, and a closing bar."""
    text = f"{label:<{label_width}}" + "".join(f"{cell:>{width}}" for cell in uniform_cells)
    for td_cell, model_cell in signal_cells: text += f" {bar} " + f"{td_cell:>{width}}{model_cell:>{width}}"
    return text + f" {bar}"

def table_rule():
    """A separator with '+' exactly where the rows have bars."""
    return table_row("", [""] * len(uniform_column), [("", "")] * len(signal_columns), bar="+").replace(" ", "-")

# Input properties from D1 only (signal grid, quantized to its bin centers); shown above the TD column. Uniform columns have no signal: "-".
signal_amplitude_centers_V = SIGNAL_VIN_BINS_V
signal_slope_centers_V_s   = np.concatenate((-np.asarray(SIGNAL_DVIN_BINS_V_S)[::-1], SIGNAL_DVIN_BINS_V_S))
input_properties           = {}
for signal_name in available_signals:
    D1                           = inputs[signal_name]["D1"]
    occupied_amplitudes_V        = signal_amplitude_centers_V[D1.sum(axis=1) > 0]
    occupied_slopes_V_s          = np.abs(signal_slope_centers_V_s[D1.sum(axis=0) > 0])
    amplitude_V                  = (occupied_amplitudes_V.max() - occupied_amplitudes_V.min()) / 2  # Half the occupied peak-to-peak.
    max_slew_V_s                 = occupied_slopes_V_s.max()
    bandwidth_Hz                 = max_slew_V_s / (2 * np.pi * amplitude_V)  # Exact for a sine; for other signals the lowest bandwidth compatible with this slew and amplitude.
    input_properties[signal_name] = {"amplitude": f"{amplitude_V:.3g} V", "bandwidth": f"{bandwidth_Hz:.3g} Hz", "max slew": f"{max_slew_V_s:.3g} V/s", "asymmetry": "-", "activity": "-"}  # Asymmetry and activity are not computed yet.

print("")
print(table_row("", [name for name, _ in uniform_column], [(name, "") for name, _, _ in signal_columns]))
print(table_row("", [""] * len(uniform_column), [("TD", "Model")] * len(signal_columns)))
print(table_rule())
print("INPUT (from D1)")
for property_name in ("amplitude", "bandwidth", "max slew", "asymmetry", "activity"):
    print(table_row(property_name, ["-"] * len(uniform_column), [(input_properties[name][property_name], "") for name, _, _ in signal_columns]))
for magnitude, settings in matrix_inputs.items():
    print(table_rule())
    print(f"{settings['label']} ({settings['unit']})")
    for metric in ("mean", "median", "sigma"):
        print(table_row(metric, [f"{results[magnitude]['metrics'][metric] * settings['scale']:.5g}" for _, results in uniform_column], [(f"{td_result[magnitude]['metrics'][metric] * settings['scale']:.5g}", f"{model_result[magnitude]['metrics'][metric] * settings['scale']:.5g}") for _, td_result, model_result in signal_columns]))
print(table_rule())
print("DRIFT (same-direction intervals, UP vs DOWN of D1·C1·W1)")
drift_rows = {"w̄ UP mV": ("up_V", 1e3), "w̄ DOWN mV": ("down_V", 1e3), "step/x": ("steps_per_crossing", 1), "step/s": ("steps_per_s", 1), "mV/s": ("V_per_s", 1e3)}  # step/x and step/s hold for any constant width; mV/s uses the midpoint width.
for row_label, (key, scale) in drift_rows.items():
    print(table_row(row_label, [f"{results['drift'][key] * scale:.5g}" for _, results in uniform_column], [(f"{td_result['drift'][key] * scale:.5g}", f"{model_result['drift'][key] * scale:.5g}") for _, td_result, model_result in signal_columns]))
print(table_rule())

# Timing summary and the time-domain vs statistical cost comparison.
utils.print_timing_summary()
totals        = {label: total for label, calls, total, max_s, last_s in utils.timing_rows()}
time_domain_s = sum(value for label, value in totals.items() if label.startswith("Time-domain"))
statistical_s = sum(value for label, value in totals.items() if label.startswith("Statistical"))
if time_domain_s > 0 and statistical_s > 0: print(f"\nTime-domain total {utils.format_duration(time_domain_s)} vs statistical total {utils.format_duration(statistical_s)}: ratio {time_domain_s / statistical_s:.6g}x")
