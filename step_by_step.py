#In[]:
# Imports
%reload_ext autoreload
%autoreload 2

import pathlib
import pickle
import numpy as np
import matplotlib.pyplot as plt

from signals import generator as signal_generator
from model import storage
from model import simulation
from model import chirp_characterization as characterization
from model import chirp_plots
from model import empirical_plots
from model import reconstruction
from model import distributions
from model import chirp_prediction
from tools import timeseries
from tools import utils


#In[]:
# Settings
FORCE_RUN                   = False                                         # Run fresh simulations and rebuild matrices; retain the empirical results.
BUILD_MATRICES              = True                                         # Rebuild matrices from saved empirical runs without simulating.
RUN_TESTS                   = True                                          # Fresh, reproducible empirical test runs; independent of characterization.
TEST_NOISE_SEED             = 20261201                                      # First test-run seed; following signals use consecutive seeds.

ROOT                        = pathlib.Path(__file__).resolve().parent       # Repository root used to locate the ADC definition.
ADC_NAME                    = "mock/snh"                                   # Factory path in adc/definitions, without .py.
AMPLITUDE_LOW_V             = 0.0                                           # Minimum chirp voltage.
AMPLITUDE_HIGH_V            = 1.0                                           # Maximum chirp voltage.
CHARAC_VIN_BINS_V           = np.linspace(0.1,1.0,40)                        # Amplitude bin centers; midpoint limits, outermost bins extend to ±inf.
SLOPES_V_S                  = np.logspace(-1,3,20)                        # Positive ramp slopes; each produces one upward/downward triangle.
CHARAC_DVIN_BINS_V_S        = SLOPES_V_S                                   # Slope bin centers; geometric midpoint edges, innermost bins reach zero, mirrored.
RUNS_N                      = 20                                             # Number of independent runs of the complete chirp.
NEW_NOISE_SEED              = True                                          # Advance the reproducible noise-seed sequence before each run.
CHARAC_DEV_NORM_W_BINS      = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2]     # Positive width-deviation bin centers; geometric midpoint edges, mirrored.
CROSSINGS_FILE              = ROOT / "runs" / "characterizations" / f"{ADC_NAME}_chirp_crossings.pkl"  # Input, crossings, power Timeseries, and timestamp cell assignments.
CHARACTERIZATION_FILE       = ROOT / "outputs" / "characterizations" / f"{ADC_NAME}_chirp_widths.pkl"  # Compact matrices and their coordinates; independent of empirical runs.
PLOT_MATRICES               = True                                          # Show WW using cell median hue and dispersion color strength.
POWER_BIN_RATIO             = 1                                             # Group this many amplitude and slope bins for the power matrix.
COLOR_MODE                  = "relative"                                    # Hue: "relative" (0–200%), "difference" (deviation), or "difference signed" (direction times deviation).
CHIRP_FILE                  = ROOT / "signals" / "data" / "chirp.pkl"      # Generated characterization chirp, stored as a Timeseries.
SIGNAL_FILE                 = CHIRP_FILE                                    # Use the unchanged characterization waveform as the first control signal.
SIGNAL_VIN_BINS_V           = np.linspace(0.1, 1.0, 40)                     # Independent signal amplitude centers; arithmetic midpoint limits with overflow bins.
SIGNAL_DVIN_BINS_V_S        = np.logspace(-1, 3, 20)                        # Independent positive slope centers; geometric limits mirrored about zero.

EMPIRICAL = simulation.EmpiricalSimulationParameters(
    sampling_frequency_Hz   = 100_000,                  # Fixed-step frequency when adaptive sampling is None.
    adaptive_sampling       = [0.05, 0.45, 1e5, 1e6],   # [V0, V1, fs0, fs1] for comparator-controlled timesteps.
)


PLOTTING = simulation.PlottingParameters(
    enabled  = True,                                         # Plot empirical traces from the last run only.
    subplots = [                                             # One shared-time row per list; all traces use marked post-step lines.
        ["self.comps.Vin.outs_V", "self.lvls_V", "self.zoh.data"],  # Input, held level, and baseline-width ZOH reconstruction.
        ["self.ress_V", "self.comps.Vlsb_up.outs_V", "self.comps.Vlsb_dn.outs_V"],  # Residue and crossing references.
        ["self.comps.cmp_up.outs_V", "self.comps.cmp_dn.outs_V"],  # Analog comparator outputs.
        ["self.ups", "self.dns"],                            # Recorded digital crossing decisions.
    ],
)


#In[]:
# Generate the input chirp

if FORCE_RUN:
    chirp = signal_generator.generate_ramp_chirp(
        amplitude_low_V  = AMPLITUDE_LOW_V,
        amplitude_high_V = AMPLITUDE_HIGH_V,
        slopes_V_s      = SLOPES_V_S,
    )
    CHIRP_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHIRP_FILE.open("wb") as stream:
        pickle.dump(chirp, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Chirp: {chirp.time[-1] - chirp.time[0]:g} s, {len(SLOPES_V_S)} slope settings")
    print(f"Saved chirp Timeseries: {CHIRP_FILE}")


#In[]:
# Run the ADC and assign each simulation timestamp to the fine characterization grid

if FORCE_RUN:
    adc, _, _         = storage.load_adc_definition(ROOT, ADC_NAME)
    adc.verbose       = False
    crossing_runs     = []
    power_runs        = []
    cell_runs         = []
    amplitude_edges_V = characterization.bin_limits(CHARAC_VIN_BINS_V)
    slope_edges_V_s   = characterization.bin_limits(CHARAC_DVIN_BINS_V_S, mirrored=True, logarithmic=True)

    for run_index in range(RUNS_N):
        adc.reset(new_noise_seed=NEW_NOISE_SEED)
        adc.load_input_signal(chirp)
        adc.run(fs_Hz=EMPIRICAL.sampling_frequency_Hz, adaptive_sampling=EMPIRICAL.adaptive_sampling)  # In-place percent bar updates within each run.
        cell_runs.append(characterization.assign_run_cells(chirp, adc.sim_input_signal.time, amplitude_edges_V, slope_edges_V_s))
        power_runs.append(adc.power)
        crossings                      = timeseries.Timeseries(f"Crossings {run_index + 1}", time=adc.get_eb_tx_s(), data=adc.get_eb_dirs(), f_Hz=None, time_dtype=np.float64)
        crossings.params["noise_seed"] = adc.comps.noise.seed
        crossing_runs.append(crossings)
        print(f"Run {run_index + 1}/{RUNS_N}: UP {np.count_nonzero(crossings.data == 1)}, DOWN {np.count_nonzero(crossings.data == -1)}")


#In[]:
# Save the input, event and power records, and shared cell assignments

if FORCE_RUN:
    CROSSINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CROSSINGS_FILE.open("wb") as stream:
        pickle.dump({"input_signal": chirp, "crossing_runs": crossing_runs, "power_runs": power_runs, "cell_runs": cell_runs, "amplitude_edges_V": amplitude_edges_V, "slope_edges_V_s": slope_edges_V_s}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved input, crossings, power, and cells: {CROSSINGS_FILE}")


#In[]:
# Load the saved runs and their grid for characterization

if BUILD_MATRICES and not FORCE_RUN:
    with CROSSINGS_FILE.open("rb") as stream:
        saved_runs = pickle.load(stream)
    chirp             = saved_runs["input_signal"]
    crossing_runs     = saved_runs["crossing_runs"]
    power_runs        = saved_runs["power_runs"]
    cell_runs         = saved_runs["cell_runs"]
    amplitude_edges_V = saved_runs["amplitude_edges_V"]
    slope_edges_V_s   = saved_runs["slope_edges_V_s"]
    del saved_runs


#In[]:
# Reduce consecutive same-direction crossings to (Vin, Vin', width, direction)

if FORCE_RUN or BUILD_MATRICES:
    characterization_array = []
    record_cells           = []
    progress               = utils.timed_progress("Reducing crossing runs", len(crossing_runs))
    for run_index, crossings in enumerate(crossing_runs):
        characterization_array.extend(characterization.interval_records(chirp, crossings))
        record_cells.extend(characterization.crossing_cells(crossings, cell_runs[run_index]))
        progress(run_index)
    print("")
    print(f"Same-direction intervals: {len(characterization_array)}")


#In[]:
# Group records into independent amplitude/slope cells

if FORCE_RUN or BUILD_MATRICES:
    characterization_matrix, undefined_reasons = characterization.group_records(characterization_array, amplitude_edges_V, slope_edges_V_s, return_reasons=True, cell_indices=record_cells)


#In[]:
# Find the baseline and histogram normalized width deviations

if FORCE_RUN or BUILD_MATRICES:
    baseline_width_V                  = characterization.median_width(characterization_matrix)
    deviation_edges                   = characterization.bin_limits(CHARAC_DEV_NORM_W_BINS, mirrored=True, logarithmic=True)
    counts, width_edges_V, directions = characterization.width_histograms(characterization_matrix, baseline_width_V, deviation_edges)
    print(f"Median-of-medians width: {baseline_width_V} V")
    print(f"Defined cells: {sum(cell is not None for row in counts for cell in row)}")
    for amplitude_index, row in enumerate(counts):
        for slope_index, cell in enumerate(row):
            if cell is None and undefined_reasons[amplitude_index][slope_index] is None: undefined_reasons[amplitude_index][slope_index] = "undefined baseline width"
    for message in chirp_plots.undefined_cell_messages(undefined_reasons, amplitude_edges_V, slope_edges_V_s): print(message)


#In[]:
# Normalize globally (C1) and within each cell (W1)

if FORCE_RUN or BUILD_MATRICES:
    C1                           = characterization.normalize_histograms(counts, globally=True)  # WC in the heatmaps.
    W1                           = characterization.normalize_histograms(counts)                 # WW in the heatmaps.
    cell_medians_V, cell_sigma_V = characterization.cell_statistics(characterization_matrix)
    print(f"Count in defined cells: {sum(int(cell.sum()) for row in counts for cell in row if cell is not None)}")


#In[]:
# Accumulate power energy and time across all runs, then combine neighboring fine cells

if FORCE_RUN or BUILD_MATRICES:
    fine_energy_J = np.zeros((len(amplitude_edges_V) - 1, len(slope_edges_V_s) - 1))
    fine_time_s   = np.zeros_like(fine_energy_J)
    progress      = utils.timed_progress("Averaging power runs", len(power_runs))
    for run_index, power in enumerate(power_runs):
        energy_J, exposure_s = characterization.power_totals(power, cell_runs[run_index], fine_energy_J.shape)
        fine_energy_J       += energy_J
        fine_time_s         += exposure_s
        progress(run_index)
    print("")
    P, power_energy_J, power_time_s, power_amplitude_edges_V, power_slope_edges_V_s = characterization.coarse_power(fine_energy_J, fine_time_s, amplitude_edges_V, slope_edges_V_s, POWER_BIN_RATIO)
    print(f"Power grid: {P.shape}; mean over characterization time: {fine_energy_J.sum() / fine_time_s.sum() * 1e6:g} µW")


#In[]:
# Save the completed characterization

if FORCE_RUN or BUILD_MATRICES:
    CHARACTERIZATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHARACTERIZATION_FILE.open("wb") as stream:
        pickle.dump({"adc_name": ADC_NAME, "amplitude_edges_V": amplitude_edges_V, "slope_edges_V_s": slope_edges_V_s, "deviation_edges": deviation_edges, "baseline_width_V": baseline_width_V, "width_edges_V": width_edges_V, "directions": directions, "counts": counts, "C1": C1, "W1": W1, "cell_medians_V": cell_medians_V, "cell_sigma_V": cell_sigma_V, "undefined_reasons": undefined_reasons, "P": P, "fine_energy_J": fine_energy_J, "fine_time_s": fine_time_s, "power_energy_J": power_energy_J, "power_time_s": power_time_s, "power_amplitude_edges_V": power_amplitude_edges_V, "power_slope_edges_V_s": power_slope_edges_V_s, "power_bin_ratio": POWER_BIN_RATIO, "power_parameters": power_runs[0].params["power_parameters"], "noise_seeds": [crossings.params["noise_seed"] for crossings in crossing_runs]}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved characterization: {CHARACTERIZATION_FILE}")


#In[]:
# Plot the last run using the characterized baseline for ZOH steps
%matplotlib inline

if FORCE_RUN and PLOTTING.enabled:
    adc.zoh      = reconstruction.zoh_from_crossings(chirp, crossing_runs[-1], baseline_width_V)  # Start at Vin(0) and step by direction times the baseline width.
    subplot_rows = PLOTTING.validate(adc)              # Drop unavailable traces with a printed notice.
    empirical_plots.plot_run(adc, subplot_rows)


#In[]:
# Load the compact matrices; evaluation never uses in-memory characterization results

with CHARACTERIZATION_FILE.open("rb") as stream:
    matrices = pickle.load(stream)
amplitude_edges_V       = matrices["amplitude_edges_V"]
slope_edges_V_s         = matrices["slope_edges_V_s"]
deviation_edges         = matrices["deviation_edges"]
baseline_width_V        = matrices["baseline_width_V"]
width_edges_V           = matrices["width_edges_V"]
directions              = matrices["directions"]
counts                  = matrices["counts"]
C1                      = matrices["C1"]
W1                      = matrices["W1"]
cell_medians_V          = matrices["cell_medians_V"]
cell_sigma_V            = matrices["cell_sigma_V"]
undefined_reasons       = matrices["undefined_reasons"]
P                       = matrices["P"]
P1                      = P  # One time-averaged power per cell; stored under the original P key.
power_amplitude_edges_V = matrices["power_amplitude_edges_V"]
power_slope_edges_V_s   = matrices["power_slope_edges_V_s"]
print(f"Loaded matrices: {CHARACTERIZATION_FILE}")

#In[]:
# Show the cell-conditioned width matrix

if PLOT_MATRICES:
    width_figure, _ = chirp_plots.plot_width_matrices(W1, cell_medians_V, cell_sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, color_mode=COLOR_MODE)
    width_plot_file = CHARACTERIZATION_FILE.with_suffix(".png")
    chirp_plots.save_matrix(width_figure, width_plot_file)
    print(f"Saved width matrix plot: {width_plot_file}")


#In[]:
# Inspect one width cell and its stored histogram
WIDTH_VIN_INDEX  = 20  # Zero-based amplitude row, counted from the bottom of the matrix.
WIDTH_DVIN_INDEX = 0  # Zero-based signed-slope column, counted from the left.

if PLOT_MATRICES:
    width_cell_figure, _, _ = chirp_plots.plot_width_cell_histogram(W1, cell_medians_V, cell_sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, width_edges_V, WIDTH_VIN_INDEX, WIDTH_DVIN_INDEX, color_mode=COLOR_MODE, undefined_reasons=undefined_reasons)
    width_cell_plot_file    = CHARACTERIZATION_FILE.with_name(f"{CHARACTERIZATION_FILE.stem}_cell_{WIDTH_VIN_INDEX}_{WIDTH_DVIN_INDEX}.png")
    chirp_plots.save_matrix(width_cell_figure, width_cell_plot_file)
    print(f"Saved selected width cell and histogram: {width_cell_plot_file}")


#In[]:
# Show mean power in the coarser amplitude/slope cells

if PLOT_MATRICES:
    power_figure, _ = chirp_plots.plot_power_matrix(P, power_amplitude_edges_V, power_slope_edges_V_s)
    power_plot_file = CHARACTERIZATION_FILE.with_name(f"{CHARACTERIZATION_FILE.stem}_power.png")
    chirp_plots.save_matrix(power_figure, power_plot_file)
    print(f"Saved power matrix plot: {power_plot_file}")


#In[]:
# Get test signals; the chirp control is the unchanged characterization waveform

with SIGNAL_FILE.open("rb") as stream:
    signal = pickle.load(stream)
signals = {"chirp": signal}


#In[]:
# Compute time occupancy for each signal and add Uniform = 1/N on each complete grid

signal_amplitude_edges_V = characterization.bin_limits(SIGNAL_VIN_BINS_V)
signal_slope_edges_V_s   = characterization.bin_limits(SIGNAL_DVIN_BINS_V_S, mirrored=True, logarithmic=True)
signal_shape            = (len(signal_amplitude_edges_V) - 1, len(signal_slope_edges_V_s) - 1)
power_shape             = P.shape
D1_matrices             = {"Uniform": {"signal": np.full(signal_shape, 1 / np.prod(signal_shape)), "power": np.full(power_shape, 1 / np.prod(power_shape))}}

for signal_name, signal in signals.items():
    signal_cells             = characterization.assign_run_cells(signal, signal.time, signal_amplitude_edges_V, signal_slope_edges_V_s)
    signal_time_s            = characterization.cell_time_totals(signal_cells, signal_shape)
    D1                       = signal_time_s / signal_time_s.sum()
    power_cells              = characterization.assign_run_cells(signal, signal.time, power_amplitude_edges_V, power_slope_edges_V_s)
    power_signal_time_s      = characterization.cell_time_totals(power_cells, power_shape)
    D1_matrices[signal_name] = {"signal": D1, "power": power_signal_time_s / power_signal_time_s.sum()}
    print(f"{signal_name}: {signal_time_s.sum():g} s; D1 {D1.shape}; total probability {D1.sum():g}")
    if PLOT_MATRICES:
        signal_figure, _ = chirp_plots.plot_signal_matrix(D1, signal_amplitude_edges_V, signal_slope_edges_V_s)
        signal_plot_file = CHARACTERIZATION_FILE.with_name(f"{CHARACTERIZATION_FILE.stem}_D1_{signal_name}.png")
        chirp_plots.save_matrix(signal_figure, signal_plot_file)
        print(f"Saved D1 matrix plot: {signal_plot_file}")
print(f"Uniform: 1/{np.prod(signal_shape)} in every signal-grid cell; 1/{np.prod(power_shape)} in every power-grid cell")


#In[]:
# Run fresh empirical simulations with reproducible test seeds and retain the native arrays

test_runs = {}
if RUN_TESTS:
    progress = utils.timed_progress("Simulating test signals", len(signals))
    for signal_index, (signal_name, signal) in enumerate(signals.items()):
        test_seed = TEST_NOISE_SEED + signal_index
        if test_seed in matrices["noise_seeds"]: raise ValueError("Test seed must differ from characterization seeds")
        test_adc, _, _            = storage.load_adc_definition(ROOT, matrices["adc_name"])
        test_adc.verbose          = False
        test_adc.comps.noise.seed = test_seed
        test_adc.reset()
        test_adc.load_input_signal(signal)
        test_adc.run(fs_Hz=EMPIRICAL.sampling_frequency_Hz, adaptive_sampling=EMPIRICAL.adaptive_sampling)
        crossings                     = timeseries.Timeseries(f"{signal_name} test crossings", time=test_adc.get_eb_tx_s(), data=test_adc.get_eb_dirs(), f_Hz=None, time_dtype=np.float64)
        crossings.params["noise_seed"] = test_seed
        test_runs[signal_name]         = {"input_signal": signal, "crossings": crossings, "power": test_adc.power, "noise_seed": test_seed}
        print(f"\n{signal_name}: seed {test_seed}; UP {np.count_nonzero(crossings.data == 1)}, DOWN {np.count_nonzero(crossings.data == -1)}")
        progress(signal_index)
    print("")


#In[]:
# List magnitudes and their metrics; sigma is the population standard deviation, 3σ is not μ+3σ

MAGNITUDES = {
    "power": {
        "label":        "Power",
        "conditioning": "Time occupancy: D1 weights the cell-average powers in P1",
        "empirical":    "Instantaneous power",
        "model":        "Cell-average power",
        "unit":         "µW",
        "scale":        1e6,
        "metrics": {
            "mean":        "Mean",
            "median":      "Median",
            "sigma":       "Standard deviation",
            "three_sigma": "3 × standard deviation",
        },
    },
}


#In[]:
# Compute ground-truth metrics from the full native power trace, weighted by interval duration

ground_truth = {}
if RUN_TESTS:
    for signal_name, run in test_runs.items():
        power        = run["power"]
        distribution = distributions.power_histogram(power.time, power.data)
        mean, sigma  = distributions.extract_power_metrics(distribution)
        median       = distributions.extract_power_median(distribution)
        ground_truth[signal_name] = {"power": {"mean": mean, "median": median, "sigma": sigma, "three_sigma": 3 * sigma}}


#In[]:
# Compute model-only metrics; Uniform is evaluated once, independently of every empirical run

model_metrics = {}
if RUN_TESTS:
    for signal_name, occupancy in D1_matrices.items():
        metrics, _, coverage       = chirp_prediction.power_metrics(occupancy["power"], P1)
        model_metrics[signal_name] = {"power": metrics}
        print(f"{signal_name}: power characterization support {coverage:.6%}; missing time probability {1 - coverage:.6g}")
        if not np.isclose(coverage, 1, rtol=0, atol=1e-10): print("Full-signal metrics are undefined; unsupported time is not renormalized")
    print("Model metrics describe cell-average powers; empirical metrics describe instantaneous power.")


#In[]:
# Compare completed metrics; empirical results never feed back into model predictions

if RUN_TESTS:
    for signal_name in signals:
        print(f"\n{signal_name} — time-conditioned power")
        for metric, label in MAGNITUDES["power"]["metrics"].items():
            scale     = MAGNITUDES["power"]["scale"]
            measured  = ground_truth[signal_name]["power"][metric] * scale
            predicted = model_metrics[signal_name]["power"][metric] * scale
            uniform   = model_metrics["Uniform"]["power"][metric] * scale
            print(f"  {label}: ground truth {measured:.6g} µW; D1-weighted {predicted:.6g} µW; Uniform {uniform:.6g} µW")


#In[]:
# Collect the three power samples; build your own histograms from these

if RUN_TESTS:
    power_values_W = P1.ravel()                                       # Characterized cell-average powers.
    td_power       = test_runs["chirp"]["power"]
    power_samples  = {
        "P1 (uniform)":      {"values_W": power_values_W, "weights": np.full(power_values_W.size, 1 / power_values_W.size)},
        "P1 weighted by D1": {"values_W": power_values_W, "weights": D1_matrices["chirp"]["power"].ravel()},
        "tdP":               {"values_W": td_power.data[:-1], "weights": np.diff(td_power.time) / (td_power.time[-1] - td_power.time[0])},
    }
    for sample_name, sample in power_samples.items(): print(f"{sample_name}: {len(sample['values_W'])} values, weight sum {sample['weights'].sum():.6f}")
# if PLOTTING.enabled or PLOT_MATRICES: plt.show()


#In[]:
# Continuous-time windowed mean power; exact on the non-uniform left-held trace
# Check here!

# This number affects visualization, but not the computation of the metrics :)
bins_n = 128

def moving_average_time(series, window_s):
    """Causal time-weighted moving average of a left-held series, exact on a non-uniform time base."""
    t, p       = np.asarray(series.time, dtype=float), np.asarray(series.data, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(p[:-1] * np.diff(t))))            # Exact integral of the left-held trace.
    starts     = np.maximum(t - window_s, t[0])                                # Window start, clipped at the trace start.
    idx        = np.searchsorted(t, starts, side="right") - 1                  # Start falls inside [t[idx], t[idx+1]).
    past       = cumulative[idx] + p[idx] * (starts - t[idx])                  # Integral from t0 to the window start.
    elapsed    = t - starts
    return timeseries.Timeseries(f"{series.name} (avg {window_s*1e6:.0f} µs)", time=t,
                                 data=(cumulative - past) / np.maximum(elapsed, window_s),
                                 f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)

def histogram_metrics(counts, edges):
    """Return approximate mean, median and standard deviation from histogram counts."""
    counts = np.asarray(counts, dtype=float)
    edges  = np.asarray(edges, dtype=float)
    if edges.size != counts.size + 1: raise ValueError("Expected one more edge than counts")
    if np.any(counts < 0) or not np.all(np.isfinite(counts)): raise ValueError("Counts must be finite and nonnegative")
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0): raise ValueError("Edges must be finite and increasing")
    if counts.sum() == 0: return np.nan, np.nan, np.nan

    centers    = (edges[:-1] + edges[1:]) / 2
    weights    = counts / counts.sum()
    mean       = np.sum(weights * centers)
    std        = np.sqrt(np.sum(weights * (centers - mean)**2))
    cumulative = np.cumsum(counts)
    halfway    = counts.sum() / 2
    index      = np.searchsorted(cumulative, halfway, side="left")
    before     = cumulative[index] - counts[index]
    median     = edges[index] + (halfway - before) / counts[index] * (edges[index + 1] - edges[index])

    return mean, median, std

plt.figure(figsize=(6,3))

c, b = np.histogram(power_values_W, weights=np.full(power_values_W.size, 1 / power_values_W.size), bins=bins_n)
bins_uniform = b
c = np.array(c)
c1 = c / np.sum(c)
plt.plot(bins_uniform[:-1], c1, label='U1', color='gray', linewidth=3, alpha=0.5)

mean, median, std = histogram_metrics(c1, bins_uniform)
plt.axvline(x=mean    , color='lightgray', linewidth=2, linestyle=':'  )
plt.axvline(x=median  , color='lightgray', linewidth=2, linestyle='-'  )
plt.axvline(x=mean+std, color='lightgray', linewidth=2, linestyle=':'  )

c, b = np.histogram(power_values_W, weights= D1_matrices["chirp"]["power"].ravel(), bins=bins_uniform)
b = b[:-1]
c = np.array(c)
c1 = c / np.sum(c)
plt.plot(bins_uniform[:-1], c1, label='P1.D1', color='k', linestyle='--', linewidth=2)

mean, median, std = histogram_metrics(c1, bins_uniform)
plt.axvline(x=mean    , color='k', linestyle=':'  )
plt.axvline(x=median  , color='k', linestyle='-'  )
plt.axvline(x=mean+std, color='k', linestyle=':'  )


for POWER_WINDOW_s in np.logspace(-1, 2, 5 )*1e-3:
    power_avg = moving_average_time(td_power, POWER_WINDOW_s)
    c, b = np.histogram(power_avg.data, bins=bins_uniform)
    b = b[:-1]
    c = np.array(c)
    c1 = c / np.sum(c)
    plt.plot(bins_uniform[:-1], c1, label=f'td {POWER_WINDOW_s:1.1e}s')

# It doesnt matter which window size, they all behave more or less the same way
# (that's the point!!)
mean, median, std = histogram_metrics(c1, bins_uniform)
plt.axvline(x=mean    , color='r', linestyle=':'  )
plt.axvline(x=median  , color='r', linestyle='-'  )
plt.axvline(x=mean+std, color='r', linestyle=':'  )


plt.legend(loc='upper right')
plt.xscale('log')
plt.show()


#In[]:
# Power metrics from data and from one shared histogram; candidate replacement for the exploratory cell above

PULSES_PER_WINDOW = 100                                                        # Crossing pulses contained by one averaging window.
bins_n            = 128                                                        # Shared histogram bins; visualization only, data metrics never bin.

def moving_average_time(series, window_s):
    """Causal time-weighted moving average of a left-held series, exact on a non-uniform time base."""
    t, p       = np.asarray(series.time, dtype=float), np.asarray(series.data, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(p[:-1] * np.diff(t))))       # Exact integral of the left-held trace.
    starts     = np.maximum(t - window_s, t[0])                                # Window start, clipped at the trace start.
    idx        = np.searchsorted(t, starts, side="right") - 1                  # Start falls inside [t[idx], t[idx+1]).
    past       = cumulative[idx] + p[idx] * (starts - t[idx])                  # Integral from t0 to the window start.
    elapsed    = t - starts
    return timeseries.Timeseries(f"{series.name} (avg {window_s*1e6:.0f} µs)", time=t,
                                 data=(cumulative - past) / np.maximum(elapsed, window_s),
                                 f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)

def histogram_metrics(counts, edges):
    """Return approximate mean, median and standard deviation from histogram counts."""
    counts = np.asarray(counts, dtype=float)
    edges  = np.asarray(edges, dtype=float)
    if edges.size != counts.size + 1: raise ValueError("Expected one more edge than counts")
    if np.any(counts < 0) or not np.all(np.isfinite(counts)): raise ValueError("Counts must be finite and nonnegative")
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0): raise ValueError("Edges must be finite and increasing")
    if counts.sum() == 0: return np.nan, np.nan, np.nan
    centers    = (edges[:-1] + edges[1:]) / 2
    weights    = counts / counts.sum()
    mean       = np.sum(weights * centers)
    std        = np.sqrt(np.sum(weights * (centers - mean)**2))
    cumulative = np.cumsum(counts)
    halfway    = counts.sum() / 2
    index      = np.searchsorted(cumulative, halfway, side="left")
    before     = cumulative[index] - counts[index]
    median     = edges[index] + (halfway - before) / counts[index] * (edges[index + 1] - edges[index])
    return mean, median, std

def weighted_metrics(values_W, weights):
    """Mean, median and sigma of a weighted sample, computed directly without binning."""
    values_W, weights = np.asarray(values_W, dtype=float), np.asarray(weights, dtype=float)
    finite = np.isfinite(values_W) & (weights > 0)
    return {"mean":   distributions.distribution_mean(values_W[finite], weights[finite]),
            "median": distributions.distribution_median(values_W[finite], weights[finite]),
            "sigma":  distributions.distribution_sigma(values_W[finite], weights[finite])}

# One averaging window, sized by the run's own crossing rate: PULSES_PER_WINDOW mean inter-crossing intervals.
# Long enough to average over many crossing pulses; always a small, fixed fraction of the record; no per-signal tuning.
duration_s         = td_power.time[-1] - td_power.time[0]
crossings_n        = len(test_runs["chirp"]["crossings"].time)
POWER_LPF_WINDOW_s = duration_s * PULSES_PER_WINDOW / max(crossings_n, 1)      # Without crossings, fall back to the whole record.
print(f"Averaging window {POWER_LPF_WINDOW_s*1e6:.4g} µs = {PULSES_PER_WINDOW} mean inter-crossing intervals of {crossings_n} crossings in {duration_s:.4g} s")

power_avg      = moving_average_time(td_power, POWER_LPF_WINDOW_s)
started        = power_avg.time >= td_power.time[0] + POWER_LPF_WINDOW_s       # Skip the zero-power startup transient.
td_durations_s = np.diff(power_avg.time)
td_values_W    = power_avg.data[started][:-1]                                  # The final timestamp has no forward duration.
td_weights     = td_durations_s[started[:-1]]                                  # Elapsed time, not the adaptive timestamp count.
td_weights    /= td_weights.sum()

options = {
    "U":     {"values_W": power_samples["P1 (uniform)"]["values_W"],      "weights": power_samples["P1 (uniform)"]["weights"]},
    "P1·D1": {"values_W": power_samples["P1 weighted by D1"]["values_W"], "weights": power_samples["P1 weighted by D1"]["weights"]},
    "TD":    {"values_W": td_values_W,                                    "weights": td_weights},
}

joint_W = np.concatenate([option["values_W"] for option in options.values()])
edges_W = np.linspace(joint_W.min(), joint_W.max(), bins_n + 1)                # Shared range so no curve silently loses mass.

METRIC_NAMES = ("mean", "median", "sigma")
for option in options.values():
    counts, _                = np.histogram(option["values_W"], bins=edges_W, weights=option["weights"])
    option["from histogram"] = dict(zip(METRIC_NAMES, histogram_metrics(counts, edges_W)))
    option["from data"]      = weighted_metrics(option["values_W"], option["weights"])

scale = 1e6
print(f"\nPower metrics in µW; histogram with {bins_n} shared bins over {joint_W.min()*scale:.4g}–{joint_W.max()*scale:.4g} µW")
print(f"{'metric':>8}" + "".join(f"{name:>14}{variant:>8}" for name in options for variant in ("hist", "data")))
for metric in METRIC_NAMES:
    print(f"{metric:>8}" + "".join(f"{option[variant][metric]*scale:22.4f}" for option in options.values() for variant in ("from histogram", "from data")))

plt.figure(figsize=(6, 3))
styles = {"U": {"color": "lightgray", "linewidth": 3, "alpha": .5}, "P1·D1": {"color": "k", "linestyle": "--", "linewidth": 2}, "TD": {"color": "r", "linewidth": 1.5}}
for name, option in options.items():
    counts, _ = np.histogram(option["values_W"], bins=edges_W, weights=option["weights"])
    plt.plot(edges_W[:-1], counts / counts.sum(), label=name, **styles[name])
    mean, median, std = (option["from histogram"][metric] for metric in METRIC_NAMES)
    color = styles[name]["color"]
    plt.axvline(x=mean,         color=color, linewidth=2, linestyle=':')
    plt.axvline(x=median,       color=color, linewidth=2, linestyle='-')
    plt.axvline(x=mean + std,   color=color, linewidth=2, linestyle=':')
plt.legend(loc="upper right")
plt.xscale("log")
plt.xlabel("Power (W)")
plt.ylabel("Probability per bin")
plt.show()
