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
from tools import timeseries
from tools import utils


#In[]:
# Settings
FORCE_RUN                   = False                                         # Run fresh simulations and rebuild matrices; retain the empirical results.
BUILD_MATRICES              = False                                         # Rebuild matrices from saved empirical runs without simulating.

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
SIGNAL_FILE                 = ROOT / "signals" / "data" / "chirp.pkl"        # Input Timeseries pickle used for D1 and its export filename.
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
        pickle.dump({"adc_name": ADC_NAME, "amplitude_edges_V": amplitude_edges_V, "slope_edges_V_s": slope_edges_V_s, "deviation_edges": deviation_edges, "baseline_width_V": baseline_width_V, "width_edges_V": width_edges_V, "directions": directions, "counts": counts, "C1": C1, "W1": W1, "cell_medians_V": cell_medians_V, "cell_sigma_V": cell_sigma_V, "undefined_reasons": undefined_reasons, "P": P, "fine_energy_J": fine_energy_J, "fine_time_s": fine_time_s, "power_energy_J": power_energy_J, "power_time_s": power_time_s, "power_amplitude_edges_V": power_amplitude_edges_V, "power_slope_edges_V_s": power_slope_edges_V_s, "power_bin_ratio": POWER_BIN_RATIO, "power_parameters": power_runs[0].params["power_parameters"]}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved characterization: {CHARACTERIZATION_FILE}")


#In[]:
# Plot the last run using the characterized baseline for ZOH steps
%matplotlib inline

if FORCE_RUN and PLOTTING.enabled:
    adc.zoh      = reconstruction.zoh_from_crossings(chirp, crossing_runs[-1], baseline_width_V)  # Start at Vin(0) and step by direction times the baseline width.
    subplot_rows = PLOTTING.validate(adc)              # Drop unavailable traces with a printed notice.
    empirical_plots.plot_run(adc, subplot_rows)


#In[]:
# Load the compact matrices; every following cell works without empirical runs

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
# Load the input Timeseries for its time-conditioned probability distribution

with SIGNAL_FILE.open("rb") as stream:
    signal = pickle.load(stream)

# Apply transformations to the signal

# ECG
# signal.data *= 0.8
# signal.data += 0.2

# EEG
# signal.data *= 0.03
# signal.data += 0.5

print(f"Input signal: {signal.name}; {signal.time[-1] - signal.time[0]:g} s")

# Assign the input to its own amplitude/slope grid using the shared cell partition
signal_amplitude_edges_V = characterization.bin_limits(SIGNAL_VIN_BINS_V)
signal_slope_edges_V_s   = characterization.bin_limits(SIGNAL_DVIN_BINS_V_S, mirrored=True, logarithmic=True)
signal_cells            = characterization.assign_run_cells(signal, signal.time, signal_amplitude_edges_V, signal_slope_edges_V_s)

# Accumulate time in every signal cell and normalize over the entire matrix
signal_time_s = characterization.cell_time_totals(signal_cells, (len(signal_amplitude_edges_V) - 1, len(signal_slope_edges_V_s) - 1))
D1            = signal_time_s / signal_time_s.sum()
print(f"D1: {D1.shape}; assigned time: {signal_time_s.sum():g} s; total probability: {D1.sum():g}")

# Show log-scaled input probabilities from 1E-6 to 1E-1; zero is transparent and 1E-1 saturates black
if PLOT_MATRICES:
    signal_figure, _ = chirp_plots.plot_signal_matrix(D1, signal_amplitude_edges_V, signal_slope_edges_V_s)
    signal_plot_file = CHARACTERIZATION_FILE.with_name(f"{CHARACTERIZATION_FILE.stem}_D1_{SIGNAL_FILE.stem}.png")
    chirp_plots.save_matrix(signal_figure, signal_plot_file)
    print(f"Saved D1 matrix plot: {signal_plot_file}")
if PLOTTING.enabled or PLOT_MATRICES: plt.show()
