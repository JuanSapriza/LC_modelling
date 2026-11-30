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


ROOT                        = pathlib.Path(__file__).resolve().parent       # Repository root used to locate the ADC definition.
ADC_NAME                    = "rtvcm_adc"                                    # Factory filename in adc/definitions, without .py.
AMPLITUDE_LOW_V             = 0.0                                           # Minimum chirp voltage.
AMPLITUDE_HIGH_V            = 1.0                                           # Maximum chirp voltage.
CHARAC_VIN_BINS_V           = np.linspace(0.1,1.0,40)                        # Amplitude bin centers; midpoint limits, outermost bins extend to ±inf.
SLOPES_V_s                  = np.logspace(-1,3,20)                        # Positive ramp slopes; each produces one upward/downward triangle.
CHARAC_DVIN_BINS_V_S        = SLOPES_V_s                                   # Slope bin centers; geometric midpoint edges, innermost bins reach zero, mirrored.
RUNS_N                      = 10                                             # Number of independent runs of the complete chirp.
NEW_NOISE_SEED              = True                                          # Advance the reproducible noise-seed sequence before each run.
CHARAC_DEV_NORM_W_BINS      = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2]     # Positive width-deviation bin centers; geometric midpoint edges, mirrored.
CROSSINGS_FILE              = ROOT / "runs" / "characterizations" / f"{ADC_NAME}_chirp_crossings.pkl"  # Input chirp and event Timeseries only.
CHARACTERIZATION_FILE       = ROOT / "runs" / "characterizations" / f"{ADC_NAME}_chirp_widths.pkl"     # Width histograms, normalization, and bin coordinates.
PLOT_MATRICES               = True                                          # Show WW using cell median hue and dispersion color strength.
COLOR_MODE                  = "relative"                                    # Hue: "relative" (0–200%), "difference" (deviation), or "difference signed" (direction times deviation).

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

chirp = signal_generator.generate_ramp_chirp(
    amplitude_low_V  = AMPLITUDE_LOW_V,
    amplitude_high_V = AMPLITUDE_HIGH_V,
    slopes_V_s       = SLOPES_V_s,
)
print(f"Chirp: {chirp.time[-1] - chirp.time[0]:g} s, {len(SLOPES_V_s)} slope settings")


#In[]:
# Run the ADC and retain only signed crossing Timeseries

adc, _, _     = storage.load_adc_definition(ROOT, ADC_NAME)
adc.verbose   = False
crossing_runs = []

for run_index in range(RUNS_N):
    adc.reset(new_noise_seed=NEW_NOISE_SEED)
    adc.load_input_signal(chirp)
    adc.run(fs_Hz=EMPIRICAL.sampling_frequency_Hz, adaptive_sampling=EMPIRICAL.adaptive_sampling)  # In-place percent bar updates within each run.
    crossings                      = timeseries.Timeseries(f"Crossings {run_index + 1}", time=adc.get_eb_tx_s(), data=adc.get_eb_dirs(), f_Hz=None, time_dtype=np.float64)
    crossings.params["noise_seed"] = adc.comps.noise.seed
    crossing_runs.append(crossings)
    print(f"Run {run_index + 1}/{RUNS_N}: UP {np.count_nonzero(crossings.data == 1)}, DOWN {np.count_nonzero(crossings.data == -1)}")


#In[]:
# Save the input and event records

CROSSINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
with CROSSINGS_FILE.open("wb") as stream:
    pickle.dump({"input_signal": chirp, "crossing_runs": crossing_runs}, stream, protocol=pickle.HIGHEST_PROTOCOL)
print(f"Saved input and crossings: {CROSSINGS_FILE}")


#In[]:
# Load the input and crossings for characterization

with CROSSINGS_FILE.open("rb") as stream:
    saved_runs = pickle.load(stream)
chirp         = saved_runs["input_signal"]
crossing_runs = saved_runs["crossing_runs"]
del saved_runs


#In[]:
# Reduce consecutive same-direction crossings to (Vin, Vin', width, direction)

characterization_array = []
progress               = utils.timed_progress("Reducing crossing runs", len(crossing_runs))
for run_index, crossings in enumerate(crossing_runs):
    characterization_array.extend(characterization.interval_records(chirp, crossings))
    progress(run_index)
print("")
print(f"Same-direction intervals: {len(characterization_array)}")


#In[]:
# Group records into independent amplitude/slope cells

amplitude_edges_V                          = characterization.bin_limits(CHARAC_VIN_BINS_V)
slope_edges_V_s                            = characterization.bin_limits(CHARAC_DVIN_BINS_V_S, mirrored=True, logarithmic=True)
characterization_matrix, undefined_reasons = characterization.group_records(characterization_array, amplitude_edges_V, slope_edges_V_s, return_reasons=True)


#In[]:
# Find the baseline and histogram normalized width deviations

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

C1                           = characterization.normalize_histograms(counts, globally=True)  # WC in the heatmaps.
W1                           = characterization.normalize_histograms(counts)                 # WW in the heatmaps.
cell_medians_V, cell_sigma_V = characterization.cell_statistics(characterization_matrix)
print(f"Count in defined cells: {sum(int(cell.sum()) for row in counts for cell in row if cell is not None)}")


#In[]:
# Save the completed characterization

CHARACTERIZATION_FILE.parent.mkdir(parents=True, exist_ok=True)
with CHARACTERIZATION_FILE.open("wb") as stream:
    pickle.dump({"adc_name": ADC_NAME, "amplitude_edges_V": amplitude_edges_V, "slope_edges_V_s": slope_edges_V_s, "deviation_edges": deviation_edges, "baseline_width_V": baseline_width_V, "width_edges_V": width_edges_V, "directions": directions, "counts": counts, "C1": C1, "W1": W1, "cell_medians_V": cell_medians_V, "cell_sigma_V": cell_sigma_V, "undefined_reasons": undefined_reasons}, stream, protocol=pickle.HIGHEST_PROTOCOL)
print(f"Saved characterization: {CHARACTERIZATION_FILE}")


#In[]:
# Plot the last run using the characterized baseline for ZOH steps
%matplotlib inline

if PLOTTING.enabled:
    adc.zoh      = reconstruction.zoh_from_crossings(chirp, crossing_runs[-1], baseline_width_V)  # Start at Vin(0) and step by direction times the baseline width.
    subplot_rows = PLOTTING.validate(adc)              # Drop unavailable traces with a printed notice.
    empirical_plots.plot_run(adc, subplot_rows)


#In[]:
# Show the global and cell-conditioned width matrices

if PLOT_MATRICES: chirp_plots.plot_width_matrices(W1, cell_medians_V, cell_sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, color_mode=COLOR_MODE)
if PLOTTING.enabled or PLOT_MATRICES: plt.show()
