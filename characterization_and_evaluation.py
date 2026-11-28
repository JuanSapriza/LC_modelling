#In[]:
# Black-box characterization of level width and decay, and its evaluation.
#
# Part 1 runs the ADC with simple stimuli: DC holds solve the level width w and
# decay velocity v from event rates, and ramps from 1 to 100 V/s build the
# width matrix (fine amplitude cells, signed slopes mirrored around 0) and the
# power matrix (coarser cells, pooled energy over dwell time). Every slope is
# run twice: up from 0 to 1 and down from 1 to 0. Everything is saved to one
# file.
# Part 2 loads that file back, plots the matrices, and checks the predictions
# against measurements. Because the evaluation only reads the file, it cannot
# use information that is not in the characterization itself.

from pathlib import Path
import pickle

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from adc.definitions import mock_dac_adc, mock_offinj_adc, mock_sh_adc
from signals import generator as signal_generator
from tools import utils
from model import level_observation, level_characterization, matrices


#In[]:
# Settings

MAKE_ADC                      = mock_offinj_adc.make_adc   # ADC under test: mock_dac / offinj / sh .make_adc
OUTPUT                        = Path(__file__).resolve().parent / "outputs" / "dc_characterization"
FS_HZ                         = 50e3                       # sampling frequency of every simulation
CHARAC_WIDTH_DC_BINS_V        = np.linspace(0., 1., 7)     # DC hold amplitudes; they solve w and v
CHARAC_WIDTH_AMPLITUDE_BINS_V = np.linspace(0., 1., 64)    # amplitude cells of the width matrix
CHARAC_WIDTH_SLOPE_BINS_V     = np.geomspace(1., 100., 32) # slope magnitudes; the first solves w and v, the rest check it
CHARAC_POWER_AMPLITUDE_BINS_V = np.linspace(0., 1., 8)     # coarser amplitude cells of the power matrix
CHARAC_POWER_SLOPE_BINS_V     = np.geomspace(1., 100., 8)  # coarser |slope| cells of the power matrix
HOLD_S                        = 1.                         # duration of one DC hold
SETTLE_S                      = .05                        # ignored start of each hold (level settling)
REPS                          = 10                         # noisy repetitions per stimulus
TRIANGLE_HZ                   = 2.                         # frequency of the triangle check signal
PROBE_FACTORS                 = [.8, 1., 1.2]              # near-cancellation slopes: factor * decay speed
PROBE_EVENTS_N                = 70                         # events wanted per probe slope (~10 per level)
PROBE_SWEEPS_MAX              = 40                         # sweep cap for slopes where events never appear


#In[]:
# Part 1 - characterization
#
# Two black-box rate measurements per level solve w and v (UP direction):
#   DC hold  : input does not move, the level decays -> dc_rate  = -v / w
#   slow ramp: the input slope adds to the level motion
#                                             -> ramp_rate = (s - v) / w
#   =>  w = s / (ramp_rate - dc_rate)   and   v = -w * dc_rate
# Levels where the DC is quiet, or where the ramp does not speed events up,
# stay unmeasured (NaN) instead of being guessed.
# The DOWN direction is solved separately, never from UP numbers: DC holds
# cannot excite DOWN events (the level only decays downward, so a hold
# produces UP refresh events), so w_down and v_down come from a linear fit of
# the DOWN rate against slope over the down ramps, rate = (s - v_down)/w_down.
# The width and power matrices use the ramp runs only (no DC steps).

adc_dut = MAKE_ADC()                    # fresh ADC; the probe runner copies it for every run


#In[]:
# Cell boundaries of the amplitude grids, and the slope columns of the width
# matrix (negative slopes on the left, positive on the right, touching at 0).

def slope_edges(slopes):
    """Geometric cell boundaries around logarithmically spaced slopes."""
    ratio = np.sqrt(slopes[1:] / slopes[:-1])
    return np.concatenate((slopes[:1] / ratio[0], np.sqrt(slopes[:-1] * slopes[1:]), slopes[-1:] * ratio[-1]))


dc_step_V     = CHARAC_WIDTH_DC_BINS_V[1] - CHARAC_WIDTH_DC_BINS_V[0]
width_step_V  = CHARAC_WIDTH_AMPLITUDE_BINS_V[1] - CHARAC_WIDTH_AMPLITUDE_BINS_V[0]
width_edges_V = np.concatenate(([CHARAC_WIDTH_AMPLITUDE_BINS_V[0] - width_step_V / 2], CHARAC_WIDTH_AMPLITUDE_BINS_V + width_step_V / 2))
power_step_V  = CHARAC_POWER_AMPLITUDE_BINS_V[1] - CHARAC_POWER_AMPLITUDE_BINS_V[0]
power_edges_V = np.concatenate(([CHARAC_POWER_AMPLITUDE_BINS_V[0] - power_step_V / 2], CHARAC_POWER_AMPLITUDE_BINS_V + power_step_V / 2))
power_slope_edges_V_s = slope_edges(CHARAC_POWER_SLOPE_BINS_V)
slope_columns_V_s     = np.concatenate((-CHARAC_WIDTH_SLOPE_BINS_V[::-1], CHARAC_WIDTH_SLOPE_BINS_V))  # -100..-1 then +1..+100


#In[]:
# Stimulus signals: DC holds at every DC level, plus an up ramp (0 -> 1) and a
# down ramp (1 -> 0) per slope magnitude. Adding slopes to
# CHARAC_WIDTH_SLOPE_BINS_V, levels to the bins, or more repetitions is all it
# takes to extend the characterization.

dc_signals = []
for level_V in CHARAC_WIDTH_DC_BINS_V:
    for rep in range(REPS):
        dc_signals.append(signal_generator.generate_hold(level_V, HOLD_S))

ramp_signals = {}   # one full 0..1 sweep per signed slope
for slope_V_s in CHARAC_WIDTH_SLOPE_BINS_V:
    ramp_signals[+slope_V_s] = signal_generator.generate_linear_probe(0., +slope_V_s, 1. / slope_V_s)
    ramp_signals[-slope_V_s] = signal_generator.generate_linear_probe(1., -slope_V_s, 1. / slope_V_s)


#In[]:
# Run the ADC on every signal. One run = the ADC simulated on one signal; a run
# records the event times and directions (what a black box sees) plus the
# internal level trace, which only the mock ADCs have (used for the reference
# comparison at the end). Ramp runs also record the native power trace.

dc_runs = []
show = utils.timed_progress("DC holds", len(dc_signals))
for i, signal in enumerate(dc_signals):
    dc_runs.append(level_observation.run_level_probe(adc_dut, signal, FS_HZ, 1000 + i))
    show(i)

ramp_runs = {}
for slope_V_s in CHARAC_WIDTH_SLOPE_BINS_V:
    up_runs, down_runs = [], []
    show = utils.timed_progress(f"{slope_V_s:g} V/s up ramp", REPS)
    for rep in range(REPS):
        up_runs.append(level_observation.run_level_probe(adc_dut, ramp_signals[+slope_V_s], FS_HZ, 2000 + rep, power=True))
        show(rep)
    show = utils.timed_progress(f"{slope_V_s:g} V/s down ramp", REPS)
    for rep in range(REPS):
        down_runs.append(level_observation.run_level_probe(adc_dut, ramp_signals[-slope_V_s], FS_HZ, 3000 + rep, power=True))
        show(rep)
    ramp_runs[slope_V_s] = {"up": up_runs, "down": down_runs}


#In[]:
# Directional event rates. Column 0 = UP events, column 1 = DOWN. The DC rate
# pools hold-run events after the settling time; the ramp rate table keeps
# every signed slope column, with dwell time measured from each run's input
# trace (so partly covered cells are normalized correctly).

def count_events(runs, settle_s):
    """UP and DOWN event counts pooled over runs, ignoring the settling time."""
    counts = np.zeros(2, dtype=int)
    for run in runs:
        settled = run.events_s > settle_s
        counts[0] += int(np.sum(run.directions[settled] == 1))
        counts[1] += int(np.sum(run.directions[settled] == -1))
    return counts


dc_rate_Hz = np.zeros((len(CHARAC_WIDTH_DC_BINS_V), 2))
for i_level in range(len(CHARAC_WIDTH_DC_BINS_V)):
    runs = dc_runs[i_level * REPS:(i_level + 1) * REPS]
    dc_rate_Hz[i_level] = count_events(runs, SETTLE_S) / ((HOLD_S - SETTLE_S) * REPS)

ramp_rate_Hz, ramp_counts, ramp_dwell_s = {}, {}, {}
for slope_V_s in CHARAC_WIDTH_SLOPE_BINS_V:
    for signed_V_s, direction in ((+slope_V_s, "up"), (-slope_V_s, "down")):
        stats = level_characterization.trace_cell_rates(CHARAC_WIDTH_AMPLITUDE_BINS_V, ramp_runs[slope_V_s][direction])
        ramp_rate_Hz[signed_V_s] = np.stack([stats["up_rate_Hz"], stats["down_rate_Hz"]], axis=-1)
        ramp_counts[signed_V_s]  = stats["counts"]
        ramp_dwell_s[signed_V_s] = stats["dwell_s"]


#In[]:
# Solve w and v per DC level from the UP rates. The DC holds give the rate at
# each DC level; the matching ramp rate comes from binning the first slope's
# up-ramp events into DC-level cells (dwell measured from the traces).

dc_up         = dc_rate_Hz[:, 0]
solve_stats   = level_characterization.trace_cell_rates(CHARAC_WIDTH_DC_BINS_V, ramp_runs[CHARAC_WIDTH_SLOPE_BINS_V[0]]["up"])
ramp_up       = solve_stats["up_rate_Hz"]
solvable      = (dc_up > 0) & (ramp_up > dc_up)  # both rates measurable, ramp faster
width_up_V    = np.where(solvable, CHARAC_WIDTH_SLOPE_BINS_V[0] / (ramp_up - dc_up), np.nan)
decay_up_V_s  = np.where(solvable, -dc_up * width_up_V, np.nan)


#In[]:
# Solve w_down and v_down per DC level, from the DOWN rates of the down ramps
# only. A hold cannot excite DOWN events, so there is no DC anchor for this
# direction; instead the DOWN rate is fitted against slope,
#   rate_down = (s - v_down) / w_down,
# over every magnitude where the cell measured at least MIN_FIT_EVENTS_N DOWN
# events and a nonzero rate. Fewer than 3 usable magnitudes, or a
# nonpositive fit slope, stay NaN.

MIN_FIT_EVENTS_N = 10

down_rate_Hz   = np.zeros((len(CHARAC_WIDTH_DC_BINS_V), len(CHARAC_WIDTH_SLOPE_BINS_V)))
down_counts_n  = np.zeros((len(CHARAC_WIDTH_DC_BINS_V), len(CHARAC_WIDTH_SLOPE_BINS_V)), dtype=int)
for j, slope_V_s in enumerate(CHARAC_WIDTH_SLOPE_BINS_V):
    stats = level_characterization.trace_cell_rates(CHARAC_WIDTH_DC_BINS_V, ramp_runs[slope_V_s]["down"])
    down_rate_Hz[:, j]  = stats["down_rate_Hz"]
    down_counts_n[:, j] = stats["counts"][:, 1]

width_down_V   = np.full(len(CHARAC_WIDTH_DC_BINS_V), np.nan)
decay_down_V_s = np.full(len(CHARAC_WIDTH_DC_BINS_V), np.nan)
for i in range(len(CHARAC_WIDTH_DC_BINS_V)):
    usable = (down_counts_n[i] >= MIN_FIT_EVENTS_N) & (down_rate_Hz[i] > 0)
    if np.sum(usable) >= 3:
        fit_slope, fit_intercept = np.polyfit(CHARAC_WIDTH_SLOPE_BINS_V[usable], down_rate_Hz[i][usable], 1)
        if fit_slope > 0:
            width_down_V[i]   = 1. / fit_slope
            decay_down_V_s[i] = -fit_intercept / fit_slope


#In[]:
# Width and power matrices from the ramp runs only (no DC steps)
#
# Width: one sample per complete interval between consecutive events,
# width = |slope| * interval * direction of the event ending the interval,
# assigned to the amplitude cell of the interval's midpoint.
# Up ramps fill the positive slope columns, down ramps
# the negative columns: every interval of a ramp goes to the column of the
# ramp's sign, no filtering by event direction.
# Power: pooled energy / pooled dwell time per coarse power cell. Both ramp
# directions of a magnitude add their dwell and energy to the same |slope| bin
# (geometric cell boundaries), so slow ramps weigh more: they spend more time
# per volt.

width_samples = [[[] for col in slope_columns_V_s] for amp in CHARAC_WIDTH_AMPLITUDE_BINS_V]  # widths per (amplitude, slope column)


def collect_widths(runs, slope_V_s, column):
    """Append signed widths using the ending event's direction and the midpoint cell."""
    for run in runs:
        times = run.events_s
        mids    = 0.5 * (times[:-1] + times[1:])
        widths  = abs(slope_V_s) * np.diff(times) * run.directions[1:]
        mid_V   = np.interp(mids, run.time_s, run.input_V)
        cells   = matrices.amplitude_cell_indices(mid_V, CHARAC_WIDTH_AMPLITUDE_BINS_V)
        inside  = (cells >= 0) & (cells < len(CHARAC_WIDTH_AMPLITUDE_BINS_V))
        for i, w in zip(cells[inside], widths[inside]):
            width_samples[i][column].append(w)


power_dwell_s  = np.zeros((len(CHARAC_POWER_AMPLITUDE_BINS_V), len(CHARAC_POWER_SLOPE_BINS_V)))
power_energy_J = np.zeros((len(CHARAC_POWER_AMPLITUDE_BINS_V), len(CHARAC_POWER_SLOPE_BINS_V)))

for j, slope_V_s in enumerate(CHARAC_WIDTH_SLOPE_BINS_V):
    collect_widths(ramp_runs[slope_V_s]["up"],   +slope_V_s, len(CHARAC_WIDTH_SLOPE_BINS_V) + j)
    collect_widths(ramp_runs[slope_V_s]["down"], -slope_V_s, len(CHARAC_WIDTH_SLOPE_BINS_V) - 1 - j)
    k = min(int(np.searchsorted(power_slope_edges_V_s, slope_V_s)) - 1, len(CHARAC_POWER_SLOPE_BINS_V) - 1)  # power-slope bin of this magnitude
    show = utils.timed_progress(f"matrices {slope_V_s:g} V/s", 2 * REPS)
    for rep, run in enumerate(ramp_runs[slope_V_s]["up"] + ramp_runs[slope_V_s]["down"]):
        # native power trace, split where the input crosses a power-cell boundary
        origin_V  = run.input_V[0]                                         # ramp start amplitude
        crossings = (power_edges_V - origin_V) / slope_V_s                 # input crosses each edge at these times
        crossings = crossings[(crossings > 0) & (crossings < run.time_s[-1])]
        grid_s    = np.unique(np.concatenate((run.power_time_s, crossings)))
        grid_W    = run.power_W[np.clip(np.searchsorted(run.power_time_s, grid_s, side="right") - 1, 0, len(run.power_time_s) - 1)]
        mid_V     = origin_V + slope_V_s * (0.5 * (grid_s[:-1] + grid_s[1:]))
        dt_s      = np.diff(grid_s)
        power_dwell_s[:, k]  += np.histogram(mid_V, bins=power_edges_V, weights=dt_s)[0]
        power_energy_J[:, k] += np.histogram(mid_V, bins=power_edges_V, weights=dt_s * grid_W[:-1])[0]
        show(rep)

width_mean_V   = np.full((len(CHARAC_WIDTH_AMPLITUDE_BINS_V), len(slope_columns_V_s)), np.nan)
width_median_V = np.full((len(CHARAC_WIDTH_AMPLITUDE_BINS_V), len(slope_columns_V_s)), np.nan)
width_sigma_V  = np.full((len(CHARAC_WIDTH_AMPLITUDE_BINS_V), len(slope_columns_V_s)), np.nan)
width_counts_n = np.zeros((len(CHARAC_WIDTH_AMPLITUDE_BINS_V), len(slope_columns_V_s)), dtype=int)
width_direction_counts_n = np.zeros((len(CHARAC_WIDTH_AMPLITUDE_BINS_V), len(slope_columns_V_s), 2), dtype=int)  # UP, DOWN interval counts
for i in range(len(CHARAC_WIDTH_AMPLITUDE_BINS_V)):
    for j in range(len(slope_columns_V_s)):
        samples = width_samples[i][j]
        if samples:
            magnitudes = np.abs(samples)
            width_mean_V[i, j]   = np.mean(magnitudes)
            width_median_V[i, j] = np.median(magnitudes)
            width_sigma_V[i, j]  = np.std(magnitudes)
            width_counts_n[i, j] = len(samples)
            width_direction_counts_n[i, j, 0] = np.count_nonzero(np.asarray(samples) > 0)
            width_direction_counts_n[i, j, 1] = np.count_nonzero(np.asarray(samples) < 0)
power_W = np.divide(power_energy_J, power_dwell_s, out=np.full_like(power_energy_J, np.nan), where=power_dwell_s > 0)


#In[]:
# Show the solved levels and save the characterization

print("DC level V   DC rate UP/DOWN Hz   ramp UP/DOWN Hz   width UP/DOWN mV   decay UP/DOWN V/s")
for i, level_V in enumerate(CHARAC_WIDTH_DC_BINS_V):
    print(f"{level_V:9.3f}   {dc_up[i]:12.2f}/{dc_rate_Hz[i, 1]:5.2f}   {solve_stats['up_rate_Hz'][i]:9.2f}/{solve_stats['down_rate_Hz'][i]:5.2f}   {width_up_V[i] * 1e3:8.2f}/{width_down_V[i] * 1e3:7.2f}   {decay_up_V_s[i]:8.3f}/{decay_down_V_s[i]:7.3f}")

characterization = {
    "dc_bins_V":                CHARAC_WIDTH_DC_BINS_V,        # amplitudes where w and v are measured
    "width_amplitude_bins_V":   CHARAC_WIDTH_AMPLITUDE_BINS_V, # amplitude cells of the width matrix
    "width_slope_columns_V_s":  slope_columns_V_s,             # signed slope of each width matrix column
    "power_amplitude_bins_V":   CHARAC_POWER_AMPLITUDE_BINS_V, # amplitude cells of the power matrix
    "power_slope_bins_V_s":     CHARAC_POWER_SLOPE_BINS_V,     # |slope| cells of the power matrix
    "width_up_V":               width_up_V,      # effective level width, UP direction (NaN = not measured)
    "decay_up_V_s":             decay_up_V_s,    # level decay velocity, UP direction (NaN = not measured)
    "width_down_V":             width_down_V,    # effective level width, DOWN direction, from the down-ramp fit
    "decay_down_V_s":           decay_down_V_s,  # level decay velocity, DOWN direction, from the down-ramp fit
    "dc_rate_Hz":               dc_rate_Hz,      # (dc bins, 2) UP/DOWN rates during the DC holds
    "down_ramp_rate_Hz":        down_rate_Hz,    # (dc bins, slopes) DOWN rates on the down ramps
    "down_ramp_counts_n":       down_counts_n,   # (dc bins, slopes) DOWN event counts on the down ramps
    "ramp_rate_Hz":             ramp_rate_Hz,    # {signed slope: (amplitude bins, 2) UP/DOWN rates on that ramp}
    "ramp_counts":              ramp_counts,     # {signed slope: (amplitude bins, 2) pooled event counts}
    "ramp_dwell_s":             ramp_dwell_s,    # {signed slope: (amplitude bins,) pooled dwell per cell, one run}
    "width_samples_V":          width_samples,   # signed w = |slope| * interval * ending event direction, by cell
    "width_mean_V":             width_mean_V,    # mean |w| per cell
    "width_median_V":           width_median_V,  # median |w| per cell
    "width_sigma_V":            width_sigma_V,   # standard deviation of |w| per cell
    "width_counts_n":           width_counts_n,  # (amplitude bins, slope columns) interval samples per cell
    "width_direction_counts_n": width_direction_counts_n,  # (amplitude bins, slope columns, 2), positive/negative w
    "power_W":                  power_W,         # (power amplitude bins, power slopes) mean native power, ramps only
    "settings":                 {"fs_Hz": FS_HZ, "hold_s": HOLD_S, "settle_s": SETTLE_S, "reps": REPS, "slopes_V_s": CHARAC_WIDTH_SLOPE_BINS_V},
}
OUTPUT.mkdir(parents=True, exist_ok=True)
with open(OUTPUT / "characterization.pkl", "wb") as file:
    pickle.dump(characterization, file)
print(f"\ncharacterization saved to {OUTPUT / 'characterization.pkl'}")


#In[]:
# Part 2 - evaluation
#
# Reload the characterization from disk and check it against measurements. The
# faster ramps are already inside the file; the triangle and the near-
# cancellation ramps are run fresh here. Only the arrays loaded below feed the
# predictions.

with open(OUTPUT / "characterization.pkl", "rb") as file:
    characterization = pickle.load(file)

dc_bins_V        = characterization["dc_bins_V"]
width_bins_V     = characterization["width_amplitude_bins_V"]
slope_columns_V_s = characterization["width_slope_columns_V_s"]
power_bins_V     = characterization["power_amplitude_bins_V"]
power_slopes_V_s = characterization["power_slope_bins_V_s"]
power_W          = characterization["power_W"]
width_up_V       = characterization["width_up_V"]
decay_up_V_s     = characterization["decay_up_V_s"]
width_down_V     = characterization["width_down_V"]
decay_down_V_s   = characterization["decay_down_V_s"]
ramp_rate_Hz     = characterization["ramp_rate_Hz"]
ramp_counts      = characterization["ramp_counts"]
width_median_V   = characterization["width_median_V"]
width_sigma_V    = characterization["width_sigma_V"]
width_direction_counts_n = characterization["width_direction_counts_n"]
reps_n           = characterization["settings"]["reps"]

dc_step_V     = dc_bins_V[1] - dc_bins_V[0]
width_step_V  = width_bins_V[1] - width_bins_V[0]
width_edges_V = np.concatenate(([width_bins_V[0] - width_step_V / 2], width_bins_V + width_step_V / 2))
power_step_V  = power_bins_V[1] - power_bins_V[0]
power_edges_V = np.concatenate(([power_bins_V[0] - power_step_V / 2], power_bins_V + power_step_V / 2))

adc_dut = MAKE_ADC()


#In[]:
# Predictions from the characterization alone

def interpolate(x_V, levels, values):
    """Linear interpolation between DC levels; NaN outside and across NaN gaps."""
    return np.interp(x_V, levels, values, left=np.nan, right=np.nan)


def predicted_rate_Hz(slope_V_s, x_V):
    """Event rate the characterization predicts, per direction.

    Positive slopes predict UP events from the UP solve, negative slopes
    predict DOWN events from the DOWN solve:
      rate_up   = ( slope - decay_up)   / width_up
      rate_down = (|slope| - |decay_down|) / width_down
    Nothing is shared between the directions. Unmeasured levels stay NaN;
    decay faster than the input moves gives 0.
    """
    if slope_V_s >= 0:
        rate = (slope_V_s - interpolate(x_V, dc_bins_V, decay_up_V_s)) / interpolate(x_V, dc_bins_V, width_up_V)
    else:
        rate = ((-slope_V_s) + interpolate(x_V, dc_bins_V, decay_down_V_s)) / interpolate(x_V, dc_bins_V, width_down_V)
    return np.where(rate < 0, 0., rate)


def run_ramp(slope_V_s, reps_count, first_seed):
    """Full-range ramp runs, entered from the edge that keeps it inside the bins."""
    sweep_s = (width_edges_V[-1] - width_edges_V[0]) / abs(slope_V_s)
    start_V = width_edges_V[-1] if slope_V_s < 0 else width_edges_V[0]
    show = utils.timed_progress(f"{slope_V_s:g} V/s ramp (check)", reps_count)
    runs = []
    for rep in range(reps_count):
        signal = signal_generator.generate_linear_probe(start_V, slope_V_s, sweep_s)
        runs.append(level_observation.run_level_probe(adc_dut, signal, FS_HZ, first_seed + rep))
        show(rep)
    return runs


#In[]:
# Plot the characterization matrices
#
# Width: mirrored log slope axis (negative = down ramps), hue (red-yellow-green)
# = relative deviation of median |w| from the global median, whiteness =
# standard deviation of |w|. The black line separates cells dominated by
# positive and negative w using the measured interval counts. It is not a
# no-event boundary: mixed-sign cells retain both counts in the saved file.
# Power: absolute mean power, green = 0, red = the maximum.

def mirrored_log_edges(signed_slopes):
    """Column edges on a mirrored log axis: sign(s) * log10|s|, halves touching at 0."""
    u = np.sign(signed_slopes) * np.log10(np.abs(signed_slopes))
    edges = np.empty(len(u) + 1)
    edges[1:-1] = 0.5 * (u[:-1] + u[1:])
    edges[0], edges[-1] = u[0] - (u[1] - u[0]), u[-1] + (u[-1] - u[-2])
    return edges


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
x               = mirrored_log_edges(slope_columns_V_s)
width_global_V  = np.nanmedian(width_median_V)
relative_width  = (width_median_V - width_global_V) / width_global_V  # relative deviation from the global median
width_limit     = np.nanmax(abs(relative_width))
fade            = LinearSegmentedColormap.from_list("fade_to_white", [(1., 1., 1., 0.), (1., 1., 1., 1.)])
mesh            = axes[0].pcolormesh(x, width_edges_V, relative_width, cmap="RdYlGn", vmin=-width_limit, vmax=width_limit)
sigma_max_V     = np.nanmax(width_sigma_V)
dispersion_fade = width_sigma_V / sigma_max_V if sigma_max_V > 0 else width_sigma_V
axes[0].pcolormesh(x, width_edges_V, dispersion_fade, cmap=fade, vmin=0., vmax=1.)
direction_total_n = width_direction_counts_n.sum(axis=-1)
direction_balance = np.divide(width_direction_counts_n[..., 0] - width_direction_counts_n[..., 1], direction_total_n, out=np.full(direction_total_n.shape, np.nan), where=direction_total_n > 0)
if np.any(direction_balance < 0) and np.any(direction_balance > 0):
    axes[0].contour(0.5 * (x[:-1] + x[1:]), width_bins_V, np.ma.masked_invalid(direction_balance), levels=[0.], colors="black", linewidths=1.2, corner_mask=False)
    axes[0].plot([], [], color="black", linewidth=1.2, label="positive/negative w majority boundary")
    axes[0].legend(loc="best", fontsize="small")
axes[0].set_xticks([-2, -1.3, -.7, 0, .7, 1.3, 2], ["-100", "-20", "-5", "±1", "5", "20", "100"])
axes[0].set_xlabel("input slope (V/s, mirrored log; left = down ramps)")
axes[0].set_ylabel("amplitude (V)")
axes[0].set_title("width magnitude: median |w|, whiter = larger std(|w|)")
fig.colorbar(mesh, ax=axes[0], label="(median |w| - global median) / global median")
mesh            = axes[1].pcolormesh(slope_edges(power_slopes_V_s), power_edges_V, 1e6 * power_W, cmap="RdYlGn_r", vmin=0., vmax=1e6 * np.nanmax(power_W))
axes[1].set_xscale("log")
axes[1].set_xlabel("input slope (V/s)")
axes[1].set_ylabel("amplitude (V)")
axes[1].set_title("power: green = 0, red = maximum (both ramp directions pooled)")
fig.colorbar(mesh, ax=axes[1], label="mean power (uW)")
fig.savefig(OUTPUT / "characterization_matrices.png", dpi=160)
plt.show()


#In[]:
# Check 1 - every characterized slope column: does the predicted rate match the
# measured one? Positive columns predict UP events from the UP solve (first
# magnitude + DC holds; the others never took part). Negative columns predict
# DOWN events from the down-ramp fit, which used every magnitude, so their
# per-cell errors verify the linear rate model rather than out-of-sample
# prediction. Cells hold few events, so the per-cell error is only computed
# where at least 10 events were measured; pooled event totals are reported
# alongside.

print("check 1, rate prediction per slope column (per-cell error where >= 10 events measured):")
for signed_V_s in slope_columns_V_s:
    predicted_Hz = predicted_rate_Hz(signed_V_s, width_bins_V)
    direction    = 0 if signed_V_s > 0 else 1   # column 0 = UP, column 1 = DOWN
    measured_Hz  = ramp_rate_Hz[signed_V_s][:, direction]
    counts_n     = ramp_counts[signed_V_s][:, direction]
    support      = (counts_n >= 10) & np.isfinite(predicted_Hz)
    error        = abs(predicted_Hz[support] / measured_Hz[support] - 1)
    silent_n     = int(np.sum((predicted_Hz > 0) & (measured_Hz == 0)))  # cells predicted active but measured silent
    predicted_n  = np.nansum(predicted_Hz) * ramp_dwell_s[signed_V_s]
    observed_n   = np.nansum(measured_Hz * ramp_dwell_s[signed_V_s])
    print(f"  slope {signed_V_s:7.1f} V/s:   median {100 * np.median(error):5.1f}%   max {100 * np.max(error):5.1f}% over {int(support.sum())} cells, {silent_n} silent, events predicted {predicted_n:7.0f} vs measured {observed_n:7.0f} ({100 * (predicted_n / observed_n - 1):+.1f}%)")


#In[]:
# Check 2 - triangle: total events on each half, run fresh. The UP half uses
# the UP solve, the DOWN half the DOWN solve.

triangle    = signal_generator.generate_triangle(TRIANGLE_HZ, width_bins_V[0], width_bins_V[-1])
run         = level_observation.run_level_probe(adc_dut, triangle, FS_HZ, 4000)

rising_V_s  = 2 * TRIANGLE_HZ * (width_bins_V[-1] - width_bins_V[0])   # slope of each half
mid_V       = (triangle.data[:-1] + triangle.data[1:]) / 2     # amplitude of each sample interval
dt_s        = np.diff(triangle.time)
rising      = np.diff(triangle.data) > 0
dwell_rise_s, _ = np.histogram(mid_V[rising], bins=width_edges_V, weights=dt_s[rising])   # time per width cell
dwell_fall_s, _ = np.histogram(mid_V[~rising], bins=width_edges_V, weights=dt_s[~rising])
predicted_up_n   = np.nansum(predicted_rate_Hz(+rising_V_s, width_bins_V) * dwell_rise_s)
predicted_down_n = np.nansum(predicted_rate_Hz(-rising_V_s, width_bins_V) * dwell_fall_s)
observed_up_n    = int(np.sum(run.directions == 1))
observed_down_n  = int(np.sum(run.directions == -1))

print(f"\ncheck 2, {TRIANGLE_HZ:g} Hz triangle:")
print(f"  UP events   predicted {predicted_up_n:.0f}   observed {observed_up_n}")
print(f"  DOWN events predicted {predicted_down_n:.0f}   observed {observed_down_n}")


#In[]:
# Check 3 - near cancellation
#
# At input slope = decay speed the level barely moves and events become rare.
# For each probe slope, run as many full-range down sweeps as the
# characterization says are needed to collect about PROBE_EVENTS_N events,
# capped at PROBE_SWEEPS_MAX. Then compare every event's direction with the
# prediction from the sign of the net level motion (slope - decay_down).

cancel_V_s = -interpolate(.5, dc_bins_V, decay_down_V_s)  # DOWN decay speed at mid range, positive

if not np.isfinite(cancel_V_s) or cancel_V_s <= 0:
    print("\ncheck 3 skipped: no measurable decay in the characterization")
else:
    print("\ncheck 3, near cancellation:")
    for factor in PROBE_FACTORS:
        slope_V_s    = -factor * cancel_V_s
        rate_Hz      = predicted_rate_Hz(slope_V_s, width_bins_V)
        per_sweep_n  = np.nansum(rate_Hz) * width_step_V / abs(slope_V_s)  # predicted DOWN events per sweep
        sweeps_n     = PROBE_SWEEPS_MAX if per_sweep_n <= 0 else min(PROBE_SWEEPS_MAX, int(np.ceil(PROBE_EVENTS_N / per_sweep_n)))
        runs         = run_ramp(slope_V_s, sweeps_n, 5000)
        predicted_dir, observed_dir = [], []
        for run in runs:
            event_V = np.interp(run.events_s, run.time_s, run.input_V)
            inside  = (event_V > width_edges_V[0]) & (event_V < width_edges_V[-1])
            net_V_s = slope_V_s - interpolate(event_V[inside], dc_bins_V, decay_down_V_s)
            predicted_dir.extend(np.sign(net_V_s))
            observed_dir.extend(run.directions[inside])
        predicted_dir = np.array(predicted_dir)
        observed_dir  = np.array(observed_dir)
        known = (predicted_dir != 0) & np.isfinite(predicted_dir)
        up_n   = int(np.sum(observed_dir == 1))
        down_n = int(np.sum(observed_dir == -1))
        agree  = f"{100 * np.mean(predicted_dir[known] == observed_dir[known]):.0f}%" if np.any(known) else "n/a"
        print(f"  {factor:g} x decay: slope {slope_V_s:7.3f} V/s, sweeps {sweeps_n:3d}, predicted DOWN {per_sweep_n * sweeps_n:6.1f}, observed UP/DOWN {up_n}/{down_n}, direction agreement {agree}")


#In[]:
# Reference comparison, possible only because the mock ADCs expose internal
# traces (a real black box would not). Never fed back into the characterization.

true_width_V, true_decay_V_s = [], []
show = utils.timed_progress("reference (internal traces)", len(dc_bins_V))
for i_level, level_V in enumerate(dc_bins_V):
    hold  = level_observation.run_level_probe(adc_dut, signal_generator.generate_hold(level_V, HOLD_S), FS_HZ, 6000 + i_level)
    decay = level_observation.run_level_probe(adc_dut, signal_generator.generate_hold(level_V, .3), FS_HZ, 7000 + i_level, feedback=False)
    intervals = level_observation.measure_level_intervals(hold, SETTLE_S)
    up = intervals["directions"] == 1
    true_width_V.append(np.mean(intervals["width_V"][up]) if np.any(up) else np.nan)
    true_decay_V_s.append(level_characterization.initial_decay_velocity(decay))
    show(i_level)

print("\nreference, black-box estimate vs internal traces (mock truth):")
print("DC level V   width UP mV (est / true)   decay UP V/s (est / true)")
for i, level_V in enumerate(dc_bins_V):
    print(f"{level_V:9.3f}   {width_up_V[i] * 1e3:9.2f} / {true_width_V[i] * 1e3:7.2f}     {decay_up_V_s[i]:8.3f} / {true_decay_V_s[i]:7.3f}")
