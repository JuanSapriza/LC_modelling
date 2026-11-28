#In[]:
from time import perf_counter
_cell_started_s = perf_counter()

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import adc.definitions.mock_dac_adc as dac_adc
import adc.definitions.mock_offinj_adc as offinj_adc
import adc.definitions.mock_sh_adc as sh_adc
from signals.loader import load_signal
from signals.generator import generate_sine, generate_chirp
from model.matrix_io import get_characterizations
from model.conditioned_io import get_time_domain_simulation, save_comparisons
from model.reconstruction import validate_reconstruction
from model.matrices import compute_D1, validate_characterization_budget
from model.weighting import get_weighted_characterization, uniform_D1, extract_width_metrics, extract_width_median, extract_crossing_rate, extract_directional_widths, extract_directional_width_medians, extract_directional_rates, extract_slope_asymmetry, extract_signed_mean_slope, extract_frequency_mean, extract_frequency_median, extract_frequency_sigma, extract_rate_mean, extract_rate_median, extract_rate_sigma
from model.distributions import extract_power_metrics, extract_power_median, power_histogram, distribution_mean, distribution_sigma, distribution_median, directional_means, directional_medians, width_asymmetry, normalized_width_asymmetry, crossing_drift, drift_per_second, drift_voltage
from model.conditioned import measure_width_intervals, measure_crossing_frequencies, measure_event_rates, measure_directional_rates, measure_endpoint_change, ConditionedComparison
from model.conditioned_plots import print_comparison, plot_conditioned_comparison
from figures.format import paper

ROOT = Path(__file__).resolve().parent
print(f"Cell 0 — imports: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 1. ADC and inputs: select one LC ADC manually in cell 2.
_cell_started_s = perf_counter()
USE_CHARACTERIZATION_SIGNAL         = True
SIGNAL_VPP_V                        = 0.70
SIGNAL_OFFSET_V                     = 0.50
ECG_AMPLITUDE_VPP                   = 0.50
ECG_START_S, ECG_DURATION_S         = 0.0, 1.2
GSR_START_S, GSR_DURATION_S         = 0.0, 2.0
GSR_SOURCE_FREQUENCY_HZ             = 200.0  # User estimate; first stored array.
SINE_FREQUENCY_HZ, SINE_DURATION_S  = 10.0, 0.3

# One characterization simulation set; width and power use independent bin grids.
AMPLITUDE_BINS_V                        = np.linspace(0.15, 0.85, 64)
POWER_AMPLITUDE_BINS_V                  = np.linspace(0.15, 0.85, 10)
POSITIVE_SLOPES_V_S                     = np.geomspace(0.5, 100.0, 32)
DERIVATIVE_BINS_V_S                     = np.concatenate((-POSITIVE_SLOPES_V_S[::-1], [0.0], POSITIVE_SLOPES_V_S))
FULL_SCALE_V                            = [0.10, 0.90]  # Guard bands keep ramp-start settling outside the measured V bins.
DC_VALUES_V                             = np.linspace(0.15, 0.85, 5)
CHARACTERIZATION_RUNS_N                 = 20
SIMULATION_FREQUENCY_HZ                 = 500e3
INITIAL_HOLD_S                          = 0.002
MAX_SAMPLES_PER_RUN                     = 10_000_000  # Accommodates the full chirp; time-domain guard only.
MAX_CHARACTERIZATION_SAMPLES_PER_RUN    = 1_000_000
CHARACTERIZATION_SETTLING_TIME_S        = 0.001
CHARACTERIZATION_DC_DURATION_S          = 0.08
POWER_BINS_N                            = 1025
FREQUENCY_BINS_N                        = 1025
WIDTH_VARIANT                           = "x"  # W1x primary; W1xs and its F1/R1/C1 remain in the bundle.

CHARACTERIZE                            = True  # Instantaneous-power histograms need new characterizations.
FORCE_SIMULATION                        = False
PROGRESS                                = True
PLOT_RESULTS                            = True
OUTPUT_DIR                              = ROOT / "outputs" / "dac_conditioned_comparison"
SIMULATION_CACHE_DIR                    = ROOT / "runs" / "reconstruction_observations"
print(f"Cell 1 — settings: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 2. Select the chirp or the test signals. Same input voltages for all stages.
_cell_started_s = perf_counter()
adc     = sh_adc.make_adc()
if USE_CHARACTERIZATION_SIGNAL:
    chirp   = generate_chirp(amplitude_grids_V=(AMPLITUDE_BINS_V, POWER_AMPLITUDE_BINS_V), derivative_bins_V_s=DERIVATIVE_BINS_V_S)
    signals = {"Chirp": chirp}
else:
    ecg     = load_signal("ecg", start_s=ECG_START_S, end_s=ECG_START_S + ECG_DURATION_S, amplitude_Vpp=ECG_AMPLITUDE_VPP, offset_V=SIGNAL_OFFSET_V, output_name="ECG")
    gsr     = load_signal("gsr", start_s=GSR_START_S, end_s=GSR_START_S + GSR_DURATION_S, amplitude_Vpp=SIGNAL_VPP_V, offset_V=SIGNAL_OFFSET_V, source_sampling_frequency_Hz=GSR_SOURCE_FREQUENCY_HZ, source_array_index=0, output_name="GSR")
    sine    = generate_sine(frequency_Hz=SINE_FREQUENCY_HZ, duration_s=SINE_DURATION_S, sampling_frequency_Hz=10_000.0, amplitude_V=SIGNAL_VPP_V / 2, offset_V=SIGNAL_OFFSET_V, name="Sine")
    signals = {"ECG": ecg, "GSR": gsr, "Sine": sine}

# Fail before characterization or the first simulation if ANY input cannot run.
for name, signal in signals.items():
    samples_n = validate_reconstruction(adc, signal, SIMULATION_FREQUENCY_HZ, INITIAL_HOLD_S, MAX_SAMPLES_PER_RUN)
    print(f"{adc.name} / {name}: preflight OK — {samples_n:,} samples (limit {MAX_SAMPLES_PER_RUN:,})", flush=True)
characterization_samples = validate_characterization_budget(DERIVATIVE_BINS_V_S, SIMULATION_FREQUENCY_HZ, FULL_SCALE_V, CHARACTERIZATION_SETTLING_TIME_S, CHARACTERIZATION_DC_DURATION_S, MAX_CHARACTERIZATION_SAMPLES_PER_RUN)
print(f"{adc.name}: characterization preflight OK — up to {characterization_samples:,} samples per sweep (limit {MAX_CHARACTERIZATION_SAMPLES_PER_RUN:,})", flush=True)

D1 = {}
for name, signal in signals.items():
    D1[name] = {
        "width": compute_D1(signal, AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S),
        "power": compute_D1(signal, POWER_AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S),
    }
print(f"Cell 2 — inputs, preflight and D1: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 3. Get W1/P1 from the SAME characterization runs; no input-signal simulations here.
_cell_started_s = perf_counter()
W1, P1 = get_characterizations(adc, AMPLITUDE_BINS_V, POWER_AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S, SIMULATION_FREQUENCY_HZ, CHARACTERIZATION_RUNS_N, FULL_SCALE_V, DC_VALUES_V, power_bins_n=POWER_BINS_N, frequency_bins_n=FREQUENCY_BINS_N, settling_time_s=CHARACTERIZATION_SETTLING_TIME_S, dc_max_duration_s=CHARACTERIZATION_DC_DURATION_S, max_samples_per_run=MAX_CHARACTERIZATION_SAMPLES_PER_RUN, cache_dir=ROOT / "runs" / "characterizations", characterize=CHARACTERIZE, progress=PROGRESS)
R1 = W1.R1 if WIDTH_VARIANT == "x" else W1.R1xs
F1 = W1.F1 if WIDTH_VARIANT == "x" else W1.F1xs
C1 = W1.C1 if WIDTH_VARIANT == "x" else W1.C1xs
print(f"Cell 3 — characterization: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 4. Weight characterizations. The W1 reference uses uniform operating-point time.
_cell_started_s = perf_counter()
D1_uniform = {
    "width": uniform_D1(AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S),
    "power": uniform_D1(POWER_AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S),
}
W1_uniform, P1_uniform, F1_uniform, R1_uniform = get_weighted_characterization(D1_uniform, W1, P1, variant=WIDTH_VARIANT)

weighted = {}
matrix_coverage = {}
for name in signals:
    weighted[name] = get_weighted_characterization(D1[name], W1, P1, variant=WIDTH_VARIANT)
    W1C, P1C, F1C, R1C = weighted[name]
    moving_time = float(D1[name]["width"].D1[:, DERIVATIVE_BINS_V_S != 0].sum())
    matrix_coverage[name] = {
        "width_supported_time": W1C.supported_time,
        "moving_time": moving_time,
        "width_supported_moving_fraction": W1C.supported_time / moving_time if moving_time > 0 else np.nan,
        "power_supported_time": float(P1C.time_mass.sum()),
        "frequency_supported_time": F1C.supported_time,
        "rate_supported_time": R1C.supported_time,
        "count_rate_supported_time": float(np.sum(D1[name]["width"].D1 * np.isfinite(C1))),
        "width_D1_domain_time": D1[name]["width"].coverage,
        "power_D1_domain_time": D1[name]["power"].coverage,
    }
    print(f"{name}: supported widths {W1C.supported_time:.2%} of record / {matrix_coverage[name]['width_supported_moving_fraction']:.2%} of moving time; power {matrix_coverage[name]['power_supported_time']:.2%} of record", flush=True)
    if not np.isclose(P1C.time_mass.sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError(f"{name}: power characterization covers only {P1C.time_mass.sum():.2%} of recording time; repair missing sweeps or expand the characterization domain before running signal simulations. Full-record μ(P), η(P), σ(P) cannot be inferred from missing data.")
print(f"Cell 4 — matrix weighting: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 5. Extract matrix metrics BEFORE obtaining simulations. No waveform access.
_cell_started_s = perf_counter()
model_metrics = {}
for name, (W1C, P1C, F1C, R1C) in {"W1": (W1_uniform, P1_uniform, F1_uniform, R1_uniform), **weighted}.items():
    P_avg, P_sigma             = extract_power_metrics(P1C)
    R_positive, R_negative     = extract_directional_rates(W1C)
    crossing_rate             = extract_crossing_rate(W1C)
    drift_crossing            = crossing_drift(R_positive, R_negative)
    drift_levels_second       = drift_per_second(drift_crossing, crossing_rate)
    drift_V_second            = drift_voltage(drift_levels_second, adc.dp.lsb_V)
    occupancy                 = D1_uniform["width"] if name == "W1" else D1[name]["width"]

    model_metrics[name] = {
        "average_power_W": P_avg,
        "sigma_power_W": P_sigma,
        "median_power_W": extract_power_median(P1C),
        "mean_crossing_frequency_Hz": extract_frequency_mean(F1C),
        "median_crossing_frequency_Hz": extract_frequency_median(F1C),
        "sigma_crossing_frequency_Hz": extract_frequency_sigma(F1C),
        "mean_event_rate_Hz": extract_rate_mean(R1C),
        "median_event_rate_Hz": extract_rate_median(R1C),
        "sigma_event_rate_Hz": extract_rate_sigma(R1C),
        "average_crossing_rate_Hz": crossing_rate,
        "crossing_drift": drift_crossing,
        "drift_rate_levels_s": drift_levels_second,
        "drift_rate_V_s": drift_V_second,
        "slope_asymmetry": extract_slope_asymmetry(occupancy),
        "signed_mean_slope_V_s": extract_signed_mean_slope(occupancy),
    }
    w_avg, w_stddev           = extract_width_metrics(W1C)
    w_positive, w_negative   = extract_directional_widths(W1C)
    w_median_positive, w_median_negative = extract_directional_width_medians(W1C)
    dw                       = width_asymmetry(w_positive, w_negative)
    dw_normalized            = normalized_width_asymmetry(dw, w_avg)
    model_metrics[name].update({
        "average_level_width_V": w_avg,
        "median_level_width_V": extract_width_median(W1C),
        "sigma_level_width_V": w_stddev,
        "positive_level_width_V": w_positive,
        "negative_level_width_V": w_negative,
        "positive_median_level_width_V": w_median_positive,
        "negative_median_level_width_V": w_median_negative,
        "directional_width_difference_V": dw,
        "normalized_width_asymmetry": dw_normalized,
    })
print(f"Cell 5 — model metrics: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 6. Get native time-domain observations, including instantaneous power.
_cell_started_s = perf_counter()
observations = {}
for name, signal in signals.items():
    observations[name] = get_time_domain_simulation(adc, signal, SIMULATION_FREQUENCY_HZ, INITIAL_HOLD_S, max_samples=MAX_SAMPLES_PER_RUN, cache_file=SIMULATION_CACHE_DIR / f"{adc.name}_{name}.pkl", force=FORCE_SIMULATION, progress=PROGRESS)
print(f"Cell 6 — ADC simulations: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 7. Measure simulation metrics through separate, minimal-argument functions.
_cell_started_s = perf_counter()
comparisons = {}
for name, observation in observations.items():
    duration_s                 = float(observation.input_signal.time[-1] - observation.input_signal.time[0])
    P_simulation               = power_histogram(observation.power_time_s, observation.instantaneous_power_W, P1.power_bins_W)
    P_avg, P_sigma             = extract_power_metrics(P_simulation)
    frequencies               = measure_crossing_frequencies(observation.event_times_s)
    frequency_mass            = np.ones(len(frequencies))
    rates, rate_mass           = measure_event_rates(observation.event_times_s)
    widths, signs, intervals   = measure_width_intervals(observation.input_signal, observation.event_times_s, observation.event_directions)
    R_positive, R_negative     = measure_directional_rates(observation.event_directions, duration_s)
    crossing_rate             = R_positive + R_negative
    drift_crossing            = crossing_drift(R_positive, R_negative)
    drift_levels_second       = drift_per_second(drift_crossing, crossing_rate)
    endpoint_change_V         = measure_endpoint_change(observation.input_signal)
    measured = {
        "average_power_W": P_avg,
        "sigma_power_W": P_sigma,
        "median_power_W": extract_power_median(P_simulation),
        "mean_crossing_frequency_Hz": distribution_mean(frequencies, frequency_mass),
        "median_crossing_frequency_Hz": distribution_median(frequencies, frequency_mass),
        "sigma_crossing_frequency_Hz": distribution_sigma(frequencies, frequency_mass),
        "mean_event_rate_Hz": distribution_mean(rates, rate_mass),
        "median_event_rate_Hz": distribution_median(rates, rate_mass),
        "sigma_event_rate_Hz": distribution_sigma(rates, rate_mass),
        "average_crossing_rate_Hz": crossing_rate,
        "crossing_drift": drift_crossing,
        "drift_rate_levels_s": drift_levels_second,
        "drift_rate_V_s": drift_voltage(drift_levels_second, adc.dp.lsb_V),
        "input_endpoint_change_V": endpoint_change_V,
    }
    mass                     = np.ones(len(widths))
    w_avg                    = distribution_mean(widths, mass)
    w_stddev                 = distribution_sigma(widths, mass)
    w_positive, w_negative   = directional_means(widths, signs, mass)
    w_median_positive, w_median_negative = directional_medians(widths, signs, mass)
    dw                       = width_asymmetry(w_positive, w_negative)
    dw_normalized            = normalized_width_asymmetry(dw, w_avg)
    measured.update({
        "average_level_width_V": w_avg,
        "median_level_width_V": distribution_median(widths, mass),
        "sigma_level_width_V": w_stddev,
        "positive_level_width_V": w_positive,
        "negative_level_width_V": w_negative,
        "positive_median_level_width_V": w_median_positive,
        "negative_median_level_width_V": w_median_negative,
        "directional_width_difference_V": dw,
        "normalized_width_asymmetry": dw_normalized,
    })
    W1C, P1C, F1C, R1C = weighted[name]
    zero_bin_time  = float(D1[name]["width"].D1[:, DERIVATIVE_BINS_V_S == 0].sum())
    coverage       = matrix_coverage[name]
    notes = []
    zero_width_intervals = int(np.count_nonzero(widths == 0))
    if zero_width_intervals:
        notes.append(f"Retained {zero_width_intervals} zero-input-excursion intervals among {len(widths)} complete event intervals. Flat-input conversions can arise from holding-level decay/noise; no events were filtered or widths replaced by an epsilon.")
        print(f"{adc.name} / {name}: retained {zero_width_intervals} zero-input-excursion intervals (no event filtering)", flush=True)
    notes.append(f"Width model uses {W1C.supported_time:.3%} of recording time. Zero-slope bin: {zero_bin_time:.3%}; other unmeasured states are skipped, not renormalized.")
    notes.append(f"W1{WIDTH_VARIANT} uses count-normalized width PMFs. W1C = D1*C1*W1; F1C = D1*C1*F1. R1 = globally normalized F1/fₓ; R1C = normalized D1*C1*R1 after marginalization. C1 is reciprocal mean raw interval. No time-conditioned widths are reported.")
    notes.append("T-domain F1 gives each complete interval one vote; R1 uses Δt/ΣΔt. Boundary partial intervals are not invented; all direction-change intervals remain included. Model R1 moments have frequency-bin quantization error. The internal count rate is used only for the existing drift calculation, not an extra displayed metric.")
    notes.append("Power mean and sigma use instantaneous-power histograms, including within-state variation; both columns use the characterization power-bin axis.")
    notes.append(f"Closure check: input endpoint change {endpoint_change_V * 1e3:.4g} mV; binned D1 mean signed slope {model_metrics[name]['signed_mean_slope_V_s']:.4g} V/s. Crossing drift measures reconstruction drift only for closed inputs; missing width support and slope binning can bias it.")
    if name == "Sine":
        notes.append(f"Sine: {SINE_FREQUENCY_HZ:g} Hz for {SINE_DURATION_S:g} s = {SINE_FREQUENCY_HZ * SINE_DURATION_S:g} nominal periods; the initial {INITIAL_HOLD_S * 1e3:g} ms hold is excluded.")
    signal_metadata = {"duration_s": duration_s, "slope_asymmetry": model_metrics[name]["slope_asymmetry"], "initial_hold_s": INITIAL_HOLD_S, "reconstruction_step_V": adc.dp.lsb_V, "width_variant": WIDTH_VARIANT}
    if name == "Sine":
        signal_metadata.update({"frequency_Hz": SINE_FREQUENCY_HZ, "periods": SINE_FREQUENCY_HZ * SINE_DURATION_S})
    comparisons[name] = ConditionedComparison(
        adc_name       = adc.name,
        signal_name    = name,
        predicted      = model_metrics[name],
        empirical      = measured,
        unweighted     = model_metrics["W1"],
        coverage       = coverage,
        arrays         = {"D1_W": D1[name]["width"], "D1_P": D1[name]["power"], "C1": C1, "F1": F1, "R1": R1, "W1x": W1.W1x, "W1xs": W1.W1xs, "W1C": W1C, "P1C": P1C, "F1C": F1C, "R1C": R1C, "W1_uniform": W1_uniform, "P1_uniform": P1_uniform, "F1_uniform": F1_uniform, "R1_uniform": R1_uniform, "P_simulation": P_simulation},
        report         = notes,
        metadata       = signal_metadata,
    )
print(f"Cell 7 — simulation metrics: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)


#In[]:
# 8. Export and plot. Change any preceding stage independently when iterating.
_cell_started_s = perf_counter()
print_comparison(adc.name, comparisons)
save_comparisons(comparisons, OUTPUT_DIR)
fig, _ = plot_conditioned_comparison(adc.name, comparisons)
paper.savefig(fig, OUTPUT_DIR / f"{adc.name}_comparison.pdf")
if PLOT_RESULTS:
    plt.show(block=True)
plt.close(fig)
print(f"Cell 8 — export and plot: {(perf_counter() - _cell_started_s) / 60:.1f} min", flush=True)
