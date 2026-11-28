#In[]:
# Imports

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.append(str(ROOT))

from model import simulation
from model import storage
from signals import loader as signal_loader
from signals import generator as signal_generator


#In[]:
# Shared numerical simulation configuration

SIMULATION = simulation.SimulationParameters(
    name              = "baseline",                          # Name identifying this experiment.
    characterization  = simulation.CharacterizationParameters(  # Signal-independent ADC characterization.
        amplitude_low_V                 = None,              # Ramp minimum; None uses the ADC lower supply.
        amplitude_high_V                = None,              # Ramp maximum; None uses the ADC upper supply.
        periods_n                       = 10,                # Triangle periods per characterization slope.
        ramp_half_intervals_n           = 5000,              # Input intervals per rising or falling ramp.
        slew_range_low_V_s              = 1,                 # Smallest positive characterization slope.
        slew_range_high_V_s             = 400,               # Largest positive characterization slope.
        slew_range_steps_n              = 200,               # Number of linearly spaced slope settings.
        slew_range_type                 = "linear",          # Signal-independent slope grid; must be linear.
        sampling_frequency_Hz           = None,              # Characterization simulation frequency; None uses each ramp's rate.
        width_pmf_bins_n                = 255,               # Number of measured level-width histogram bins.
    ),
    signal_statistics = simulation.SignalStatisticsParameters(  # Input amplitude and derivative PMF grids.
        amplitude_bins_n                = None,              # Amplitude bins; None uses the characterization grid.
        amplitude_min_V                 = None,              # Amplitude lower bound; None uses the characterization grid.
        amplitude_max_V                 = None,              # Amplitude upper bound; None uses the characterization grid.
        derivative_bins_n               = 100,               # First-derivative bins; must be even.
        derivative_min_V_s              = None,              # First-derivative lower bound; None uses the supported range.
        derivative_max_V_s              = None,              # First-derivative upper bound; None uses the supported range.
        second_derivative_bins_n        = 100,               # Second-derivative bins; must be even.
        second_derivative_min_V_s2      = None,              # Second-derivative lower bound; None derives it from the input.
        second_derivative_max_V_s2      = None,              # Second-derivative upper bound; None derives it from the input.
    ),
    statistical       = simulation.StatisticalSimulationParameters(  # Matrix-based prediction settings.
        model_order                     = "W",               # Deepest prediction order: W, D0, D1, or D2.
        headstart_bins_n                = 127,               # D2 bins for progress toward the next crossing.
        reversal_error_bins_n           = 127,               # D2 reversal-recapture error histogram bins.
        crossing_time_bins_n            = 192,               # D2 crossing-time histogram bins.
        transition_probability_floor    = 1e-6,              # Minimum retained D2 transition probability.
        max_state_transitions_n         = 64,                # Maximum D2 state transitions followed.
    ),
    empirical         = simulation.EmpiricalSimulationParameters(  # Independent time-domain ADC simulation.
        sampling_frequency_Hz           = 1e5,               # Fixed-step frequency when adaptive sampling is None.
        sampling_frequency_multiplier   = 1.0,               # Input-rate multiplier when fixed frequency is None.
        adaptive_sampling               = [0.05, 0.45, 1e4, 1e7],  # [V0, V1, fs0, fs1]; V1 should precede digitizer switching; None disables.
        duration_s                      = 3,                 # Simulation end time in seconds; capped at the input endpoint.
    ),
    metrics           = simulation.MetricParameters(         # Definitions and ranges used to measure results.
        dynamic_range = simulation.DynamicRangeParameters(  # Candidate amplitude ranges for dynamic-range evaluation.
            coverage                    = 0.997,             # Fraction of level widths covered by the chosen maximum width.
            min_start_V                 = 0.00,              # First candidate lower amplitude limit.
            min_stop_V                  = 0.40,              # Exclusive stop for candidate lower limits.
            min_step_V                  = 0.05,              # Spacing of candidate lower limits.
            max_start_V                 = 0.60,              # First candidate upper amplitude limit.
            max_stop_V                  = 1.05,              # Exclusive stop for candidate upper limits.
            max_step_V                  = 0.05,              # Spacing of candidate upper limits.
        ),
        drift_reference_width_V         = None,              # Optional nominal width for metric normalization.
        overload_update_time_s          = None,              # Assumed update time for overload estimates; None disables them.
    ),
    runtime           = simulation.RuntimeParameters(       # Console output and statistical debug settings.
        verbosity                       = 2,                 # Console detail: 0=compact, 1=normal, 2=verbose.
        progress                        = True,              # Show in-place simulation progress at verbose level.
        keep_statistical_debug          = False,             # Retain detailed D2 state and transition diagnostics.
        save_statistical_details        = False,             # Legacy detailed statistical-storage setting.
    ),
    plotting          = simulation.PlottingParameters(       # One empirical trace figure per selected ADC/input run.
        enabled                         = True,              # Enable this figure; replaces all previous automatic plots.
        subplots                        = [                  # One shared-time subplot per inner list; paths start at the ADC.
            ["self.comps.Vin.outs_V", "self.lvls_V"],         # Input and held level.
            ["self.ress_V", "self.comps.Vlsb_up.outs_V", "self.comps.Vlsb_dn.outs_V"],  # Residue and crossing reference levels.
            ["self.comps.cmp_up.outs_V", "self.comps.cmp_dn.outs_V"],  # Analog comparator outputs.
            ["self.ups", "self.dns"],                        # Digital crossing decisions.
        ],
    ),
).validate()


#In[]:
# Load or generate signals
#
# Stored signals live in signals/data/<name>.pkl.
# Any change to crop, resampling, amplitude, offset, etc. creates a different
# Timeseries identity and therefore a different cached signal entry.

ECG = signal_loader.load_signal(
    "ecg",
    start_s                 = 0,            # Start of the recording extract.
    end_s                   = 2,            # End of the recording extract.
    sampling_frequency_Hz   = 500_000,      # Resampling frequency of the stored input.
    offset_V                = None,         # Requested mean voltage; None keeps the recording offset.
    amplitude_Vpp           = None,         # Requested peak-to-peak amplitude; None keeps the recording amplitude.
    scale                   = 1.0,          # Additional input amplitude multiplier.
    output_name             = "ecg",        # Name assigned to the loaded signal.
)

SINE_10HZ = signal_generator.generate_sine(
    frequency_Hz            = 10,           # Sine frequency.
    sampling_frequency_Hz   = 10_000,       # Input waveform sampling frequency.
    duration_s              = 0.3,          # Input waveform duration.
    amplitude_V             = 0.35,         # Peak amplitude around the offset.
    offset_V                = 0.5,          # Mean input voltage.
    name                    = "sine_10hz",  # Signal name used in saved runs.
)

SINE_60HZ = signal_generator.generate_sine(
    frequency_Hz            = 60,           # Sine frequency.
    sampling_frequency_Hz   = 10_000,       # Input waveform sampling frequency.
    duration_s              = 0.05,         # Input waveform duration.
    amplitude_V             = 0.35,         # Peak amplitude around the offset.
    offset_V                = 0.5,          # Mean input voltage.
    name                    = "sine_60hz",  # Signal name used in saved runs.
)

SINE_100HZ = signal_generator.generate_sine(
    frequency_Hz            = 100,          # Sine frequency.
    sampling_frequency_Hz   = 10_000,       # Input waveform sampling frequency.
    duration_s              = 0.03,         # Input waveform duration.
    amplitude_V             = 0.35,         # Peak amplitude around the offset.
    offset_V                = 0.5,          # Mean input voltage.
    name                    = "sine_100hz", # Signal name used in saved runs.
)

SINE_500HZ = signal_generator.generate_sine(
    frequency_Hz            = 500,          # Sine frequency.
    sampling_frequency_Hz   = 10_000,       # Input waveform sampling frequency.
    duration_s              = 0.02,         # Input waveform duration.
    amplitude_V             = 0.35,         # Peak amplitude around the offset.
    offset_V                = 0.5,          # Mean input voltage.
    name                    = "sine_500hz", # Signal name used in saved runs.
)

SINC = signal_generator.generate_sinc(
    sampling_frequency_Hz   = 50_000,       # Input waveform sampling frequency.
    duration_s              = 5,            # Input waveform duration.
    width_s                 = 0.05,         # Sinc time scale passed to the generator.
    amplitude_V             = 0.35,         # Sinc amplitude around the offset.
    offset_V                = 0.5,          # Input baseline voltage.
    name                    = "sinc",       # Signal name used in saved runs.
)


#In[]:
# Select experiments
#
# ADC names correspond to files in adc/definitions/<name>.py.
# Signals are the Timeseries objects created above.

EXPERIMENTS = [
    # ("test_adc", ECG),
    ("rtvcm_adc", SINE_10HZ),
    # ("offinj_adc", SINE_10HZ),
    # ("offinj_adc", SINE_60HZ),
    # ("offinj_adc", SINE_500HZ),
    # ("test_adc", SINC),
    # ("rtvcm_adc", ECG),
]


#In[]:
# Execution controls

CHARACTERIZE_ADC    = False  # Build the selected signal-independent characterization.
RUN_EMPIRICAL       = True   # Run or load the selected time-domain simulations.
RUN_STATISTICAL     = False  # Calculate or load the selected PMF-based predictions.
RUN_COMPARISON      = False  # Compare saved empirical measurements and predictions.
FORCE_RECOMPUTE     = False  # Recompute enabled stages even when cached results exist.


#In[]:
# Inspect reusable ADC histories already stored in runs/

store = storage.RunStore(ROOT)
if SIMULATION.runtime.verbosity >= 1: store.print_runs()


#In[]:
# Run selected experiments
# %matplotlib widget

for ADC_NAME, SIGNAL in EXPERIMENTS:
    run_file, comparison = simulation.run_experiment(
        adc_name                = ADC_NAME,
        signal                  = SIGNAL,
        simulation_parameters   = SIMULATION,
        root                    = ROOT,
        characterize            = CHARACTERIZE_ADC,
        empirical               = RUN_EMPIRICAL,
        statistical             = RUN_STATISTICAL,
        compare                 = RUN_COMPARISON,
        force                   = FORCE_RECOMPUTE,
    )
    if SIMULATION.runtime.verbosity >= 1: print(f"Saved ADC history: {run_file.name}")

#In[]:
# Plot results
%matplotlib widget

for ADC_NAME, SIGNAL in EXPERIMENTS:
    if SIMULATION.plotting.enabled: simulation.plot_saved_experiment(ADC_NAME, SIGNAL, SIMULATION, root=ROOT)
