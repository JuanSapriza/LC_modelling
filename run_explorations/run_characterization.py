#In[]:
# Imports and plotting configuration (no global style changes in analysis code).
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from adc.definitions.mock_dac_adc import make_adc as make_dac
from adc.definitions.mock_offinj_adc import make_adc as make_offinj
from adc.definitions.mock_sh_adc import make_adc as make_sh
from adc.definitions.mock_fr_adc import make_adc as make_fr
from model.matrices import CharacterizationBundle, separate_characterization_matrices
from model.matrix_io import characterization_cache_file
from model.matrix_plots import plot_matrices


#In[]:
# Uniform amplitude/width centers; logarithmic signed ramp slopes and a separate DC point.
AMPLITUDE_BINS_V = np.linspace(0.15, 0.85, 32)
POWER_AMPLITUDE_BINS_V = np.linspace(0.15, 0.85, 10)
POSITIVE_SLOPES_V_S = np.geomspace(1.0, 200.0, 16)
DERIVATIVE_BINS_V_S = np.concatenate((-POSITIVE_SLOPES_V_S[::-1], [0.0], POSITIVE_SLOPES_V_S))
# Guard bands provide complete crossing intervals across the plotted amplitude domain.
FULL_SCALE_V = [0.03, 0.97]
DC_VALUES_V = np.linspace(0.1, 0.9, 5)
SIMULATION_FREQUENCY_HZ = 250_000.0
RUNS_N = 20
SETTLING_TIME_S = 0.001
DC_MAX_DURATION_S = 0.08
WIDTH_BINS_N = 127
FREQUENCY_BINS_N = 1025
POWER_BINS_N = 1025
BASE_SEED = 0
MAX_SAMPLES_PER_RUN = 250_000
ADC_FACTORIES = [make_dac, make_offinj, make_sh, make_fr]

# Shared W1 scales in volts for all four 5-bit converters.
W1_DEVIATION_REFERENCE_V = 0.2 * make_dac().dp.lsb_V
W1_DISPERSION_REFERENCE_V = make_dac().dp.lsb_V

SAVE_RESULTS = True
PLOT_RESULTS = True
FORCE_RECOMPUTE = False
PROGRESS = True
OUTPUT_DIR = ROOT / "runs" / "characterizations"


#In[]:
def characterization_spec(adc):
    """One sweep specification/cache for both independently binned matrices."""
    options = dict(width_bins_n=WIDTH_BINS_N, frequency_bins_n=FREQUENCY_BINS_N, power_bins_n=POWER_BINS_N, settling_time_s=SETTLING_TIME_S, dc_max_duration_s=DC_MAX_DURATION_S, max_samples_per_run=MAX_SAMPLES_PER_RUN, base_seed=BASE_SEED)
    filename = characterization_cache_file(adc, AMPLITUDE_BINS_V, POWER_AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S, SIMULATION_FREQUENCY_HZ, RUNS_N, FULL_SCALE_V, DC_VALUES_V, options, OUTPUT_DIR)
    return options, filename


#In[]:
# One simulation per stimulus/repetition; two post-processings on independent grids.
def run_characterizations():
    bundles = {}
    for adc_index, factory in enumerate(ADC_FACTORIES):
        adc = factory()
        line_width = 0
        def show_progress(completed, total, label):
            nonlocal line_width
            overall = 100 * (adc_index + completed / total) / len(ADC_FACTORIES)
            text = f"{adc.name}: overall {overall:6.2f}% | ADC {100 * completed / total:6.2f}% ({completed}/{total}) | shared W1/P1: {label}"
            line_width = max(line_width, len(text))
            print("\r" + text.ljust(line_width), end="", flush=True)

        options, filename = characterization_spec(adc)
        cached = filename.exists() and not FORCE_RECOMPUTE
        if cached:
            bundle = CharacterizationBundle.load(filename)
        else:
            bundle = adc.characterize(AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S, SIMULATION_FREQUENCY_HZ, RUNS_N, FULL_SCALE_V, dc_values_V=DC_VALUES_V, power_amplitude_bins_V=POWER_AMPLITUDE_BINS_V, progress=show_progress if PROGRESS else False, **options)
            if SAVE_RESULTS:
                bundle.save(filename)
        width, power = separate_characterization_matrices(bundle)
        results = {"width": width, "power": power}
        bundles[adc.name] = results
        overall = 100 * (adc_index + 1) / len(ADC_FACTORIES)
        summary = f"{adc.name}: overall {overall:6.2f}% | shared W1/P1 {'cached' if cached else 'done'} | W={width.W.shape}, P={power.P.shape} | report: {len(bundle.report)} entries"
        print(("\r" if PROGRESS else "") + summary.ljust(line_width), flush=True)
        if PLOT_RESULTS:
            plot_matrices(results["width"], results["power"], deviation_reference_V=W1_DEVIATION_REFERENCE_V, dispersion_reference_V=W1_DISPERSION_REFERENCE_V)
            # Close the plot to continue to the next ADC, or interrupt to stop here.
            plt.show(block=True)
    return bundles


#In[]:
if __name__ == "__main__":
    BUNDLES = run_characterizations()
