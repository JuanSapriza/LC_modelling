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
from model.matrices import CharacterizationBundle, FORMAT_VERSION
from model.matrix_plots import plot_matrices
from tools.utils import stable_id
from dataclasses import asdict


#In[]:
# Uniform centers only. Full-scale endpoints and DC values are independently chosen.
AMPLITUDE_BINS_V = np.linspace(0.15, 0.85, 32)
POWER_AMPLITUDE_BINS_V = np.linspace(0.15, 0.85, 10)
DERIVATIVE_BINS_V_S = np.linspace(-200.0, 200.0, 32)
# Guard bands provide complete crossing intervals across the plotted amplitude domain.
FULL_SCALE_V = [0.03, 0.97]
DC_VALUES_V = np.linspace(0.1, 0.9, 5)
SIMULATION_FREQUENCY_HZ = 250_000.0
RUNS_N = 20
SETTLING_TIME_S = 0.001
DC_MAX_DURATION_S = 0.08
WIDTH_BINS_N = 127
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
# Independent amplitude grids and caches; both stages use the same ramp slopes.
def run_characterizations():
    bundles = {}
    for adc_index, factory in enumerate(ADC_FACTORIES):
        adc = factory()
        line_width = 0
        stages = [("width", AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S, adc.characterize_widths), ("power", POWER_AMPLITUDE_BINS_V, DERIVATIVE_BINS_V_S, adc.characterize_power)]
        run_counts = [(len(dv) - np.count_nonzero(np.isclose(dv, 0.0, rtol=0, atol=1e-12)) + len(DC_VALUES_V)) * RUNS_N for _, _, dv, _ in stages]
        adc_total = sum(run_counts)
        completed_before = 0
        results = {}
        statuses = []

        def show_progress(completed, total, label):
            nonlocal line_width
            adc_completed = completed_before + completed
            overall = 100 * (adc_index + adc_completed / adc_total) / len(ADC_FACTORIES)
            text = f"{adc.name}: overall {overall:6.2f}% | ADC {100 * adc_completed / adc_total:6.2f}% ({adc_completed}/{adc_total}) | {stage}: {label}"
            line_width = max(line_width, len(text))
            print("\r" + text.ljust(line_width), end="", flush=True)

        for (stage, V, DV, characterize), run_count in zip(stages, run_counts):
            options = dict(settling_time_s=SETTLING_TIME_S, dc_max_duration_s=DC_MAX_DURATION_S, max_samples_per_run=MAX_SAMPLES_PER_RUN, base_seed=BASE_SEED)
            if stage == "width":
                options["width_bins_n"] = WIDTH_BINS_N
            cache_settings = {"format_version": FORMAT_VERSION, "stage": stage, "adc": asdict(adc.dp), "V": V, "DV": DV, "full_scale": FULL_SCALE_V, "DC": DC_VALUES_V, "fs": SIMULATION_FREQUENCY_HZ, "runs": RUNS_N, "options": options}
            if stage == "power":
                cache_settings["power"] = asdict(adc.power_parameters)
            signature = stable_id(cache_settings)
            filename = OUTPUT_DIR / f"{adc.name}_{stage}_{signature}.pkl"
            cached = filename.exists() and not FORCE_RECOMPUTE
            if cached:
                bundle = CharacterizationBundle.load(filename)
            else:
                bundle = characterize(V, DV, SIMULATION_FREQUENCY_HZ, RUNS_N, FULL_SCALE_V, dc_values_V=DC_VALUES_V, progress=show_progress if PROGRESS else False, **options)
                if SAVE_RESULTS:
                    bundle.save(filename)
            results[stage] = bundle
            statuses.append(f"{stage} {'cached' if cached else 'done'}")
            completed_before += run_count
        bundles[adc.name] = results
        overall = 100 * (adc_index + 1) / len(ADC_FACTORIES)
        summary = f"{adc.name}: overall {overall:6.2f}% | {'; '.join(statuses)} | W={results['width'].W.shape}, P={results['power'].P.shape} | report: {sum(len(result.report) for result in results.values())} entries"
        print(("\r" if PROGRESS else "") + summary.ljust(line_width), flush=True)
        if PLOT_RESULTS:
            plot_matrices(results["width"], results["power"], deviation_reference_V=W1_DEVIATION_REFERENCE_V, dispersion_reference_V=W1_DISPERSION_REFERENCE_V)
            # Close the plot to continue to the next ADC, or interrupt to stop here.
            plt.show(block=True)
    return bundles


#In[]:
if __name__ == "__main__":
    BUNDLES = run_characterizations()
