#In[]:
"""Capture and audit the exact simulations used to build characterization matrices."""
from pathlib import Path
from dataclasses import replace
import json
import pickle
import numpy as np
from adc.definitions.mock_dac_adc import make_adc as make_dac
from adc.definitions.mock_offinj_adc import make_adc as make_offinj
from adc.definitions.mock_sh_adc import make_adc as make_sh
from adc.adc import LC_ADC
from model.matrices import characterize_adc
from model.characterization_audit import audit_bundle, replay_matrices, audit_simulation_paths, audit_periodic_history, audit_exposure_candidate, audit_independent_candidate


#In[]:
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "characterization_audit"
ADC_FACTORIES = [make_dac, make_offinj, make_sh]
SLOPES = np.array([-50., -5., -.5, 0., .5, 5., 50.])
AMPLITUDE_CENTERS = .1 + (np.arange(64) + .5) * .8 / 64
POWER_CENTERS = .1 + (np.arange(8) + .5) * .8 / 8
FS_HZ = 50_000.
REPETITIONS = 3


#In[]:
def analyze_recordings(bundle, recordings):
    reports = {"native": audit_bundle(bundle, recordings)}
    for bins in (8, 16):
        centers = .1 + (np.arange(bins) + .5) * .8 / bins
        reports[f"amplitude_{bins}"] = audit_bundle(replay_matrices(bundle, recordings, amplitude_bins_V=centers), recordings)
    for bins in (4097, 16385):
        reports[f"frequency_{bins}"] = audit_bundle(replay_matrices(bundle, recordings, frequency_bins_n=bins), recordings)
    reports["width_1025"] = audit_bundle(replay_matrices(bundle, recordings, width_bins_n=1025), recordings)
    reports["baseline_amplitude_domain"] = audit_bundle(replay_matrices(bundle, recordings, amplitude_bins_V=np.linspace(.15, .85, 64)), recordings)
    reports["exposure_candidate"] = audit_exposure_candidate(bundle, recordings)
    return reports


def run_audit():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = {}
    for factory in ADC_FACTORIES:
        adc = factory()
        recordings = []
        def capture(**recording):
            recordings.append(recording)
        bundle = characterize_adc(adc, AMPLITUDE_CENTERS, SLOPES, FS_HZ, REPETITIONS, [.1, .9], dc_values_V=[.5], power_amplitude_bins_V=POWER_CENTERS, settling_time_s=.001, dc_max_duration_s=.01, max_samples_per_run=100_000, observation_callback=capture)
        # Separate diagnostic files: never replace production caches or reports.
        with (OUTPUT_DIR / f"{adc.name}_recordings.pkl").open("wb") as stream:
            pickle.dump((bundle, recordings), stream, protocol=pickle.HIGHEST_PROTOCOL)
        reports[adc.name] = analyze_recordings(bundle, recordings)
        with (OUTPUT_DIR / "audit.json").open("w") as stream:
            json.dump(reports, stream, indent=2, allow_nan=False)
        row = reports[adc.name]["native"]["rows"][-1]
        print(f"{adc.name}: width raw/binned/model={row['width']}; frequency={row['frequency']}; opposite directions={row['opposite_direction_fraction']:.3%}", flush=True)
    return reports


def run_path_checks():
    results = []
    for factory in ADC_FACTORIES:
        for slope in (-5., 5.):
            for initialized in (False, True):
                for noise in (False, True):
                    results.append(audit_simulation_paths(factory, slope, initialized=initialized, noise=noise))
    for fs in (25_000, 100_000, 200_000):
        results.append(audit_simulation_paths(make_sh, -5., fs_Hz=fs, initialized=True, noise=False))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "simulation_paths.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return results


def run_ablation_checks():
    cases = [("ideal_dac", make_dac, dict(max_noise_V=0, dac_max_dnl=0)), ("offinj_no_noise", make_offinj, dict(max_noise_V=0)), ("offinj_no_leakage", make_offinj, dict(max_noise_V=0, lvl_discharge_V_s=0)), ("sh_no_noise", make_sh, dict(max_noise_V=0)), ("sh_no_leakage", make_sh, dict(max_noise_V=0, e_l_discharge_tau_s=np.inf)), ("sh_ideal_timing", make_sh, dict(max_noise_V=0, e_l_discharge_tau_s=np.inf, cmp_tau_s=0, loop_delay_s=0))]
    reports = {}
    for name, factory, changes in cases:
        base = factory()
        adc = LC_ADC(name, replace(base.dp, **changes), verbose=False, power_parameters=base.power_parameters)
        recordings = []
        bundle = characterize_adc(adc, .4 + (np.arange(64) + .5) * .2 / 64, [-5., -.5, 0., .5, 5.], 50_000, 2, [.4, .6], dc_values_V=[.5], power_amplitude_bins_V=[.425, .475, .525, .575], settling_time_s=.001, dc_max_duration_s=.01, max_samples_per_run=100_000, observation_callback=lambda **record: recordings.append(record))
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with (OUTPUT_DIR / f"{name}_recordings.pkl").open("wb") as stream:
            pickle.dump((bundle, recordings), stream, protocol=pickle.HIGHEST_PROTOCOL)
        reports[name] = audit_bundle(bundle, recordings)
        row = reports[name]["rows"][-1]
        print(name, "width:", row["width"], "opposite:", row["opposite_direction_fraction"], flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "ablations.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    return reports


def run_history_checks():
    reports = [audit_periodic_history(factory) for factory in ADC_FACTORIES]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "history.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    return reports


def run_independent_checks():
    reports = []
    for factory in ADC_FACTORIES:
        with (OUTPUT_DIR / f"{factory().name}_recordings.pkl").open("rb") as stream:
            bundle, recordings = pickle.load(stream)
        reports.append(audit_independent_candidate(bundle, recordings, factory))
    (OUTPUT_DIR / "independent_candidate.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    return reports


if __name__ == "__main__":
    REPORTS = run_audit()
    PATH_CHECKS = run_path_checks()
    ABLATIONS = run_ablation_checks()
    HISTORY_CHECKS = run_history_checks()
    INDEPENDENT_CHECKS = run_independent_checks()
