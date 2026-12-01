"""One characterization simulation set; two post-processings and one joint cache."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from model.matrices import CharacterizationBundle, FORMAT_VERSION, separate_characterization_matrices, validate_characterization_budget
from tools.utils import stable_id


def characterization_cache_file(adc, amplitude_bins_V, power_amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V, options, cache_dir):
    settings = {"format_version": FORMAT_VERSION, "shared_sweeps": True, "adc": asdict(adc.dp), "power": asdict(adc.power_parameters), "V": amplitude_bins_V, "power_V": power_amplitude_bins_V, "DV": derivative_bins_V_s, "full_scale": full_scale_V, "DC": dc_values_V, "fs": simulation_frequency_Hz, "runs": runs_n, "options": options}
    return Path(cache_dir) / f"{adc.name}_characterization_{stable_id(settings)}.pkl"


def get_characterizations(adc, amplitude_bins_V, power_amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V, *, width_bins_n=127, frequency_bins_n=1025, power_bins_n=1025, settling_time_s=0.001, dc_max_duration_s=0.08, max_samples_per_run=250_000, base_seed=0, cache_dir="outputs/characterizations", characterize=False, force=False, progress=True):
    """Return W1/P1 views of a shared-run bundle; never simulate width and power separately."""
    started_s = perf_counter()
    validate_characterization_budget(derivative_bins_V_s, simulation_frequency_Hz, full_scale_V, settling_time_s, dc_max_duration_s, max_samples_per_run)
    options = dict(width_bins_n=width_bins_n, frequency_bins_n=frequency_bins_n, power_bins_n=power_bins_n, settling_time_s=settling_time_s, dc_max_duration_s=dc_max_duration_s, max_samples_per_run=max_samples_per_run, base_seed=base_seed)
    filename = characterization_cache_file(adc, amplitude_bins_V, power_amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V, options, cache_dir)
    cached = filename.exists() and not force
    if cached:
        bundle = CharacterizationBundle.load(filename)
    else:
        if not characterize:
            raise FileNotFoundError(f"Missing {filename}; set CHARACTERIZE=True to generate it")
        bundle = adc.characterize(amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=dc_values_V, power_amplitude_bins_V=power_amplitude_bins_V, progress=progress, **options)
    failures = [line for line in bundle.report if "unsupported for this run" in line or "measurement unavailable" in line]
    failed_runs = bundle.settings.get("failed_runs", len(failures))
    if failed_runs or failures:
        raise RuntimeError(f"{adc.name}: {max(failed_runs, len(failures))} characterization runs failed; refusing a partial comparison cache. First failure: " + (failures[0] if failures else "see characterization report"))
    if cached:
        print(f"{adc.name}: loaded shared W1/P1 characterization from {filename.name} (cache load: {(perf_counter() - started_s) / 60:.1f} min)", flush=True)
    else:
        bundle.save(filename)
        print(f"{adc.name}: characterization completed in {(perf_counter() - started_s) / 60:.1f} min", flush=True)
    return separate_characterization_matrices(bundle)
