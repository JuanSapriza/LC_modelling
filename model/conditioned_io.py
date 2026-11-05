"""Small, explicit simulation cache and comparison export helpers."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import csv
import json
import pickle
import numpy as np
from model.reconstruction import reconstruct_adc, OBSERVATION_VERSION
from tools.utils import signal_id


def get_time_domain_simulation(adc, signal, simulation_frequency_Hz, initial_hold_s=0.002, *, max_samples=1_000_000, cache_file=None, force=False, progress=True):
    """Return one observation; the execution-only max_samples limit is not a cache key."""
    started_s = perf_counter()
    expected = {"observation_version": OBSERVATION_VERSION, "adc_parameters": asdict(adc.dp), "power_parameters": asdict(adc.power_parameters), "source_signal_id": signal_id(signal), "simulation_frequency_Hz": simulation_frequency_Hz, "initial_hold_s": initial_hold_s}
    filename = Path(cache_file) if cache_file is not None else None
    if filename is not None and filename.exists() and not force:
        with filename.open("rb") as stream:
            observation = pickle.load(stream)
        if observation.metadata == expected:
            print(f"{adc.name} / {signal.name}: loaded time-domain simulation (cache load: {(perf_counter() - started_s) / 60:.1f} min)", flush=True)
            return observation
    started_s = perf_counter()
    def show_progress(completed, total):
        print(f"\r{adc.name} / {signal.name}: simulation {100 * completed / total:6.2f}% ({completed}/{total} steps) | elapsed {(perf_counter() - started_s) / 60:.1f} min", end="", flush=True)

    callback = show_progress if progress is True else progress
    try:
        observation = reconstruct_adc(adc, signal, simulation_frequency_Hz=simulation_frequency_Hz, initial_hold_s=initial_hold_s, max_samples=max_samples, progress=callback, return_observation=True)
    finally:
        prefix = "\n" if progress is True else ""
        print(f"{prefix}{adc.name} / {signal.name}: simulation elapsed: {(perf_counter() - started_s) / 60:.1f} min", flush=True)
    if filename is not None:
        filename.parent.mkdir(parents=True, exist_ok=True)
        with filename.open("wb") as stream:
            pickle.dump(observation, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return observation


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def save_comparisons(comparisons, output_dir):
    """Save one ADC's explicit signal->comparison dictionary; no simulation or analysis."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows, report = [], {}
    for name, comparison in comparisons.items():
        report[name] = {"adc": comparison.adc_name, "signal": comparison.metadata, "coverage": comparison.coverage, "notes": comparison.report, "W1": comparison.unweighted, "W1C": comparison.predicted, "time_domain": comparison.empirical}
        for row in comparison.rows():
            row = row.copy()
            scale = row.pop("scale")
            for key in ["unweighted", "predicted", "time_domain", "difference", "reference"]:
                row[key] *= scale
            rows.append({"adc": comparison.adc_name, "signal": name, **row})
    with (root / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(_json_safe(rows))
    with (root / "report.json").open("w") as stream:
        json.dump(_json_safe(report), stream, indent=2, allow_nan=False)
    with (root / "conditioned_results.pkl").open("wb") as stream:
        pickle.dump(comparisons, stream, protocol=pickle.HIGHEST_PROTOCOL)
