import contextlib
import io
import pathlib
import pickle
import tempfile
import unittest

import numpy as np

from model import chirp_characterization as characterization
from model import chirp_prediction
from model import distributions
from adc import power as power_model
from adc.definitions.mock import snh
from signals import generator


class ChirpPowerTests(unittest.TestCase):
    def test_weighting_uses_probability_mass_not_scaled_power_and_uniform_is_signal_agnostic(self):
        P1       = np.array([[2.], [4.]])
        D1       = np.array([[.9], [.1]])
        metrics, mass, support = chirp_prediction.power_metrics(D1, P1)
        np.testing.assert_allclose(mass, [.9, .1])
        self.assertAlmostEqual(support, 1)
        self.assertAlmostEqual(metrics["mean"], 2.2)
        self.assertAlmostEqual(metrics["sigma"], .6)
        self.assertEqual(metrics["median"], 2)
        self.assertEqual(metrics["three_sigma"], 3 * metrics["sigma"])
        uniform, uniform_mass, _ = chirp_prediction.power_metrics(np.full((2, 1), .5), P1)
        np.testing.assert_allclose(uniform_mass, [.5, .5])
        self.assertEqual(uniform["mean"], 3)
        self.assertEqual(uniform["median"], 3)

    def test_unsupported_occupancy_is_not_redistributed_and_invalidates_full_record_metrics(self):
        P1 = np.array([[1.], [np.nan]])
        metrics, mass, support = chirp_prediction.power_metrics(np.array([[.75], [.25]]), P1)
        self.assertAlmostEqual(support, .75)
        self.assertAlmostEqual(mass.sum(), .75)
        self.assertTrue(all(np.isnan(value) for value in metrics.values()))
        metrics, mass, support = chirp_prediction.power_metrics(np.array([[1.], [0.]]), P1)
        self.assertEqual(metrics["mean"], 1)
        self.assertEqual(metrics["sigma"], 0)
        for occupancy in (np.ones((1, 2)), np.array([[.75], [-.25]]), np.array([[.25], [.25]])):
            with self.assertRaises(ValueError): chirp_prediction.power_distribution(occupancy, P1)

    def test_empirical_power_is_time_weighted_and_invariant_to_extra_timestamps(self):
        coarse = distributions.power_histogram([0, 1, 4], [1, 5, 999])
        fine   = distributions.power_histogram([0, .2, 1, 2, 4], [1, 1, 5, 5, 999])
        np.testing.assert_array_equal(coarse.power_W, [1, 5])
        np.testing.assert_allclose(coarse.time_mass, [.25, .75])
        np.testing.assert_array_equal(coarse.power_W, fine.power_W)
        np.testing.assert_allclose(coarse.time_mass, fine.time_mass)
        self.assertEqual(distributions.extract_power_metrics(coarse)[0], 4)
        self.assertEqual(distributions.extract_power_median(coarse), 5)

    def test_power_histogram_pooling_keeps_partial_groups_and_both_slope_signs(self):
        slopes = characterization.bin_limits([1, 2, 3], mirrored=True)
        values = np.arange(5 * 6 * 4, dtype=float).reshape(5, 6, 4)
        pooled = characterization.pool_power_totals(values, slopes, 2)
        self.assertEqual(pooled.shape, (3, 4, 4))
        np.testing.assert_array_equal(pooled.sum(axis=(0, 1)), values.sum(axis=(0, 1)))
        np.testing.assert_array_equal(pooled[:, :2].sum(axis=(0, 1)), values[:, :3].sum(axis=(0, 1)))
        np.testing.assert_array_equal(pooled[:, 2:].sum(axis=(0, 1)), values[:, 3:].sum(axis=(0, 1)))

    def test_power_window_average_keeps_every_window_energy(self):
        time_s          = np.array([0, .3, 1, 1.7, 2.5])
        power_W         = np.array([1., 5, 2, 7, 7])
        edges, average  = power_model.average_on_grid(time_s, power_W, 1)
        np.testing.assert_allclose(edges, [0, 1, 2, 2.5])
        np.testing.assert_allclose(average, [.3 + 3.5, 1.4 + 2.1, 7, 7])
        self.assertAlmostEqual(np.sum(average[:-1] * np.diff(edges)), np.sum(power_W[:-1] * np.diff(time_s)))

    def test_online_power_averages_match_the_native_trace(self):
        rng     = np.random.default_rng(3)
        updates = np.cumsum(rng.uniform(1e-6, 3e-5, 4000))                     # Irregular adaptive-like timestamps.
        updates = np.insert(updates, [100, 2000], updates[[99, 1999]])        # Repeated timestamps overwrite the held power.
        events  = rng.random(len(updates)) < .05
        idle_W  = rng.uniform(1e-6, 2e-6, len(updates))
        native, windowed = power_model.PowerTrace(), power_model.PowerTrace(window_s=1e-4)
        for trace in (native, windowed):
            for time_s, idle, event in zip(updates, idle_W, events): trace.record(time_s, idle, 1e-10, 1e-5, int(event))  # Pulses end between updates.
        self.assertEqual(len(windowed.time_s), 0)                             # Nothing per update is stored.
        edges, average = power_model.average_on_grid(native.time_s, native.power_W, 1e-4)
        online_edges, online_average = windowed.averages()
        np.testing.assert_array_equal(online_edges, edges)
        np.testing.assert_allclose(online_average, average, rtol=1e-12)
        for key, value in native.summary().items(): self.assertAlmostEqual(windowed.summary()[key] / value, 1, places=10)
        segment_edges = np.concatenate(([native.time_s[0]], np.sort(rng.uniform(native.time_s[0], native.time_s[-1], 50)), [native.time_s[-1]]))
        segments      = power_model.PowerTrace(edges_s=segment_edges)
        for time_s, power_W in zip(native.time_s, native.power_W): segments._append(time_s, power_W)
        segment_starts, segment_average = segments.averages()
        np.testing.assert_array_equal(segment_starts, segment_edges)
        cumulative = np.concatenate(([0.0], np.cumsum(np.asarray(native.power_W)[:-1] * np.diff(native.time_s))))
        index      = np.clip(np.searchsorted(native.time_s, segment_edges, side="right") - 1, 0, len(native.time_s) - 1)
        energy     = cumulative[index] + np.asarray(native.power_W)[index] * (segment_edges - np.asarray(native.time_s)[index])
        np.testing.assert_allclose(segment_average[:-1] * np.diff(segment_edges), np.diff(energy), rtol=1e-12)

    def test_adc_power_storage_does_not_change_the_simulation(self):
        signal  = generator.generate_ramp_chirp(.4, .6, [100, 200])
        results = {}
        for name, options in (("native", {}), ("windows", {"power_window_s": 1e-4}), ("segments", {"power_edges_s": [signal.time[0], .3 * signal.time[-1], signal.time[-1]]})):
            adc                  = snh.make_adc()
            adc.comps.noise.seed = 7
            adc.reset()
            adc.load_input_signal(signal)
            adc.run(fs_Hz=1e5, adaptive_sampling=[.05, .45, 1e5, 1e6], progress=False, **options)
            results[name] = (np.asarray(adc.get_eb_tx_s()), adc.power, adc.power_trace)
        native = results["native"][1]
        for name in ("windows", "segments"):
            np.testing.assert_array_equal(results[name][0], results["native"][0])  # Same crossings.
            self.assertEqual(len(results[name][2].time_s), 0)
        edges, average = power_model.average_on_grid(native.time, native.data, 1e-4)
        np.testing.assert_array_equal(results["windows"][1].time, edges)
        np.testing.assert_allclose(results["windows"][1].data, average, rtol=1e-12)
        self.assertEqual(results["windows"][1].params["power_window_s"], 1e-4)
        segment = results["segments"][1]
        self.assertAlmostEqual(np.sum(segment.data[:-1] * np.diff(segment.time)) / np.sum(native.data[:-1] * np.diff(native.time)), 1, places=12)

    def test_script_stores_light_results_and_evaluates_from_disk(self):
        path      = pathlib.Path(__file__).resolve().parents[1] / "step_by_step.py"
        cells     = ["\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")) for cell in path.read_text().split("#In[]:")]
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root      = pathlib.Path(directory)
            overrides = dict(FORCE_CHARACTERIZATION_RUNS=False, FORCE_MATRICES=False, FORCE_TIME_DOMAIN=False, RESULTS_DIR=root / "results", CHARACTERIZATION_RUNS_FILE=root / "results" / "characterization_runs.pkl", CHARACTERIZATION_FILE=root / "results" / "characterization.pkl", SIGNALS_DIR=root, CHIRP_FILE=root / "chirp.pkl", SIGNALS=["chirp"], RUNS_N=2, AMPLITUDE_LOW_V=.4, AMPLITUDE_HIGH_V=.6, SLOPES_V_S=[100, 200], CHARAC_VIN_BINS_V=[.425, .475, .525, .575], CHARAC_DVIN_BINS_V_S=[100, 200], SIGNAL_VIN_BINS_V=[.425, .475, .525, .575], SIGNAL_DVIN_BINS_V_S=[100, 200], PLOT_MATRICES=False)
            namespace = {"__file__": str(path)}
            exec(cells[1], namespace)
            namespace.update(overrides)
            namespace["PLOTTING"] = namespace["simulation"].PlottingParameters(enabled=False)
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in cells[2:]: exec(cell, namespace)
            with namespace["CHARACTERIZATION_FILE"].open("rb") as stream: matrices = pickle.load(stream)
            with namespace["CHARACTERIZATION_RUNS_FILE"].open("rb") as stream: chirp_runs = pickle.load(stream)
            self.assertEqual(sorted(chirp_runs["runs"][0]), ["crossings", "energy_J", "time_s"])  # No per-step arrays are stored.
            self.assertEqual(matrices["P"].ndim, 2)
            np.testing.assert_allclose(matrices["fine_energy_J"], sum(run["energy_J"] for run in chirp_runs["runs"]))
            run = namespace["td_runs"]["chirp"]
            self.assertNotIn(run["noise_seed"], matrices["noise_seeds"])
            self.assertEqual(run["noise_seed"], namespace["TEST_NOISE_SEED"])
            np.testing.assert_allclose(np.diff(run["power"].time)[:-1], namespace["POWER_WINDOW_S"])  # Fixed grid, independent of the ADC's crossings.
            self.assertTrue((root / "results" / "chirp" / "input.pkl").exists())
            self.assertAlmostEqual(namespace["matrix_results"]["Uniform"]["power"]["weights"].sum(), 1)

            # Replay the time-domain cell: a saved run is loaded, and a forced run with the same seed reproduces it.
            td_cell = next(cell for cell in cells if "# Time-domain simulation: run" in cell)
            output  = io.StringIO()
            with contextlib.redirect_stdout(output): exec(td_cell, namespace)
            self.assertIn("loaded", output.getvalue())
            namespace["FORCE_TIME_DOMAIN"] = True
            with contextlib.redirect_stdout(io.StringIO()): exec(td_cell, namespace)
            repeated = namespace["td_runs"]["chirp"]
            np.testing.assert_array_equal(repeated["crossings"].time, run["crossings"].time)
            np.testing.assert_array_equal(repeated["power"].data, run["power"].data)

            # A cold metrics cell loads matrices, inputs, and runs from disk only; the chirp runs are not needed.
            namespace["CHARACTERIZATION_RUNS_FILE"].unlink()
            cold = {"__file__": str(path)}
            exec(cells[1], cold)
            cold.update(overrides)
            with contextlib.redirect_stdout(io.StringIO()): exec(cells[-1], cold)
            for magnitude in ("power", "rate", "frequency"):
                for name in ("Uniform", "chirp"): self.assertEqual(cold["matrix_results"][name][magnitude]["metrics"], namespace["matrix_results"][name][magnitude]["metrics"])
                self.assertEqual(cold["td_results"]["chirp"][magnitude]["metrics"], namespace["td_results"]["chirp"][magnitude]["metrics"])
