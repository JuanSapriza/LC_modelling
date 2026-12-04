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

    def test_small_script_runs_fresh_seeded_control_and_predicts_without_characterization_runs(self):
        path      = pathlib.Path(__file__).resolve().parents[1] / "step_by_step.py"
        cells     = path.read_text().split("#In[]:")
        namespace = {"__file__": str(path)}
        exec("\n".join(line for line in cells[1].splitlines() if not line.lstrip().startswith("%")), namespace)
        exec(cells[2], namespace)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = pathlib.Path(directory)
            namespace.update(FORCE_RUN=True, ADC_NAME="mock/snh", RUNS_N=2, AMPLITUDE_LOW_V=.4, AMPLITUDE_HIGH_V=.6, SLOPES_V_S=[100, 200], CHARAC_VIN_BINS_V=[.425, .475, .525, .575], CHARAC_DVIN_BINS_V_S=[100, 200], SIGNAL_VIN_BINS_V=[.425, .475, .525, .575], SIGNAL_DVIN_BINS_V_S=[100, 200], CROSSINGS_FILE=root / "runs.pkl", CHARACTERIZATION_FILE=root / "matrices.pkl", CHIRP_FILE=root / "chirp.pkl", SIGNAL_FILE=root / "chirp.pkl", PLOT_MATRICES=False)
            namespace["PLOTTING"] = namespace["simulation"].PlottingParameters(enabled=False)
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in cells[3:]: exec("\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")), namespace)
            with namespace["CHARACTERIZATION_FILE"].open("rb") as stream: matrices = pickle.load(stream)
            signal_name = next(iter(namespace["signals"]))
            run = namespace["test_runs"][signal_name]
            self.assertNotIn(run["noise_seed"], matrices["noise_seeds"])
            self.assertEqual(run["noise_seed"], namespace["TEST_NOISE_SEED"])
            self.assertEqual(matrices["P"].ndim, 2)
            self.assertNotIn("power_bins_W", matrices)
            np.testing.assert_array_equal(namespace["P1"], matrices["P"])
            np.testing.assert_allclose(namespace["D1_matrices"]["Uniform"]["power"], 1 / 16)
            np.testing.assert_allclose(namespace["D1_matrices"][signal_name]["power"].sum(axis=0), [1 / 6, 1 / 3, 1 / 3, 1 / 6])
            # The power_samples cell hands over the three distributions; nothing else is pre-binned.
            samples = namespace["power_samples"]
            self.assertEqual(sorted(samples), ["P1 (uniform)", "P1 weighted by D1", "tdP"])
            cell_power = namespace["P1"].ravel()
            np.testing.assert_array_equal(samples["P1 (uniform)"]["values_W"], cell_power)
            np.testing.assert_array_equal(samples["P1 weighted by D1"]["values_W"], cell_power)
            np.testing.assert_allclose(samples["P1 (uniform)"]["weights"], 1 / cell_power.size)
            self.assertAlmostEqual(samples["P1 (uniform)"]["weights"].sum(), 1)
            np.testing.assert_allclose(samples["P1 weighted by D1"]["weights"], namespace["D1_matrices"][signal_name]["power"].ravel())
            self.assertAlmostEqual(samples["P1 weighted by D1"]["weights"].sum(), 1)
            power = run["power"]
            np.testing.assert_array_equal(samples["tdP"]["values_W"], power.data[:-1])
            np.testing.assert_allclose(samples["tdP"]["weights"], np.diff(power.time) / (power.time[-1] - power.time[0]))
            self.assertAlmostEqual(samples["tdP"]["weights"].sum(), 1)
            mean = namespace["model_metrics"][signal_name]["power"]["mean"]
            self.assertAlmostEqual(mean * 1e6, matrices["power_energy_J"].sum() / matrices["power_time_s"].sum() * 1e6)
            empirical_mean = namespace["ground_truth"][signal_name]["power"]["mean"]
            power          = run["power"]
            self.assertAlmostEqual(empirical_mean * 1e6, np.sum(power.data[:-1] * np.diff(power.time)) / (power.time[-1] - power.time[0]) * 1e6)

            # Replay only the empirical cell: the same seed reproduces every retained array.
            run_cell = next(cell for cell in cells if "# Run fresh empirical simulations" in cell)
            with contextlib.redirect_stdout(io.StringIO()): exec(run_cell, namespace)
            repeated = namespace["test_runs"][signal_name]
            np.testing.assert_array_equal(repeated["crossings"].time, run["crossings"].time)
            np.testing.assert_array_equal(repeated["crossings"].data, run["crossings"].data)
            np.testing.assert_array_equal(repeated["power"].time, run["power"].time)
            np.testing.assert_array_equal(repeated["power"].data, run["power"].data)

            # A cold evaluation loads matrices and input only, then performs a fresh test.
            namespace["CROSSINGS_FILE"].unlink()
            cold = {"__file__": str(path)}
            exec("\n".join(line for line in cells[1].splitlines() if not line.lstrip().startswith("%")), cold)
            exec(cells[2], cold)
            for key in ("CHARACTERIZATION_FILE", "SIGNAL_FILE", "SIGNAL_VIN_BINS_V", "SIGNAL_DVIN_BINS_V_S"):
                cold[key] = namespace[key]
            cold.update(PLOT_MATRICES=False)
            cold["PLOTTING"] = cold["simulation"].PlottingParameters(enabled=False)
            first = next(index for index, cell in enumerate(cells) if "# Load the compact matrices" in cell)
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in cells[first:]: exec("\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")), cold)
            self.assertNotIn("power_runs", cold)
            np.testing.assert_array_equal(cold["test_runs"][signal_name]["power"].data, run["power"].data)

            # Model metrics need no observations and are unchanged if empirical data disappear.
            model_cell = next(cell for cell in cells if "# Compute model-only metrics" in cell)
            cold["test_runs"] = None
            del cold["ground_truth"]
            with contextlib.redirect_stdout(io.StringIO()): exec(model_cell, cold)
            self.assertEqual(cold["model_metrics"], namespace["model_metrics"])
