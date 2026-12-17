import contextlib
import io
import pathlib
import pickle
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from adc.definitions import test_adc
from adc.definitions import rtvcm_adc
from adc.definitions import offinj_adc
from adc.definitions.mock import dac, snh, offinj, fr
from model import chirp_characterization as characterization
from model import chirp_plots
from model import empirical_plots
from model import reconstruction
from signals import generator
from tools import timeseries
from tools import ts_params


class ChirpCharacterizationTests(unittest.TestCase):
    def test_generator_preserves_requested_slopes_order_and_vertices_after_pickle(self):
        signal = generator.generate_ramp_chirp(.123456789, .876543219, [7, 3, 11])
        loaded = pickle.loads(pickle.dumps(signal))
        np.testing.assert_array_equal(loaded.time, signal.time)
        np.testing.assert_array_equal(loaded.data, signal.data)
        np.testing.assert_allclose(np.diff(loaded.data) / np.diff(loaded.time), [7, -7, 3, -3, 11, -11], rtol=1e-14)
        np.testing.assert_array_equal(loaded.data[::2], [.123456789] * 4)
        np.testing.assert_array_equal(loaded.data[1::2], [.876543219] * 3)
        self.assertEqual(loaded.time.dtype, np.float64)
        self.assertEqual(loaded.data.dtype, np.float64)
        self.assertIsNone(loaded.params[ts_params.TSP_F_HZ])

    def test_reset_repeats_current_seed_and_new_seeds_replay_across_adc_instances(self):
        signal = generator.generate_ramp_chirp(.4, .6, [1000])
        runs   = []
        seeds  = []
        for _ in range(2):
            adc          = test_adc.make_adc()
            dac_values   = adc.comps.dac.out_vals_V.copy()
            instance_runs = []
            instance_seeds = []
            for new_seed in (False, True, False, True):
                adc.reset(new_noise_seed=new_seed)
                self.assertEqual(len(adc.eb_txs_s), 0)
                self.assertEqual(adc.comps.noise.out_V, 0)
                adc.load_input_signal(signal)
                adc.run(adaptive_sampling=[.05, .45, 1e5, 1e6], progress=False)
                instance_runs.append(np.asarray(adc.get_eb_tx_s()).copy())
                instance_seeds.append(adc.comps.noise.seed)
                np.testing.assert_array_equal(adc.comps.dac.out_vals_V, dac_values)
            runs.append(instance_runs)
            seeds.append(instance_seeds)
        self.assertEqual(seeds[0], seeds[1])
        self.assertEqual(seeds[0][1], seeds[0][2])
        self.assertEqual(len(set(seeds[0])), 3)
        for first, second in zip(runs[0], runs[1]): np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(runs[0][1], runs[0][2])
        self.assertFalse(np.array_equal(runs[0][0], runs[0][1]))

    def test_irregular_chirp_can_also_use_fixed_step_simulation(self):
        adc    = test_adc.make_adc()
        signal = generator.generate_ramp_chirp(.4, .6, [1000, 2000])
        adc.load_input_signal(signal)
        adc.run(fs_Hz=1e6, progress=False)
        self.assertGreater(len(adc.get_eb_tx_s()), 1)
        self.assertEqual(adc.sim_input_signal.time[-1], signal.time[-1])

    def test_intervals_use_interpolation_ending_voltage_and_recorded_event_direction(self):
        signal    = generator.generate_ramp_chirp(0, 1, [2])
        crossings = timeseries.Timeseries("events", time=[.1, .2, .3, .6, .7], data=[1, 1, -1, -1, -1], f_Hz=None, time_dtype=np.float64)
        records   = characterization.interval_records(signal, crossings)
        expected  = [[.4, 2, .2, 1], [.8, 2 / 3, .2, -1], [.6, -2, .2, -1]]
        # The middle retained pair spans the turnaround; only matching event direction selects it.
        np.testing.assert_allclose(records, expected, atol=1e-14)
        self.assertEqual(len(characterization.interval_records(signal, timeseries.Timeseries("empty", time=[], data=[], f_Hz=None))), 0)

    def test_left_inclusive_limits_overflow_and_independent_signed_slope_cells(self):
        amplitudes = characterization.bin_limits([1, 2, 4])
        slopes     = characterization.bin_limits([1, 4, 16], mirrored=True, logarithmic=True)
        np.testing.assert_allclose(amplitudes, [-np.inf, 1.5, 3, np.inf])
        np.testing.assert_allclose(slopes, [-np.inf, -8, -2, 0, 2, 8, np.inf])
        records = [(-5, -5, 1, -1), (1, -1, 1, -1), (2, 1, 1, 1), (4, 5, 1, 1), (20, 9, 1, 1), (.2, 4, 1, 1)]
        cells   = characterization.group_records(records, amplitudes, slopes)
        for record, index in zip(records, [(0, 1), (0, 2), (1, 3), (2, 4), (2, 5), (0, 4)]):
            self.assertEqual(cells[index[0]][index[1]], [record])

    def test_mixed_cells_keep_their_majority_direction(self):
        records = [(.5, 2, 1, 1)] * 3 + [(.5, 2, 5, -1)] + [(.5, -2, 1, 1)]
        cells, reasons = characterization.group_records(records, characterization.bin_limits([.5]), characterization.bin_limits([1, 10], mirrored=True, logarithmic=True), return_reasons=True)
        self.assertEqual(cells[0][2], [(.5, 2, 1, 1)] * 3)    # The single opposite-direction interval is removed.
        self.assertEqual(cells[0][1], [(.5, -2, 1, 1)])       # A single-direction cell is kept even if it opposes the slope sign.
        self.assertIsNone(reasons[0][2])
        cells, reasons = characterization.group_records(records, characterization.bin_limits([.5]), characterization.bin_limits([1, 10], mirrored=True, logarithmic=True), return_reasons=True, majority=False)
        self.assertEqual(cells[0][2], [])                     # Without the majority rule, any mixed cell is emptied.
        self.assertEqual(reasons[0][2], "mixed crossings")
        self.assertEqual(cells[0][1], [(.5, -2, 1, 1)])

    def test_mixed_cells_are_empty_and_excluded_from_baseline_and_global_count(self):
        records   = [(.1, 2, 1, 1)] * 9 + [(.7, 2, 3, -1), (1.2, 2, 100, 1), (1.2, 2, 100, -1)]
        cells     = characterization.group_records(records, characterization.bin_limits([.4, .8, 1.2]), characterization.bin_limits([1, 10], mirrored=True, logarithmic=True))
        baseline  = characterization.median_width(cells)
        centers   = characterization.width_bin_centers(1, 4, 4)  # Bins [0, 1), [1, 2), [2, 3), [3, inf).
        counts, widths, directions = characterization.width_histograms(cells, centers)
        C1        = characterization.normalize_histograms(counts, globally=True)
        W1        = characterization.normalize_histograms(counts)
        self.assertEqual(cells[2][2], [])
        self.assertEqual(baseline, 2)
        self.assertIsNone(counts[2][2])
        self.assertIsNone(C1[2][2])
        self.assertIsNone(W1[2][2])
        self.assertEqual(counts[0][2][1], 9)  # Width 1 falls in the [1, 2) bin.
        self.assertEqual(counts[1][2][3], 1)  # Width 3 falls in the [3, inf) bin.
        self.assertAlmostEqual(C1[0][2].sum(), .9)
        self.assertAlmostEqual(C1[1][2].sum(), .1)
        self.assertEqual(W1[0][2].sum(), 1)
        self.assertEqual(W1[1][2].sum(), 1)
        self.assertEqual(directions[1][2], -1)  # Recorded direction, despite positive input slope.
        np.testing.assert_array_equal(widths[1][2], -np.array([0, 1, 2, 3, np.inf]))

    def test_width_bins_are_even_from_zero_and_overflow_is_counted_in_the_last_bin(self):
        centers = characterization.width_bin_centers(.5, 2, 4)
        np.testing.assert_allclose(centers, [.125, .375, .625, .875])
        np.testing.assert_allclose(characterization.width_bin_limits(centers), [0, .25, .5, .75, np.inf])
        cells = [[[(.5, 2, 0, 1), (.5, 2, .3, 1), (.5, 2, 9, 1)]]]
        counts, _, _ = characterization.width_histograms(cells, centers)
        np.testing.assert_array_equal(counts[0][0], [1, 1, 0, 1])
        self.assertIsNone(characterization.median_width([[[]]]))
        counts, widths, directions = characterization.width_histograms([[[]]], centers)
        self.assertEqual(counts, [[None]])
        self.assertEqual(widths, [[None]])
        self.assertEqual(directions, [[None]])
        self.assertEqual(characterization.normalize_histograms(counts, globally=True), [[None]])

    def test_timestamp_cells_use_local_slope_and_width_histograms_keep_pair_counts(self):
        signal     = generator.generate_ramp_chirp(0, 1, [1])
        amplitudes = characterization.bin_limits([.25, .75])
        slopes     = characterization.bin_limits([1], mirrored=True)
        run_cells  = characterization.assign_run_cells(signal, [0, .25, .75, 1, 1.25, 1.75, 2], amplitudes, slopes)
        np.testing.assert_array_equal(run_cells["indices"], [[0, 1], [0, 1], [1, 1], [1, 0], [1, 0], [0, 0], [0, 0]])
        np.testing.assert_allclose(run_cells["partition_time_s"], [0, .5, 1, 1.5, 2])
        crossings  = timeseries.Timeseries("events", time=[.25, .75, 1.25, 1.75], data=[1, 1, 1, 1], f_Hz=None, time_dtype=np.float64)
        records    = characterization.interval_records(signal, crossings)
        cells      = characterization.crossing_cells(crossings, run_cells)
        np.testing.assert_array_equal(cells, [[1, 1], [1, 0], [0, 0]])
        self.assertEqual(records[1][1], 0)  # The turnaround pair keeps its measured width but uses the ending timestamp's negative slope cell.
        grouped    = characterization.group_records(records * 2, amplitudes, slopes, cell_indices=np.tile(cells, (2, 1)))
        counts, _, _ = characterization.width_histograms(grouped, characterization.width_bin_centers(.5, 2, 4))
        self.assertEqual(sum(cell.sum() for row in counts for cell in row if cell is not None), 6)
        self.assertEqual(counts[1][0].sum(), 2)
        straight    = [records[0], records[2]]
        direct      = characterization.group_records(straight, amplitudes, slopes)
        from_lookup = characterization.group_records(straight, amplitudes, slopes, cell_indices=cells[[0, 2]])
        self.assertEqual(direct, from_lookup)  # On straight segments only the lookup mechanism changes.

    def test_power_integrals_split_boundaries_and_pool_time_across_runs_and_cells(self):
        signal     = generator.generate_ramp_chirp(0, 1, [1])
        amplitudes = characterization.bin_limits([.25, .75])
        slopes     = characterization.bin_limits([1], mirrored=True)
        run_cells  = characterization.assign_run_cells(signal, [0, .3, 1.2, 2], amplitudes, slopes)
        power      = timeseries.Timeseries("power", time=[0, .25, .5, 1, 1.5, 2], data=[1, 5, 1, 3, 7, 7], f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)
        energy, exposure = characterization.power_totals(power, run_cells, (2, 2))
        np.testing.assert_allclose(energy, [[3.5, 1.5], [1.5, .5]])
        np.testing.assert_allclose(exposure, .5)
        slower     = generator.generate_ramp_chirp(0, 1, [.5])
        more_cells = characterization.assign_run_cells(slower, [0, 1.1, 4], amplitudes, slopes)
        more_power = timeseries.Timeseries("power", time=[0, 4], data=[2, 2], f_Hz=None, time_dtype=np.float64)
        more_energy, more_time = characterization.power_totals(more_power, more_cells, (2, 2))
        P, E, T, V, DV = characterization.coarse_power(energy + more_energy, exposure + more_time, amplitudes, slopes, 2)
        np.testing.assert_allclose(P, [[3, 2]])
        self.assertEqual(E.sum(), 15)
        self.assertEqual(T.sum(), 6)
        np.testing.assert_array_equal(V, [-np.inf, np.inf])
        np.testing.assert_array_equal(DV, [-np.inf, 0, np.inf])
        empty = characterization.coarse_power(np.zeros((2, 2)), np.zeros((2, 2)), amplitudes, slopes, 2)[0]
        self.assertTrue(np.all(np.isnan(empty)))

    def test_input_residence_times_cover_irregular_ramps_holds_and_overflow(self):
        signal     = timeseries.Timeseries("irregular input", time=[10, 12, 15, 15.5, 16.5], data=[0, 2, 2, 0, 0], f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)
        amplitudes = characterization.bin_limits([.25, .75, 1.25, 1.75])
        slopes     = characterization.bin_limits([1, 4], mirrored=True, logarithmic=True)
        cells      = characterization.assign_run_cells(signal, signal.time, amplitudes, slopes)
        exposure   = characterization.cell_time_totals(cells, (4, 4))
        expected   = np.array([[.125, 0, 1.5, 0], [.125, 0, .5, 0], [.125, 0, .5, 0], [.125, 0, 3.5, 0]])
        np.testing.assert_allclose(exposure, expected, atol=1e-14)
        self.assertEqual(exposure.sum(), 6.5)
        # Adding samples along the same linear path must not change its time distribution.
        time       = np.unique(np.concatenate((signal.time, np.arange(10, 16.5, .125))))
        refined    = timeseries.Timeseries("refined input", time=time, data=np.interp(time, signal.time, signal.data), f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)
        more_cells = characterization.assign_run_cells(refined, refined.time, amplitudes, slopes)
        np.testing.assert_allclose(characterization.cell_time_totals(more_cells, (4, 4)), expected, atol=1e-14)

    def test_chirp_input_probability_weights_slopes_by_time_on_an_independent_grid(self):
        signal     = generator.generate_ramp_chirp(0, 1, [1, 4])
        amplitudes = characterization.bin_limits([.125, .375, .625, .875])
        slopes     = characterization.bin_limits([1, 4], mirrored=True, logarithmic=True)
        cells      = characterization.assign_run_cells(signal, signal.time, amplitudes, slopes)
        exposure   = characterization.cell_time_totals(cells, (4, 4))
        np.testing.assert_allclose(exposure, np.tile([.0625, .25, .25, .0625], (4, 1)))
        D1 = exposure / exposure.sum()
        np.testing.assert_allclose(D1.sum(axis=0), [.1, .4, .4, .1])
        self.assertAlmostEqual(D1.sum(), 1)

    def test_signal_cell_builds_D1_from_a_pickle_without_characterization_or_adc_results(self):
        path      = pathlib.Path(__file__).resolve().parents[1] / "step_by_step.py"
        cells     = ["\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")) for cell in path.read_text().split("#In[]:")]  # Skip IPython magics.
        signal    = timeseries.Timeseries("boundary hold", time=[0, 1, 4], data=[.5, .5, .5], f_Hz=None, time_dtype=np.float64, data_dtype=np.float64)
        namespace = {"__file__": str(path)}
        exec(cells[1], namespace)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = pathlib.Path(directory)
            with (root / "hold.pkl").open("wb") as stream: pickle.dump(signal, stream)
            namespace.update(SIGNALS_DIR=root, RESULTS_DIR=root / "results", SIGNALS=["hold"], SIGNAL_VIN_BINS_V=[.25, .75], SIGNAL_DVIN_BINS_V_S=[1, 4], PLOT_MATRICES=False)
            input_cell = next(cell for cell in cells if "# Input signals: load" in cell)
            with contextlib.redirect_stdout(io.StringIO()): exec(input_cell, namespace)
            self.assertTrue((root / "results" / "hold" / "input.pkl").exists())
        expected       = np.zeros((2, 4))
        expected[1, 2] = 1  # Left-inclusive voltage boundary and zero slope belong to the right-hand cells.
        np.testing.assert_array_equal(namespace["inputs"]["hold"]["D1"], expected)
        self.assertEqual(namespace["signal_time_s"].sum(), 4)
        np.testing.assert_array_equal(namespace["inputs"]["hold"]["input_signal"].time, signal.time)

    def test_coarse_power_keeps_zero_boundary_and_partial_outer_groups(self):
        amplitudes = characterization.bin_limits(np.arange(7))
        slopes     = characterization.bin_limits(np.arange(1, 6), mirrored=True)
        energy     = np.arange(70, dtype=float).reshape(7, 10)
        exposure   = np.ones_like(energy)
        P, E, T, V, DV = characterization.coarse_power(energy, exposure, amplitudes, slopes, 3)
        self.assertEqual(P.shape, (3, 4))
        self.assertEqual(E.sum(), energy.sum())
        self.assertEqual(T.sum(), exposure.sum())
        np.testing.assert_array_equal(DV, slopes[[0, 2, 5, 8, 10]])
        np.testing.assert_array_equal(V, amplitudes[[0, 3, 6, 7]])

    def test_rtvcm_power_law_and_native_timeseries_preserve_crossing_energy(self):
        for adaptive in (None, [.05, .45, 1e5, 1e6]):
            adc    = rtvcm_adc.make_adc()
            signal = generator.generate_ramp_chirp(.4, .6, [1000])
            np.testing.assert_allclose(adc.power_parameters.idle([0, .1, .5, .9, 1]), np.array([1.5875, 1.55, 1.4, 1.25, 1.2125]) * 1e-6)
            adc.load_input_signal(signal)
            adc.run(fs_Hz=1e6, adaptive_sampling=adaptive, progress=False)
            self.assertIsInstance(adc.power, timeseries.Timeseries)
            np.testing.assert_array_equal(adc.power.time, adc.power_trace.time_s)
            np.testing.assert_array_equal(adc.power.data, adc.power_trace.power_W)
            time_s       = adc.sim_input_signal.time
            idle_energy  = np.sum(adc.power_parameters.idle(adc.sim_input_signal.data[:-1]) * np.diff(time_s))
            total_energy = np.sum(adc.power.data[:-1] * np.diff(adc.power.time))
            remaining    = sum((end - time_s[-1]) * watts for end, watts in adc.power_trace._pulses)
            self.assertAlmostEqual((total_energy - idle_energy + remaining) / 100e-12, len(adc.get_eb_tx_s()), places=7)
            adc.reset()
            self.assertIsNone(adc.power)

    def test_definitions_share_lc_power_model_and_fr_has_constant_power(self):
        for factory in (rtvcm_adc, offinj_adc, dac, snh, offinj):
            with self.subTest(adc=factory.__name__):
                parameters = factory.make_adc().power_parameters
                np.testing.assert_allclose(parameters.idle([0, .1, .5, .9, 1]), np.array([1.5875, 1.55, 1.4, 1.25, 1.2125]) * 1e-6)
                self.assertEqual(parameters.crossing_energy_J, 100e-12)
                self.assertTrue(parameters.extrapolate_idle)
        parameters = fr.make_adc().power_parameters
        np.testing.assert_allclose(parameters.idle([0, .1, .5, .9, 1]), 2e-6)
        self.assertEqual(parameters.conversion_energy_J, 0)

    def test_parallel_chirp_runs_match_one_adc_reset_before_each_run(self):
        path  = pathlib.Path(__file__).resolve().parents[1] / "step_by_step.py"
        cells = ["\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")) for cell in path.read_text().split("#In[]:")]
        runs  = {}
        for workers in (1, 3):
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
                root      = pathlib.Path(directory)
                namespace = {"__file__": str(path)}
                exec(cells[1], namespace)
                namespace.update(FORCE_CHARACTERIZATION_RUNS=False, FORCE_MATRICES=False, FORCE_TIME_DOMAIN=False, RESULTS_DIR=root, CHARACTERIZATION_RUNS_FILE=root / "runs.pkl", CHARACTERIZATION_FILE=root / "matrices.pkl", CHIRP_FILE=root / "chirp.pkl", RUNS_N=3, AMPLITUDE_LOW_V=.4, AMPLITUDE_HIGH_V=.6, SLOPES_V_S=[100, 200], CHARAC_VIN_BINS_V=[.425, .475, .525, .575], CHARAC_DVIN_BINS_V_S=[100, 200], CHARACTERIZATION_WORKERS=workers)
                namespace["PLOTTING"] = namespace["simulation"].PlottingParameters(enabled=False)
                output = io.StringIO()
                with contextlib.redirect_stdout(output): exec(cells[2], namespace)
                runs[workers] = namespace["chirp_runs"]
                self.assertIn("done 3/3", output.getvalue().split("\r")[-1])            # The last progress line reports every run complete.
                if workers > 1: self.assertIsNone(namespace["adc"])  # Every run was simulated in a worker process.
                chirp = namespace["chirp"]
                chirp_cells = namespace["chirp_cells"]
        adc = snh.make_adc()
        adc.verbose = False
        for run_index, (serial, parallel) in enumerate(zip(runs[1], runs[3])):
            adc.reset(new_noise_seed=True)                                    # The former loop: one ADC, reset before each run.
            adc.load_input_signal(chirp)
            adc.run(fs_Hz=1e5, adaptive_sampling=[.05, .45, 1e5, 1e6], progress=False, power_edges_s=chirp_cells["partition_time_s"])
            for run in (serial, parallel):
                self.assertEqual(run["crossings"].params["noise_seed"], adc.comps.noise.seed)
                np.testing.assert_array_equal(run["crossings"].time, adc.get_eb_tx_s())
                np.testing.assert_array_equal(run["crossings"].data, adc.get_eb_dirs())
            np.testing.assert_array_equal(serial["energy_J"], parallel["energy_J"])
            np.testing.assert_array_equal(serial["time_s"], parallel["time_s"])
        self.assertEqual(len({run["crossings"].params["noise_seed"] for run in runs[3]}), 3)

    def test_step_script_characterizes_once_and_rebuilds_matrices_from_light_runs(self):
        path      = pathlib.Path(__file__).resolve().parents[1] / "step_by_step.py"
        cells     = ["\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")) for cell in path.read_text().split("#In[]:")]  # Skip IPython magics.
        namespace = {"__file__": str(path)}
        exec(cells[1], namespace)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root      = pathlib.Path(directory)
            overrides = dict(FORCE_CHARACTERIZATION_RUNS=False, FORCE_MATRICES=False, FORCE_TIME_DOMAIN=False, ADC_NAME="mock/offinj", RESULTS_DIR=root, CHARACTERIZATION_RUNS_FILE=root / "characterization_runs.pkl", CHARACTERIZATION_FILE=root / "characterization.pkl", SIGNALS_DIR=root, CHIRP_FILE=root / "chirp.pkl", SIGNALS=["chirp"], RUNS_N=2, AMPLITUDE_LOW_V=.4, AMPLITUDE_HIGH_V=.6, SLOPES_V_S=[10, 20], SIGNAL_VIN_BINS_V=[.425, .475, .525, .575], SIGNAL_DVIN_BINS_V_S=[10, 20])
            namespace.update(overrides)
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in cells[2:5]: exec(cell, namespace)  # Characterization, loaded matrices, and input signals.
            figures = [plt.figure(number) for number in plt.get_fignums()]  # Last-run traces, width, selected-cell histogram, power, F1, R1, C1, signal, and D1.
            plt.close("all")
            self.assertEqual(len(figures), 9)
            with namespace["CHIRP_FILE"].open("rb") as stream: stored_signal = pickle.load(stream)
            self.assertIsInstance(stored_signal, timeseries.Timeseries)
            chirp_input = namespace["inputs"]["chirp"]
            np.testing.assert_array_equal(chirp_input["input_signal"].time, stored_signal.time)
            np.testing.assert_array_equal(chirp_input["input_signal"].data, stored_signal.data)  # The control chirp must remain unchanged.
            self.assertEqual(chirp_input["D1"].shape, (4, 4))
            self.assertAlmostEqual(namespace["signal_time_s"].sum(), stored_signal.time[-1] - stored_signal.time[0])
            np.testing.assert_allclose(chirp_input["D1"].sum(axis=0), [1 / 6, 1 / 3, 1 / 3, 1 / 6])
            for plot_file in (root / "characterization_W1.png", root / f"characterization_W1_cell_{namespace['WIDTH_VIN_INDEX']}_{namespace['WIDTH_DVIN_INDEX']}.png", root / "characterization_P.png", root / "chirp" / "D1.png"):
                image = plt.imread(plot_file)
                self.assertEqual(image.shape[2], 4)
                self.assertEqual(image[0, 0, 3], 0)
            trace_labels = [line.get_label() for axis in figures[0].axes for line in axis.get_lines()]
            self.assertIn("zoh.data", trace_labels)
            matrix_titles = [axis.get_title(loc="left") for axis in figures[1].axes if axis.get_title(loc="left")]  # Exclude the colorbar axis.
            self.assertEqual(matrix_titles, ["cell-normalized"])
            with namespace["CHARACTERIZATION_RUNS_FILE"].open("rb") as stream: saved = pickle.load(stream)
            self.assertEqual(set(saved), {"adc_name", "input_signal", "runs", "amplitude_edges_V", "slope_edges_V_s", "power_parameters", "nominal_width_V", "empirical"})
            self.assertEqual(len(saved["runs"]), 2)
            for run in saved["runs"]:
                self.assertEqual(set(run), {"crossings", "energy_J", "time_s"})  # No per-step arrays.
                self.assertIsInstance(run["crossings"], timeseries.Timeseries)
                self.assertTrue(np.all(np.isin(run["crossings"].data, [-1, 1])))
                self.assertTrue(np.all(np.diff(run["crossings"].time) > 0))
            self.assertNotEqual(saved["runs"][0]["crossings"].params["noise_seed"], saved["runs"][1]["crossings"].params["noise_seed"])
            last = namespace["adc"]
            self.assertEqual(len(last.power_trace.time_s), 0)                     # The native power history is never stored during characterization.
            self.assertTrue(last.power.params["power_segments"])
            np.testing.assert_array_equal(last.power.time, namespace["chirp_cells"]["partition_time_s"])
            self.assertAlmostEqual(saved["runs"][-1]["energy_J"].sum() / last.power_trace.summary()["energy_J"], 1)
            with namespace["CHARACTERIZATION_FILE"].open("rb") as stream: matrices = pickle.load(stream)
            ratio  = namespace["POWER_BIN_RATIO"]
            self.assertEqual(matrices["P"].shape, (len(np.arange(0, len(namespace["CHARAC_VIN_BINS_V"]), ratio)), len(np.arange(0, 2 * len(namespace["CHARAC_DVIN_BINS_V_S"]), ratio))))
            self.assertAlmostEqual(matrices["fine_time_s"].sum(), 2 * (saved["input_signal"].time[-1] - saved["input_signal"].time[0]))
            self.assertAlmostEqual(matrices["power_energy_J"].sum() / sum(run["energy_J"].sum() for run in saved["runs"]), 1)
            self.assertAlmostEqual(sum(cell.sum() for row in matrices["W1_global"] for cell in row if cell is not None), 1)
            for row in matrices["W1"]:
                for cell in row:
                    if cell is not None: self.assertAlmostEqual(cell.sum(), 1)

            raw_bytes = namespace["CHARACTERIZATION_RUNS_FILE"].read_bytes()
            for build in (True, False):
                with self.subTest(build_matrices=build):
                    reused = {"__file__": str(path)}
                    exec(cells[1], reused)
                    reused.update(overrides)
                    if build:
                        namespace["CHARACTERIZATION_FILE"].unlink()       # Rebuild solely from the saved chirp runs.
                    else:
                        namespace["CHARACTERIZATION_RUNS_FILE"].unlink()  # Saved matrices need no chirp runs.
                    with mock.patch.object(reused["storage"], "load_adc_definition", side_effect=AssertionError("Must not construct or simulate an ADC")), mock.patch.object(reused["signal_generator"], "generate_ramp_chirp", side_effect=AssertionError("Must not regenerate the input")), contextlib.redirect_stdout(io.StringIO()):
                        for cell in cells[2:5]: exec(cell, reused)
                    self.assertNotIn("adc", reused)
                    if build:
                        self.assertEqual(namespace["CHARACTERIZATION_RUNS_FILE"].read_bytes(), raw_bytes)
                    else:
                        self.assertNotIn("chirp_runs", reused)
                        self.assertNotIn("chirp", reused)
                    self.assertEqual(len(plt.get_fignums()), 8)  # Width, selected-cell histogram, power, F1, R1, C1, signal, and D1 without empirical traces.
                    np.testing.assert_allclose(reused["matrices"]["P"], matrices["P"], equal_nan=True)
                    np.testing.assert_allclose(reused["matrices"]["cell_medians_V"], matrices["cell_medians_V"], equal_nan=True)
                    np.testing.assert_allclose(reused["inputs"]["chirp"]["D1"], chirp_input["D1"])
                    for actual_row, expected_row in zip(reused["matrices"]["W1"], matrices["W1"]):
                        for actual, expected in zip(actual_row, expected_row):
                            if expected is None: self.assertIsNone(actual)
                            else: np.testing.assert_array_equal(actual, expected)
                    plt.close("all")


class ChirpPlotTests(unittest.TestCase):
    def test_selected_width_cell_repeats_matrix_and_preserves_signed_histogram_bins(self):
        amplitudes = characterization.bin_limits([.25, .75])
        slopes     = characterization.bin_limits([1, 10], mirrored=True, logarithmic=True)
        probability = np.array([.1, .2, .3, .4])
        matrix      = [[probability.copy() for _ in range(4)] for _ in range(2)]
        medians     = np.full((2, 4), .01)
        sigma       = np.full((2, 4), .002)
        directions  = [[1] * 4, [-1, 1, 1, 1]]
        edges       = .01 * (np.array([-np.inf, -.5, 0, .5, np.inf]) + 1)
        widths      = [[direction * edges for direction in row] for row in directions]
        reference, reference_ax = chirp_plots.plot_width_matrices(matrix, medians, sigma, .01, directions, amplitudes, slopes)
        fig, ax, histogram_ax   = chirp_plots.plot_width_cell_histogram(matrix, medians, sigma, .01, directions, amplitudes, slopes, widths, 1, 0)
        reference.canvas.draw()
        fig.canvas.draw()
        np.testing.assert_array_equal(ax.collections[0].get_facecolors(), reference_ax.collections[0].get_facecolors())
        np.testing.assert_allclose(ax.get_window_extent().bounds, reference_ax.get_window_extent().bounds)
        selected = ax.patches[0]
        self.assertEqual(selected.get_xy(), (0, 1))
        self.assertEqual((selected.get_width(), selected.get_height()), (1, 1))
        self.assertGreater(selected.get_linewidth(), chirp_plots.matrix_format.CELL_EDGE_WIDTH)
        np.testing.assert_allclose(selected.get_edgecolor(), [0, 0, 0, 1])
        np.testing.assert_array_equal([bar.get_height() for bar in histogram_ax.patches], probability[::-1])
        self.assertTrue(all(bar.get_width() > 0 for bar in histogram_ax.patches))
        self.assertEqual(histogram_ax.patches[0].get_hatch(), chirp_plots.matrix_format.HISTOGRAM_HATCH)
        self.assertEqual(histogram_ax.patches[-1].get_hatch(), chirp_plots.matrix_format.HISTOGRAM_HATCH)
        self.assertGreater(histogram_ax.get_position().x0, fig.axes[2].get_position().x1)
        self.assertEqual(histogram_ax.get_xlabel(), "Signed width (mV)")
        np.testing.assert_array_equal(matrix[1][0], probability)
        plt.close(reference)
        plt.close(fig)
        matrix[1][0] = None
        reasons      = [[None] * 4, ["mixed crossings", None, None, None]]
        fig, _, histogram_ax = chirp_plots.plot_width_cell_histogram(matrix, medians, sigma, .01, directions, amplitudes, slopes, widths, 1, 0, undefined_reasons=reasons)
        self.assertEqual(len(histogram_ax.patches), 0)
        self.assertIn("mixed crossings", histogram_ax.texts[0].get_text())
        plt.close(fig)
        with self.assertRaises(IndexError):
            chirp_plots.plot_width_cell_histogram(matrix, medians, sigma, .01, directions, amplitudes, slopes, widths, -1, 0)

    def test_signal_probability_plot_is_transparent_grayscale_with_shared_matrix_size(self):
        amplitudes = characterization.bin_limits([.25, .75])
        slopes     = characterization.bin_limits([1, 10], mirrored=True, logarithmic=True)
        middle     = np.sqrt(1e-6 * 1e-1)
        D1         = np.array([[0, middle, .1, 0], [.25, 0, .25, .4 - middle]])
        fig, ax    = chirp_plots.plot_signal_matrix(D1, amplitudes, slopes)
        power_fig, power_ax = chirp_plots.plot_power_matrix(np.ones_like(D1) * 2e-6, amplitudes, slopes)
        fig.canvas.draw()
        power_fig.canvas.draw()
        shades = ax.collections[0].get_facecolors()
        np.testing.assert_allclose(shades[0], [1, 1, 1, 0])
        np.testing.assert_allclose(shades[1], [.5, .5, .5, .5])
        np.testing.assert_allclose(shades[2], [0, 0, 0, 1])
        np.testing.assert_allclose(shades[4], [0, 0, 0, 1])  # Values above 1E-1 remain opaque black.
        self.assertIsInstance(ax.collections[0].norm, matplotlib.colors.LogNorm)
        np.testing.assert_allclose(fig.axes[1].get_ylim(), [1e-6, 1e-1])
        self.assertEqual([label.get_text() for label in fig.axes[1].get_yticklabels()], ["1E-6", "1E-5", "1E-4", "1E-3", "1E-2", "1E-1"])
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Probability")
        np.testing.assert_allclose(fig.get_size_inches(), power_fig.get_size_inches())
        np.testing.assert_allclose(ax.get_window_extent().size, power_ax.get_window_extent().size)
        self.assertEqual(ax.get_aspect(), 1)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            filename = pathlib.Path(directory) / "D1.png"
            chirp_plots.save_matrix(fig, filename)
            image = plt.imread(filename)
            self.assertEqual(image[0, 0, 3], 0)
            x, y = ax.transData.transform((.5, .5)) * chirp_plots.matrix_format.EXPORT_DPI / fig.dpi
            self.assertEqual(image[image.shape[0] - 1 - int(y), int(x), 3], 0)  # A never-occupied cell is transparent inside the exported matrix.
        plt.close(fig)
        plt.close(power_fig)

    def test_power_plot_uses_fixed_0_5_microwatt_scale_with_40_percent_whiteness(self):
        amplitudes = characterization.bin_limits([.25, .75])
        slopes     = characterization.bin_limits([1, 10], mirrored=True, logarithmic=True)
        power      = np.array([[0, 1, 2, np.nan], [0, 1, 2, 7]]) * 1e-6
        fig, ax    = chirp_plots.plot_power_matrix(power, amplitudes, slopes)
        fig.canvas.draw()
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Power (µW)")
        self.assertEqual(ax.get_title(loc="left"), "time-weighted mean")
        shades = ax.collections[0].get_facecolors()[:, :3]
        for column, value in enumerate((0.0, 1.0, 2.0)):
            np.testing.assert_allclose(shades[column], 1 + .6 * (np.asarray(chirp_plots.RELATIVE_CMAP(value / 5)[:3]) - 1))  # Fixed 0-5 µW scale keeps 40% whiteness.
        np.testing.assert_allclose(shades[7], 1 + .6 * (np.asarray(chirp_plots.RELATIVE_CMAP(1.0)[:3]) - 1))  # Above-scale cells saturate at full color.
        np.testing.assert_allclose(shades[3], [.75, .75, .75])
        np.testing.assert_allclose(fig.axes[1].get_ylim(), [0, 5])
        plt.close(fig)

    def test_zoh_starts_at_input_and_steps_by_signed_baseline_width(self):
        signal    = generator.generate_ramp_chirp(0, 1, [2])
        crossings = timeseries.Timeseries("events", time=[.1, .2, .3, .4], data=[1, 1, -1, 1], f_Hz=None, time_dtype=np.float64)
        zoh       = reconstruction.zoh_from_crossings(signal, crossings, .2)
        np.testing.assert_allclose(zoh.time, [0, .1, .2, .3, .4, signal.time[-1]])
        np.testing.assert_allclose(zoh.data, [0, .2, .4, .2, .4, .4])
        self.assertEqual(zoh.data.dtype, np.float64)
        self.assertEqual(reconstruction.zoh_from_crossings(signal, crossings, None), None)
        self.assertEqual(reconstruction.zoh_from_crossings(signal, crossings, 0), None)
        empty = timeseries.Timeseries("empty", time=[], data=[], f_Hz=None)
        held  = reconstruction.zoh_from_crossings(signal, empty, .2)
        np.testing.assert_allclose(held.data, [0, 0])  # Start value is held to the input end.

    def test_dotted_timeseries_traces_use_their_own_time_axis(self):
        series = timeseries.Timeseries("series", time=[1, 2, 3], data=[5, 6, 7], f_Hz=None)
        adc    = SimpleNamespace(zoh=series, input_signal=series, sampling_kind="level_crossing", sim_input_signal=series)
        np.testing.assert_array_equal(empirical_plots.signal_time(adc, "self.zoh.data"), series.time)
        np.testing.assert_array_equal(empirical_plots.signal_time(adc, "self.zoh.data"), [1, 2, 3])

    def test_undefined_cell_messages_list_reasons_with_bin_ranges(self):
        reasons    = [["no crossings", None], [None, "mixed crossings"]]
        amplitudes = characterization.bin_limits([.5, 1])
        slopes     = characterization.bin_limits([1], mirrored=True, logarithmic=True)
        messages   = chirp_plots.undefined_cell_messages(reasons, amplitudes, slopes)
        self.assertEqual(messages, [
            "Undefined cells (no crossings): 1 [([-inf, 0.75), [-inf, 0))]",
            "Undefined cells (mixed crossings): 1 [([0.75, inf), [0, inf))]",
        ])

    def test_cell_colors_map_medians_by_color_mode(self):
        matrix  = [[None, [1]], [[1], [1]]]
        medians = np.array([[np.nan, 1], [2, 3]])
        sigma   = np.array([[np.nan, 0], [0, 2]])
        shades  = chirp_plots.cell_colors(matrix, medians, sigma, 2, 2)
        np.testing.assert_allclose(shades[0, 0], [.75, .75, .75])                                        # Undefined cells are gray.
        np.testing.assert_allclose(shades[0, 1], 1 + .2 * (np.asarray(plt.get_cmap("RdYlGn")(.375)[:3]) - 1))  # Zero dispersion retains the median hue.
        np.testing.assert_allclose(shades[1, 0], 1 + .2 * (np.asarray(plt.get_cmap("RdYlGn")(.5)[:3]) - 1))
        np.testing.assert_allclose(shades[1, 1], plt.get_cmap("RdYlGn")((50 + 200) / 400)[:3])  # +50% deviation at full color strength.
        clipped  = chirp_plots.cell_colors([[[1]]], np.array([[20.0]]), np.array([[2.0]]), 2, 2)         # 1000% clips to the +200% limit.
        np.testing.assert_allclose(clipped[0, 0], plt.get_cmap("RdYlGn")(1.0)[:3])
        centered = chirp_plots.cell_colors([[[1]]], np.array([[2.0]]), np.array([[2.0]]), 2, 2)          # Equal widths give zero deviation.
        np.testing.assert_allclose(centered[0, 0], plt.get_cmap("RdYlGn")(0.5)[:3])
        relative = chirp_plots.cell_colors([[[1]]], np.array([[2.0]]), np.array([[2.0]]), 2, 2, color_mode="relative")
        np.testing.assert_allclose(relative[0, 0], chirp_plots.RELATIVE_CMAP(.5)[:3])                    # 100% of the global median: green.
        smaller  = chirp_plots.cell_colors([[[1]]], np.array([[-1.0]]), np.array([[2.0]]), 2, 2, color_mode="relative")
        np.testing.assert_allclose(smaller[0, 0], chirp_plots.RELATIVE_CMAP(.25)[:3])                    # 50%: halfway to blue; direction ignored.
        larger   = chirp_plots.cell_colors([[[1]]], np.array([[4.0]]), np.array([[2.0]]), 2, 2, color_mode="relative")
        np.testing.assert_allclose(larger[0, 0], chirp_plots.RELATIVE_CMAP(1.0)[:3])                     # 200%: full red at the range limit.
        beyond   = chirp_plots.cell_colors([[[1]]], np.array([[20.0]]), np.array([[2.0]]), 2, 2, color_mode="relative")
        np.testing.assert_allclose(beyond[0, 0], chirp_plots.RELATIVE_CMAP(1.0)[:3])                     # Beyond 200% stays red.
        degenerate = chirp_plots.cell_colors([[None], [[1]]], np.array([[np.nan], [2]]), np.array([[np.nan], [0]]), 2, 0, color_mode="relative")
        np.testing.assert_allclose(degenerate[1, 0], 1 + .2 * (np.asarray(chirp_plots.RELATIVE_CMAP(.5)[:3]) - 1))  # All-zero dispersion still shows hue.
        middle = chirp_plots.cell_colors([[[1]]], np.array([[2.0]]), np.array([[1.0]]), 2, 2, color_mode="relative")
        np.testing.assert_allclose(middle[0, 0], 1 + .6 * (np.asarray(chirp_plots.RELATIVE_CMAP(.5)[:3]) - 1))  # Half dispersion gives 60% color strength.
        unsigned = chirp_plots.cell_colors([[[1], [1]]], np.array([[3., -3.]]), np.ones((1, 2)), 2, 1, "difference")
        signed   = chirp_plots.cell_colors([[[1], [1]]], np.array([[3., -3.]]), np.ones((1, 2)), 2, 1, "difference signed")
        np.testing.assert_allclose(unsigned[0, 0], unsigned[0, 1])
        np.testing.assert_allclose(signed[0, 1], plt.get_cmap("RdYlGn")(.375)[:3])  # DOWN makes +50% deviation negative.

    def test_direction_interfaces_follow_opposite_direction_edges(self):
        amplitudes = characterization.bin_limits([.5, 1])
        directions = [[1, None, -1], [-1, 1, -1]]
        segments   = chirp_plots.direction_interfaces(directions, amplitudes)
        self.assertEqual(len(segments), 4)
        np.testing.assert_allclose(segments[0], [[2, 2], [0, 1]])  # Gap is interpolated for display.
        np.testing.assert_allclose(segments[1], [[1, 1], [1, 2]])
        np.testing.assert_allclose(segments[2], [[2, 2], [1, 2]])
        np.testing.assert_allclose(segments[3], [[0, 1], [1, 1]])
        self.assertIsNone(directions[0][1])  # Stored directions stay undefined.
        amplitudes = characterization.bin_limits([.5, 1, 1.5])
        gap        = [[-1, None, 1], [None, None, None], [-1, None, 1]]
        lines      = chirp_plots.joined_interfaces(chirp_plots.direction_interfaces(gap, amplitudes))
        self.assertEqual(len(lines), 1)
        self.assertEqual(set(lines[0][1]), {0, 1, 2, 3})  # Boundary crosses the empty middle row.
        straight = chirp_plots.division_lines(gap, amplitudes)
        self.assertEqual(len(straight), 1)
        np.testing.assert_allclose(straight[0], [[1, 1], [0, 3]])  # One straight cut through the undefined region.
        cut = chirp_plots.division_lines([[-1, 1, 1], [None, None, None], [-1, -1, 1]], amplitudes)
        self.assertEqual(len(cut), 1)
        np.testing.assert_allclose(cut[0], [[1, 1, 2, 2], [0, 1, 2, 3]])  # Linear interpolation replaces the detour.

    def test_matrix_figure_has_equal_slope_cells_log_ticks_and_survives_an_all_undefined_matrix(self):
        amplitudes = characterization.bin_limits([.5, 1, 1.5])
        slopes     = characterization.bin_limits([1, 10], mirrored=True, logarithmic=True)
        empty      = [[None, None, None, None] for _ in range(3)]
        nan_grid   = np.full((3, 4), np.nan)
        no_dirs    = [[None, None, None, None] for _ in range(3)]
        fig, ax    = chirp_plots.plot_width_matrices(empty, nan_grid, nan_grid, .03, no_dirs, amplitudes, slopes)
        self.assertEqual(len(fig.axes), 3)  # Hue and whiteness colorbars are always present.
        mesh = ax.collections[0].get_coordinates()  # Corner grid.
        np.testing.assert_allclose(mesh[0, :, 0], np.arange(5.0))                                      # Equal-width slope cells.
        np.testing.assert_allclose(mesh[:, 0, 1], np.arange(4.0))                                    # All rows have equal height.
        np.testing.assert_allclose(ax.collections[0].get_edgecolor()[0][:3], matplotlib.colors.to_rgb("gray"), atol=1e-3)  # Thin gray cell borders.
        plt.close(fig)
        matrix     = [[None, [1], [1], [1]] for _ in range(3)]
        medians    = np.full((3, 4), 2.0)
        medians[0, 1:] = [1, 1.5, 2.5]
        sigma      = np.full((3, 4), 1.0)
        sigma[0, 1:] = [0, 1, 2]
        directions = [[None, 1, 1, 1], [-1, -1, 1, -1], [1, -1, -1, -1]]
        fig, ax    = chirp_plots.plot_width_matrices(matrix, medians, sigma, .0319, directions, amplitudes, slopes)
        self.assertEqual(ax.get_title(loc="left"), "cell-normalized")
        self.assertEqual(ax.get_title(), "")
        self.assertEqual([label.get_text() for label in ax.get_yticklabels()], ["0.0", "0.5", "1.0"])
        self.assertEqual(ax.yaxis.label.get_fontfamily(), ["serif"])
        self.assertEqual(ax.get_aspect(), 1)  # Square cells, including overflow rows.
        self.assertEqual(fig._suptitle.get_text(), "Median width: 31.9 mV")
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Median difference (%)")
        self.assertEqual(fig.axes[2].texts[0].get_text(), r"Intensity: $100 \times \sigma / \sigma_{\max}$")
        reference = np.asarray(plt.get_cmap("RdYlGn")(0.0)[:3])
        np.testing.assert_allclose(fig.axes[2].collections[-1].cmap(0.0)[:3], 1 + .2 * (reference - 1))
        interfaces = [line for line in ax.get_lines() if line.get_color() == "black"]
        self.assertEqual(len(interfaces), 1)                                   # Horizontal ends and an isolated vertical edge are removed.
        np.testing.assert_allclose(interfaces[0].get_data(), ([2, 2, 3, 3], [1, 2, 2, 1]))
        self.assertTrue(all(line.get_linestyle() == "--" for line in interfaces))
        fig.canvas.draw()
        for bar, color in zip(fig.axes[1:], ["white", "black"]):
            np.testing.assert_allclose([bar.get_position().y0, bar.get_position().y1], [ax.get_position().y0, ax.get_position().y1])
            self.assertEqual(bar.texts[0].get_color(), color)
        self.assertEqual([label.get_text() for label in fig.axes[2].get_yticklabels()], ["0%", "20%", "40%", "60%", "80%", "100%"])
        for label in fig.axes[2].get_yticklabels():
            self.assertLessEqual(label.get_window_extent(fig.canvas.get_renderer()).x1, fig.bbox.x1)  # Labels must be inside the canvas, not merely enabled.
        np.testing.assert_allclose(ax.get_ylim(), [0, 3])
        corners = ax.transData.transform([[0, 0], [1, 1]])
        self.assertAlmostEqual(*(corners[1] - corners[0]))  # Equal on-screen width and height.
        ticks = {position: label.get_text() for position, label in zip(ax.get_xticks(), ax.get_xticklabels())}
        self.assertEqual(ticks, {2.0: "0"})  # No decades lie between this grid's finite positive limits.
        plt.close(fig)
        fig, ax = chirp_plots.plot_width_matrices(matrix, medians, sigma, .0319, directions, amplitudes, slopes, color_mode="relative")
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Relative median")
        np.testing.assert_allclose(fig.axes[1].get_ylim(), [0, 200])
        plt.close(fig)

    def test_slope_ticks_label_the_zero_edge_and_decades_on_equal_cells(self):
        limits = characterization.bin_limits([1, 10, 100], mirrored=True, logarithmic=True)
        positions, labels = chirp_plots.slope_ticks(limits)
        self.assertEqual(labels, ["-10", "0", "10"])
        np.testing.assert_allclose(positions, [1.5, 3, 4.5])  # Zero on the shared edge; decades log-interpolated inside their cells.
        limits             = characterization.bin_limits([2, 20, 200], mirrored=True, logarithmic=True)
        positions, labels = chirp_plots.slope_ticks(limits)
        self.assertEqual(labels, ["-10", "0", "10"])
        up = 4 + (1 - np.log10(np.sqrt(2 * 20))) / (np.log10(np.sqrt(20 * 200)) - np.log10(np.sqrt(2 * 20)))  # 10 inside [sqrt(40), sqrt(4000)).
        np.testing.assert_allclose(positions, [3 - (up - 3), 3, up])
        slopes = characterization.bin_limits(np.logspace(-1, 3, 20), mirrored=True, logarithmic=True)
        minor  = chirp_plots.slope_minor_ticks(slopes)
        for value in (-.2, .2, -.5, .5):
            self.assertTrue(np.any(np.isclose(minor, chirp_plots.slope_position(slopes, value))))
        for value in (-.1, .1):  # Below the first midpoint there is no logarithmic position.
            self.assertFalse(np.any(np.isclose(minor, chirp_plots.slope_position(slopes, value))))
