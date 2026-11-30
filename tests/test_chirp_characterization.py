import contextlib
import io
import pathlib
import pickle
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from adc.definitions import test_adc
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
                self.assertEqual(adc.eb_txs_s, [])
                self.assertEqual(adc.comps.noise.outs_V, [])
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

    def test_mixed_cells_are_empty_and_excluded_from_baseline_and_global_count(self):
        records   = [(.1, 2, 1, 1)] * 9 + [(.7, 2, 3, -1), (1.2, 2, 100, 1), (1.2, 2, 100, -1)]
        cells     = characterization.group_records(records, characterization.bin_limits([.4, .8, 1.2]), characterization.bin_limits([1, 10], mirrored=True, logarithmic=True))
        baseline  = characterization.median_width(cells)
        edges     = characterization.bin_limits([.25, .5, 1], mirrored=True, logarithmic=True)
        counts, widths, directions = characterization.width_histograms(cells, baseline, edges)
        C1        = characterization.normalize_histograms(counts, globally=True)
        W1        = characterization.normalize_histograms(counts)
        self.assertEqual(cells[2][2], [])
        self.assertEqual(baseline, 2)
        self.assertIsNone(counts[2][2])
        self.assertIsNone(C1[2][2])
        self.assertIsNone(W1[2][2])
        self.assertEqual(counts[0][2][1], 9)  # Deviation -0.5 falls in the [-0.707, -0.354) bin.
        self.assertEqual(counts[1][2][4], 1)  # Deviation +0.5 falls in the [0.354, 0.707) bin.
        self.assertAlmostEqual(C1[0][2].sum(), .9)
        self.assertAlmostEqual(C1[1][2].sum(), .1)
        self.assertEqual(W1[0][2].sum(), 1)
        self.assertEqual(W1[1][2].sum(), 1)
        self.assertEqual(directions[1][2], -1)  # Recorded direction, despite positive input slope.
        np.testing.assert_array_equal(widths[1][2], -baseline * (edges + 1))

    def test_deviation_overflow_is_counted_and_uncomputable_cells_stay_empty(self):
        cells = [[[(.5, 2, 1, 1), (.5, 2, 9, 1)]]]
        edges = characterization.bin_limits([.1, .2], mirrored=True, logarithmic=True)
        counts, _, _ = characterization.width_histograms(cells, 5, edges)
        self.assertEqual(counts[0][0][0], 1)
        self.assertEqual(counts[0][0][-1], 1)
        self.assertIsNone(characterization.median_width([[[]]]))
        for baseline in (None, 0):
            counts, widths, directions = characterization.width_histograms(cells, baseline, edges)
            self.assertEqual(counts, [[None]])
            self.assertEqual(widths, [[None]])
            self.assertEqual(directions, [[None]])
            self.assertEqual(characterization.normalize_histograms(counts, globally=True), [[None]])

    def test_step_script_saves_only_input_and_events_before_building_matrices(self):
        path      = pathlib.Path(__file__).resolve().parents[1] / "step_by_step.py"
        cells     = path.read_text().split("#In[]:")
        namespace = {"__file__": str(path)}
        exec("\n".join(line for line in cells[1].splitlines() if not line.lstrip().startswith("%")), namespace)
        exec(cells[2], namespace)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            namespace.update(RUNS_N=2, AMPLITUDE_LOW_V=.4, AMPLITUDE_HIGH_V=.6, SLOPES_V_s=[1000, 2000], CROSSINGS_FILE=pathlib.Path(directory) / "crossings.pkl", CHARACTERIZATION_FILE=pathlib.Path(directory) / "widths.pkl")
            with contextlib.redirect_stdout(io.StringIO()):
                for cell in cells[3:]:
                    exec("\n".join(line for line in cell.splitlines() if not line.lstrip().startswith("%")), namespace)  # Skip IPython magics.
            self.assertNotIn("saved_runs", namespace)
            figures = [plt.figure(number) for number in plt.get_fignums()]  # Last-run trace figure plus the WC/WW figure.
            plt.close("all")
            self.assertEqual(len(figures), 2)
            trace_labels = [line.get_label() for axis in figures[0].axes for line in axis.get_lines()]
            self.assertIn("zoh.data", trace_labels)
            matrix_titles = [axis.get_title() for axis in figures[1].axes if axis.get_title()]  # Exclude the colorbar axis.
            self.assertEqual(matrix_titles, ["WW — cell normalization"])
            with namespace["CROSSINGS_FILE"].open("rb") as stream: saved = pickle.load(stream)
            self.assertEqual(set(saved), {"input_signal", "crossing_runs"})
            self.assertEqual(len(saved["crossing_runs"]), 2)
            for crossings in saved["crossing_runs"]:
                self.assertIsInstance(crossings, timeseries.Timeseries)
                self.assertTrue(np.all(np.isin(crossings.data, [-1, 1])))
                self.assertTrue(np.all(np.diff(crossings.time) > 0))
            self.assertNotEqual(saved["crossing_runs"][0].params["noise_seed"], saved["crossing_runs"][1].params["noise_seed"])
            with namespace["CHARACTERIZATION_FILE"].open("rb") as stream: matrices = pickle.load(stream)
            self.assertAlmostEqual(sum(cell.sum() for row in matrices["C1"] for cell in row if cell is not None), 1)
            for row in matrices["W1"]:
                for cell in row:
                    if cell is not None: self.assertAlmostEqual(cell.sum(), 1)


class ChirpPlotTests(unittest.TestCase):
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
        np.testing.assert_allclose(shades[0, 1], [1, 1, 1])                                              # Zero dispersion stays white.
        np.testing.assert_allclose(shades[1, 0], [1, 1, 1])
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
        np.testing.assert_allclose(degenerate[1, 0], [1, 1, 1])                                          # Zero dispersion stays white.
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
        self.assertEqual(ax.get_title(), "WW — cell normalization")
        self.assertEqual(ax.get_aspect(), 1)  # Square cells, including overflow rows.
        self.assertEqual(fig._suptitle.get_text(), "Median width: 31.9 mV")
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Median difference (%)")
        self.assertEqual(fig.axes[2].texts[0].get_text(), "Intensity: 100 × σ / σ_max")
        interfaces = [line for line in ax.get_lines() if line.get_color() == "black"]
        self.assertEqual(len(interfaces), 2)                                   # Joined boundary polylines.
        np.testing.assert_allclose(interfaces[0].get_data(), ([1, 2, 2, 3, 3, 4], [1, 1, 2, 2, 1, 1]))
        np.testing.assert_allclose(interfaces[1].get_data(), ([0, 1, 1], [2, 2, 3]))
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
        self.assertEqual(fig.axes[1].texts[0].get_text(), "Relative median (%)")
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
