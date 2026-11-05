import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE, Source_V
from adc.fixed_rate import FR_ADC, FRDesignParameters
from adc.definitions.mock_dac_adc import make_adc as make_dac
from adc.definitions.mock_fr_adc import make_adc as make_fr
from adc.definitions.mock_offinj_adc import make_adc as make_offinj
from adc.power import PowerParameters, crop_power_trace
from figures.format import paper
from model.matrices import CharacterizationBundle, _interpolate_supported, _path_energy, _simulate, _time_in_cells, _width_histogram, characterize_adc, compute_D1, uniform_axis, separate_characterization_matrices, validate_characterization_budget
from model.matrix_io import get_characterizations
from model.matrix_plots import MISSING_COLOR, WIDTH_CMAP, plot_matrices, width_colors
from tools.timeseries import Timeseries


V = np.array([0.3, 0.5, 0.7])
DV = np.array([-20.0, 0.0, 20.0])
POWER = PowerParameters(idle_power_W=(1e-6, 3e-6), crossing_energy_J=1e-9)


def ideal_adc(kind=RES_GEN_TYPE.DAC_BASED_RES, noise=0.0, discharge=0.0, tau=np.inf):
    dp = DesignParameters(res_gen_type=kind, lsb_range_b=4, cmp_tau_s=0.0, loop_delay_s=1e-4, lvl_discharge_V_s=discharge, e_l_discharge_tau_s=tau, max_noise_V=noise, noise_thermal_tau_s=1e-4)
    return LC_ADC("ideal", dp, verbose=False, power_parameters=POWER)


def characterize(adc=None, **kwargs):
    options = dict(settling_time_s=0.0005, dc_max_duration_s=0.002, width_bins_n=65)
    options.update(kwargs)
    return characterize_adc(ideal_adc() if adc is None else adc, V, DV, 10_000.0, 2, [0.2, 0.8], **options)


class MatrixTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_progress_updates_one_line_and_counts_failed_runs(self):
        output = StringIO()
        with redirect_stdout(output):
            characterize(progress=True, max_samples_per_run=2)
        self.assertEqual(output.getvalue().count("\n"), 1)
        self.assertIn("100.00%", output.getvalue())
        updates = []
        characterize(progress=lambda completed, total, label: updates.append((completed, total, label)), max_samples_per_run=2)
        self.assertEqual(updates[0][0], 0)
        self.assertEqual(updates[-1][:2], (10, 10))

    def test_characterization_budget_detects_missing_slow_ramps_before_any_run(self):
        with self.assertRaisesRegex(ValueError, r"800,501.*250,000"):
            validate_characterization_budget([-.5, 0, .5], 500_000, [.1, .9], .001, .08, 250_000)
        self.assertEqual(validate_characterization_budget([-.5, 0, .5], 500_000, [.1, .9], .001, .08, 1_000_000), 800_501)
        with patch("model.matrices._simulate") as simulate:
            with self.assertRaisesRegex(ValueError, "MAX_CHARACTERIZATION_SAMPLES_PER_RUN"):
                get_characterizations(make_dac(), V, V, [-.5, 0, .5], 500_000, 1, [.1, .9], V, max_samples_per_run=250_000, characterize=True)
        simulate.assert_not_called()

    def test_partial_characterization_with_failed_runs_is_not_cached(self):
        adc = ideal_adc()
        partial = characterize(max_samples_per_run=2)
        self.assertGreater(partial.settings["failed_runs"], 0)
        with tempfile.TemporaryDirectory() as directory, patch.object(adc, "characterize", return_value=partial):
            with self.assertRaisesRegex(RuntimeError, "refusing a partial comparison cache"):
                get_characterizations(adc, V, V, DV, 10000, 1, [.2,.8], V, cache_dir=directory, characterize=True, progress=False)
            self.assertFalse(list(Path(directory).glob("*.pkl")))

    def test_driver_keeps_one_summary_line_per_adc_including_cache(self):
        import run_characterization as driver
        with tempfile.TemporaryDirectory() as directory:
            with patch.multiple(driver, AMPLITUDE_BINS_V=V, POWER_AMPLITUDE_BINS_V=np.array([0.35, 0.65]), DERIVATIVE_BINS_V_S=DV, DC_VALUES_V=V, FULL_SCALE_V=[0.2, 0.8], RUNS_N=1, SIMULATION_FREQUENCY_HZ=10000, DC_MAX_DURATION_S=0.001, PLOT_RESULTS=False, PROGRESS=True, SAVE_RESULTS=True, FORCE_RECOMPUTE=False, OUTPUT_DIR=Path(directory)):
                for cached in [False, True]:
                    output = StringIO()
                    with redirect_stdout(output):
                        bundles = driver.run_characterizations()
                    lines = output.getvalue().splitlines(keepends=True)
                    self.assertEqual(output.getvalue().count("\n"), 4)
                    summaries = [line for line in lines if line.endswith("\n")]
                    self.assertEqual(len(bundles), 4)
                    for line, percent in zip(summaries, [25, 50, 75, 100]):
                        self.assertIn(f"overall {percent:6.2f}%", line)
                        self.assertIn(f"shared W1/P1 {'cached' if cached else 'done'}", line)
                    for results in bundles.values():
                        self.assertIsNone(results["width"].P)
                        self.assertIsNone(results["power"].W)
                        self.assertEqual(results["width"].W.shape[:2], (3, 3))
                        self.assertEqual(results["power"].P.shape, (2, 3))
                        np.testing.assert_array_equal(results["power"].amplitude_bins_V, [0.35, 0.65])
                        np.testing.assert_array_equal(results["power"].derivative_bins_V_s, results["width"].derivative_bins_V_s)
                self.assertEqual(len(list(Path(directory).glob("*.pkl"))), 4)
                with patch.object(driver, "WIDTH_BINS_N", driver.WIDTH_BINS_N + 2):
                    output = StringIO()
                    with redirect_stdout(output):
                        driver.run_characterizations()
                    self.assertEqual(output.getvalue().count("shared W1/P1 done"), 4)
                with patch.object(driver, "POWER_AMPLITUDE_BINS_V", V):
                    output = StringIO()
                    with redirect_stdout(output):
                        driver.run_characterizations()
                    self.assertEqual(output.getvalue().count("shared W1/P1 done"), 4)

    def test_width_amplitude_grid_does_not_change_power_postprocessing(self):
        import run_characterization as driver
        with tempfile.TemporaryDirectory() as directory:
            with patch.multiple(driver, ADC_FACTORIES=[make_fr], AMPLITUDE_BINS_V=V, POWER_AMPLITUDE_BINS_V=np.array([0.35, 0.65]), DERIVATIVE_BINS_V_S=DV, DC_VALUES_V=V, FULL_SCALE_V=[0.2, 0.8], RUNS_N=1, SIMULATION_FREQUENCY_HZ=10000, DC_MAX_DURATION_S=0.001, PLOT_RESULTS=False, PROGRESS=False, SAVE_RESULTS=True, FORCE_RECOMPUTE=False, OUTPUT_DIR=Path(directory)):
                with redirect_stdout(StringIO()):
                    first = driver.run_characterizations()["mock_fr_adc"]
                output = StringIO()
                with patch.object(driver, "AMPLITUDE_BINS_V", np.linspace(0.3, 0.7, 5)), redirect_stdout(output):
                    results = driver.run_characterizations()["mock_fr_adc"]
                self.assertIn("shared W1/P1 done", output.getvalue())
                self.assertEqual(results["width"].W.shape[:2], (5, 3))
                self.assertEqual(results["power"].P.shape, (2, 3))
                np.testing.assert_array_equal(first["power"].P, results["power"].P)
                np.testing.assert_array_equal(first["power"].power_histogram, results["power"].power_histogram)

    def test_driver_shows_and_can_stop_after_first_adc_before_starting_next(self):
        import run_characterization as driver
        first, second = Mock(wraps=make_dac), Mock(wraps=make_fr)
        with tempfile.TemporaryDirectory() as directory:
            def stop_at_plot(*, block):
                self.assertTrue(block)
                first.assert_called_once()
                second.assert_not_called()
                self.assertEqual(len(list(Path(directory).glob("*.pkl"))), 1)
                raise KeyboardInterrupt

            with patch.multiple(driver, ADC_FACTORIES=[first, second], AMPLITUDE_BINS_V=V, POWER_AMPLITUDE_BINS_V=np.array([0.35, 0.65]), DERIVATIVE_BINS_V_S=DV, DC_VALUES_V=V, FULL_SCALE_V=[0.2, 0.8], RUNS_N=1, SIMULATION_FREQUENCY_HZ=10000, DC_MAX_DURATION_S=0.001, PLOT_RESULTS=True, PROGRESS=False, SAVE_RESULTS=True, FORCE_RECOMPUTE=False, OUTPUT_DIR=Path(directory)):
                with patch.object(driver, "plot_matrices") as plot, patch.object(driver.plt, "show", side_effect=stop_at_plot) as show, redirect_stdout(StringIO()):
                    with self.assertRaises(KeyboardInterrupt):
                        driver.run_characterizations()
                    plot.assert_called_once()
                    show.assert_called_once_with(block=True)

    def test_independent_width_power_grids_plot_without_resampling(self):
        adc = ideal_adc()
        options = dict(settling_time_s=0, dc_max_duration_s=0.001)
        combined = adc.characterize(V, DV, 10000, 1, [0.2, 0.8], power_amplitude_bins_V=[0.35, 0.65], **options)
        width, power = separate_characterization_matrices(combined)
        fig, axes = plot_matrices(width, power)
        fig.canvas.draw()
        self.assertEqual(axes[0].images[0].get_array().shape[:2], (3, 3))
        mesh = axes[1].collections[0]
        self.assertEqual(mesh.get_coordinates().shape, (4, 3, 2))
        np.testing.assert_allclose(mesh.get_array().reshape(3, 2), power.P.T * 1e6)
        np.testing.assert_allclose(axes[0].get_xlim(), axes[1].get_xlim())
        np.testing.assert_allclose(axes[0].get_ylim(), axes[1].get_ylim())
        fig, axes = plot_matrices(combined)
        fig.canvas.draw()
        np.testing.assert_allclose(axes[1].collections[0].get_array().reshape(3, 2), power.P.T * 1e6)

    def test_width_and_power_share_every_simulation_with_different_bin_grids(self):
        import model.matrices as matrices
        adc = ideal_adc(noise=.001)
        power_V = np.array([.35, .65])
        with patch.object(matrices, "_simulate", wraps=_simulate) as simulate:
            combined = adc.characterize(V, DV, 10000, 2, [.2, .8], dc_values_V=V, power_amplitude_bins_V=power_V, settling_time_s=.001, dc_max_duration_s=.001)
        expected = (2 + len(np.unique(np.concatenate((V, power_V))))) * 2
        self.assertEqual(simulate.call_count, expected)  # NOT separate W and P runs.
        self.assertTrue(all(call.kwargs["return_power"] for call in simulate.call_args_list))
        width, power = separate_characterization_matrices(combined)
        self.assertEqual(width.W.shape[:2], (3, 3))
        self.assertEqual(power.power_histogram.shape[:2], (2, 3))
        self.assertEqual(width.settings["noise_seeds"], power.settings["noise_seeds"])
        self.assertTrue(np.shares_memory(width.W, combined.W))
        self.assertTrue(np.shares_memory(power.power_histogram, combined.power_histogram))

    def test_get_characterizations_calls_shared_simulator_once_and_caches_both(self):
        adc = ideal_adc()
        with tempfile.TemporaryDirectory() as directory:
            options = dict(cache_dir=directory, characterize=True, settling_time_s=.001, dc_max_duration_s=.001, progress=False)
            with patch.object(adc, "characterize", wraps=adc.characterize) as shared, patch.object(adc, "characterize_widths", side_effect=AssertionError("No separate width simulation")), patch.object(adc, "characterize_power", side_effect=AssertionError("No separate power simulation")):
                output = StringIO()
                with patch("model.matrix_io.perf_counter", side_effect=[0,90]), redirect_stdout(output):
                    width, power = get_characterizations(adc, V, [.35, .65], DV, 10000, 1, [.2, .8], V, **options)
                self.assertIn("characterization completed in 1.5 min", output.getvalue())
                shared.assert_called_once()
                self.assertEqual(len(list(Path(directory).glob("*.pkl"))), 1)
                output = StringIO()
                with patch("model.matrix_io.perf_counter", side_effect=[1000,1006]), redirect_stdout(output):
                    cached_width, cached_power = get_characterizations(adc, V, [.35, .65], DV, 10000, 1, [.2, .8], V, **options)
                self.assertIn("cache load: 0.1 min", output.getvalue())
                shared.assert_called_once()
                np.testing.assert_array_equal(cached_width.W, width.W)
                np.testing.assert_array_equal(cached_power.power_histogram, power.power_histogram)

    def test_uniform_centers_only(self):
        np.testing.assert_array_equal(uniform_axis(V, "V"), V)
        for values in ([1], [0, 1, 3], [1, 0], [0, np.nan]):
            with self.assertRaises(ValueError):
                uniform_axis(values, "V")

    def test_interval_time_is_split_across_amplitude_bins(self):
        np.testing.assert_allclose(_time_in_cells(V, 0.2, 0.8, 3.0), [1, 1, 1])
        np.testing.assert_allclose(_time_in_cells(V, 0.8, 0.2, 3.0), [1, 1, 1])

    def test_width_histogram_counts_intervals_instead_of_elapsed_time(self):
        from model.matrices import interval_histogram
        widths, W, outside = interval_histogram([.3, .3], [0, 0], [1, 3], V, len(DV), [1, 2, 3])
        np.testing.assert_allclose(W[0, 0], [0.5, 0, 0.5])
        self.assertEqual(outside, 0)
        self.assertTrue(np.all(np.isnan(W[1, 0])))

    def test_dataset_pools_recording_durations(self):
        a = Timeseries("a", time=[0, 1], data=[0.3, 0.3])
        b = Timeseries("b", time=[0, 3], data=[0.7, 0.7])
        dataset = compute_D1([a, b], V, DV)
        self.assertAlmostEqual(dataset.D1[0, 1], 0.25)
        self.assertAlmostEqual(dataset.D1[2, 1], 0.75)
        self.assertAlmostEqual(dataset.D1.sum(), 1)

    def test_dataset_reports_out_of_domain_time(self):
        signal = Timeseries("outside", time=[0, 1, 2], data=[1, 1, 1])
        dataset = compute_D1(signal, V, DV)
        self.assertEqual(dataset.coverage, 0)
        self.assertEqual(dataset.D1.sum(), 0)
        self.assertTrue(any("outside" in line for line in dataset.report))

    def test_idle_energy_integrates_amplitude_dependence(self):
        power = PowerParameters(idle_amplitudes_V=(0, 0.5, 1), idle_power_W=(0, 4, 0))
        time, energy = _path_energy(V, 0.2, 0.8, 3, power)
        np.testing.assert_allclose(time, [1, 1, 1])
        np.testing.assert_allclose(energy, [2.4, 3.6, 2.4])

    def test_interpolation_does_not_extrapolate_or_bridge_failures(self):
        result = _interpolate_supported(np.array([0.2, 0.5, 0.8]), np.array([1.0, np.nan, 3.0]), np.array([0.1, 0.2, 0.35, 0.65, 0.8, 0.9]))
        np.testing.assert_allclose(result, [np.nan, 1, np.nan, np.nan, 3, np.nan], equal_nan=True)

    def test_lc_bundle_normalization_dc_and_report(self):
        result = characterize()
        np.testing.assert_allclose(np.sum(result.W[result.width_valid], axis=1), 1)
        self.assertFalse(result.width_valid[:, 1].any())
        self.assertTrue(result.power_valid.all())
        np.testing.assert_allclose(result.P[:, 1], POWER.idle(V))
        self.assertTrue(any("target >=2" in line for line in result.report))
        self.assertTrue(any("DC width is undefined" in line for line in result.report))
        self.assertFalse(any("edges" in key for key in result.__dict__))
        self.assertFalse(any("edges" in key for key in result.settings))

    def test_dc_power_measures_target_amplitudes_even_with_off_grid_DC_values(self):
        result = characterize(dc_values_V=[0.2, 0.8])
        np.testing.assert_allclose(result.P[:, 1], POWER.idle(V))
        np.testing.assert_allclose(result.power_histogram[:, 1].sum(axis=1), 1)
        np.testing.assert_allclose(result.settings["power_dc_values_V"], [.2, .3, .5, .7, .8])

    def test_power_integrates_native_trace_including_boundary_pulses(self):
        adc = ideal_adc(RES_GEN_TYPE.OFFSET_INJ)
        result = characterize(adc)
        seed = result.settings["noise_seeds"][0]
        end, events, _, trace = _simulate(adc, 0.8, -20, 0.0305, 10000, 0.0005, seed, False, 10000, return_power=True)
        dwell = _time_in_cells(V, 0.8, 0.2, end - 0.0005)
        time, power = crop_power_trace(trace.time_s, trace.power_W, .0005, end)
        expected = np.sum(np.diff(time) * power[:-1])
        self.assertAlmostEqual(float(np.sum(result.P[:, 0] * dwell)), expected, places=14)
        np.testing.assert_allclose(result.power_histogram[result.power_valid].sum(axis=1), 1)
        # The histogram and native trace differ only by finite power-bin resolution.
        histogram_mean = np.sum(result.power_histogram * result.power_bins_W, axis=2)
        np.testing.assert_allclose(histogram_mean, result.P, atol=np.diff(result.power_bins_W)[0] / 2)

    def test_narrower_full_scale_limits_characterized_domain(self):
        # Keep endpoints strictly inside the central bin; exact boundary events
        # legitimately belong to the adjacent bin under endpoint assignment.
        bundle = ideal_adc().characterize_widths(V, DV, 10000, 1, [0.41, 0.59], dc_values_V=[0.41, 0.59], settling_time_s=0, dc_max_duration_s=0.001)
        self.assertFalse(bundle.width_valid[[0, 2]].any())
        self.assertTrue(bundle.width_valid[1, [0, 2]].all())

    def test_dc_values_are_independent_of_ramp_full_scale(self):
        bundle = ideal_adc().characterize_power(V, DV, 10000, 1, [0.4, 0.6], settling_time_s=0, dc_max_duration_s=0.001)
        np.testing.assert_allclose(bundle.P[:, 1], POWER.idle(V))

    def test_direct_simulations_converge_with_numerical_frequency(self):
        adc = ideal_adc(RES_GEN_TYPE.OFFSET_INJ, discharge=0.4)
        results = []
        for fs in [10000, 20000]:
            end, events, _ = _simulate(adc, 0.2, 20, 0.03, fs, 0, 1, False, 10000)
            results.append(20 * np.mean(np.diff(events)))
        np.testing.assert_allclose(results[0], results[1], rtol=0.03)

    def test_independent_reproducible_noise_and_no_adc_mutation(self):
        adc = ideal_adc(noise=0.003)
        first = characterize(adc)
        second = characterize(adc)
        np.testing.assert_allclose(first.W, second.W, equal_nan=True)
        seeds = first.settings["noise_seeds"]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertEqual(adc.dp.noise_seed, 0)
        self.assertEqual(len(adc.eb_txs_s), 0)
        spread = np.nanmax(np.count_nonzero(np.nan_to_num(first.W), axis=2))
        self.assertGreater(spread, 1)

    def test_cancellation_local_laws_and_interpolation(self):
        offset = characterize(ideal_adc(RES_GEN_TYPE.OFFSET_INJ, discharge=0.4), dc_values_V=[0.2, 0.8])
        np.testing.assert_allclose(offset.cancellation_slope_V_s, -0.4)
        sh = characterize(ideal_adc(RES_GEN_TYPE.RETURN_TO_VM, tau=0.5), dc_values_V=[0.2, 0.8])
        np.testing.assert_allclose(sh.cancellation_slope_V_s, -V / 0.5)

    def test_cancelled_offset_ramp_has_no_crossings(self):
        adc = ideal_adc(RES_GEN_TYPE.OFFSET_INJ, discharge=0.4)
        end, events, _ = _simulate(adc, 0.5, -0.4, 0.02, 10_000, 0, 1, False, 10000)
        self.assertEqual(len(events), 0)

    def test_dc_attempt_stops_after_two_real_events(self):
        adc = ideal_adc(RES_GEN_TYPE.OFFSET_INJ, discharge=4)
        end, events, _ = _simulate(adc, 0.5, 0, 0.2, 10_000, 0.001, 1, True, 10000)
        self.assertGreaterEqual(len(events), 2)
        self.assertLess(end, 0.2)

    def test_leakage_is_voltage_per_second_not_per_step(self):
        levels = []
        for frequency in [100, 1000]:
            adc = ideal_adc(RES_GEN_TYPE.OFFSET_INJ, discharge=0.2)
            adc.load_input_signal(Timeseries("dc", time=[0, 0.1], data=[0.5, 0.5], f_Hz=frequency))
            adc.comps.Vin = Source_V([0, 0.1], [0.5, 0.5])
            initial = adc.lvl_V
            for t in np.linspace(0, 0.1, int(frequency * 0.1) + 1):
                adc.residue_generation(t, 0, 0)
            levels.append(adc.lvl_V)
            self.assertAlmostEqual(initial - adc.lvl_V, 0.02, places=12)
        np.testing.assert_allclose(levels[0], levels[1], atol=1e-12)

    def test_resource_limit_becomes_report_not_fake_width(self):
        result = characterize(max_samples_per_run=2)
        self.assertFalse(result.width_valid.any())
        self.assertFalse(result.power_valid.any())
        self.assertTrue(any("max_samples_per_run" in line for line in result.report))

    def test_restricted_width_support_invalidates_instead_of_truncating(self):
        result = characterize(width_bins_V=[0.001, 0.002, 0.003])
        self.assertFalse(result.width_valid.any())
        self.assertTrue(any("outside the requested width bins" in line for line in result.report))

    def test_width_only_and_power_only_model_functions(self):
        adc = ideal_adc()
        options = dict(settling_time_s=0, dc_max_duration_s=0.001)
        width = adc.characterize_widths(V, DV, 10000, 1, [0.2, 0.8], **options)
        power = adc.characterize_power(V, DV, 10000, 1, [0.2, 0.8], **options)
        self.assertIsNone(width.P)
        self.assertIsNone(power.W)
        self.assertEqual(power.P.ndim, 2)

    def test_fixed_rate_quantizer_width_and_conversion_clock(self):
        power = PowerParameters(idle_power_W=(1e-6, 3e-6), conversion_energy_J=2e-9)
        adc = FR_ADC(design_parameters=FRDesignParameters(lsb_range_b=4, sampling_frequency_Hz=1000), power_parameters=power)
        result = characterize(adc)
        self.assertTrue(result.width_valid.all())
        mean = np.sum(result.W * result.width_bins_V, axis=2)
        np.testing.assert_allclose(mean, adc.dp.lsb_V, rtol=1e-5)
        self.assertTrue(np.all(np.isnan(result.cancellation_slope_V_s)))
        np.testing.assert_allclose(result.P[:, 1], power.idle(V) + 2e-6)
        # Native idle power is left-held at numerical steps; ramps now retain
        # actual conversion-clock phase rather than replacing it by an average.
        np.testing.assert_allclose(result.P, np.repeat((power.idle(V) + 2e-6)[:, None], len(DV), axis=1), atol=2.1e-9)
        np.testing.assert_allclose(result.power_histogram.sum(axis=2), 1)
        adc.load_input_signal(Timeseries("ramp", time=[0, 0.01], data=[0.2, 0.8], f_Hz=10000))
        adc.run(fs_Hz=10000)
        np.testing.assert_allclose(np.diff(adc.sample_times_s), 0.001)

    def test_roundtrip_no_edges(self):
        bundle = characterize()
        with tempfile.TemporaryDirectory() as directory:
            path = bundle.save(Path(directory) / "bundle.pkl")
            loaded = CharacterizationBundle.load(path)
        np.testing.assert_allclose(loaded.W, bundle.W, equal_nan=True)
        self.assertEqual(loaded.report, bundle.report)

    def test_mock_dac_tracks_both_200_volts_per_second_ramps(self):
        import run_characterization as driver
        result = make_dac().characterize(driver.AMPLITUDE_BINS_V, [-200, 200], driver.SIMULATION_FREQUENCY_HZ, 1, driver.FULL_SCALE_V, dc_values_V=[0.1, 0.9], dc_max_duration_s=0.001)
        self.assertTrue(result.width_valid.all())
        self.assertTrue(result.power_valid.all())
        self.assertFalse(any("resolution warning" in line for line in result.report))
        mean = np.sum(result.W * result.width_bins_V, axis=2)
        np.testing.assert_allclose(np.mean(mean), make_dac().dp.lsb_V, rtol=0.05)

    def test_mock_fr_has_comparable_peak_dnl_and_visible_width_variation(self):
        import run_characterization as driver
        adc = make_fr()
        dnl = np.diff(adc.transition_voltages_V) / adc.dp.lsb_V - 1
        dac_dnl = make_dac().comps.dac.dnl_LSB
        self.assertAlmostEqual(np.max(np.abs(dnl)), np.max(np.abs(dac_dnl)), delta=0.01)
        result = adc.characterize(driver.AMPLITUDE_BINS_V, [-200, 200], driver.SIMULATION_FREQUENCY_HZ, 1, driver.FULL_SCALE_V, dc_max_duration_s=0.001)
        colors, stats = width_colors(result, driver.W1_DEVIATION_REFERENCE_V, driver.W1_DISPERSION_REFERENCE_V)
        self.assertGreater(np.ptp(stats["mean_V"]), 0.05 * adc.dp.lsb_V)
        self.assertGreater(np.ptp(colors[:, 0, 0]), 0.1)
        np.testing.assert_allclose(result.W[:, 0], result.W[:, 1])

    def test_endpoint_sampling_does_not_fill_bins_without_crossing_observations(self):
        import run_characterization as driver
        options = dict(dc_values_V=[0.1, 0.9], dc_max_duration_s=0.001)
        old = make_offinj().characterize_widths(driver.AMPLITUDE_BINS_V, [-200, 200], 50000, 1, [0.1, 0.9], **options)
        guarded = make_offinj().characterize_widths(driver.AMPLITUDE_BINS_V, [-200, 200], driver.SIMULATION_FREQUENCY_HZ, 1, driver.FULL_SCALE_V, **options)
        self.assertFalse(old.width_valid.all())
        # Widths exceed the V-bin spacing: a single endpoint vote cannot populate
        # every bin. Guard bands must not manufacture samples by overlap weighting.
        self.assertFalse(guarded.width_valid.all())
        self.assertTrue(guarded.width_valid.any())
        self.assertTrue(np.isnan(guarded.W[~guarded.width_valid]).all())
        np.testing.assert_allclose(guarded.W[guarded.width_valid].sum(axis=1), 1)

    def test_colors_and_two_panel_paper_plot(self):
        bundle = characterize()
        bundle.width_bins_V = np.array([0.01, 0.02, 0.03])
        bundle.W = np.full((3, 3, 3), np.nan)
        bundle.W[:, 0] = np.eye(3)
        bundle.W[:, 2] = np.array([[0.5, 0, 0.5], [0, 1, 0], [0, 0, 1]])
        colors, stats = width_colors(bundle)
        self.assertGreater(colors[0, 0, 2], colors[0, 0, 0])
        self.assertGreater(colors[2, 0, 0], colors[2, 0, 2])
        np.testing.assert_allclose(colors[0, 1], MISSING_COLOR)
        bundle.W[:] = [0, 1, 0]
        colors, stats = width_colors(bundle)
        np.testing.assert_allclose(colors[0, 0], WIDTH_CMAP(0.5)[:3])
        neutral = colors[0, 0].copy()
        bundle.W[0, 0] = [0.5, 0, 0.5]
        colors, _ = width_colors(bundle)
        self.assertTrue(np.all(colors[0, 0] > neutral))
        with patch("model.matrix_plots.plot_D1", side_effect=AssertionError("D1 must not be plotted")):
            fig, axes = plot_matrices(bundle, deviation_reference_V=0.004, dispersion_reference_V=0.02)
        fig.canvas.draw()
        self.assertEqual(axes.shape, (2,))
        self.assertEqual(len(fig.axes), 4)  # Two matrices and their colorbars only.
        self.assertTrue(axes[0].get_title().startswith("W1:"))
        self.assertEqual(axes[1].get_title(), "P1: average power")
        self.assertFalse(any("gray" in ax.get_title() or "histogram" in ax.get_title() for ax in fig.axes))
        self.assertEqual(fig.get_figwidth(), paper.DOUBLE_COLUMN_WIDTH_IN)
        self.assertEqual(matplotlib.rcParams["font.family"], ["serif"])
        self.assertEqual(axes[1].collections[0].cmap.name, paper.HEATMAP_CMAP.name)
        self.assertEqual(axes[1].collections[0].norm.vmin, 0.0)
        np.testing.assert_allclose(axes[1].collections[0].cmap.get_bad(), matplotlib.colors.to_rgba(paper.LIGHT_GRAY))
        self.assertTrue(axes[1].collections[0].get_rasterized())
        self.assertEqual(len(axes[1].collections[0].get_edgecolors()), 0)
        np.testing.assert_allclose(axes[0].images[0].get_array(), width_colors(bundle, 0.004, 0.02)[0].transpose(1, 0, 2))


if __name__ == "__main__":
    unittest.main()
