import pickle
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_reconstruction as driver
import model.reconstruction as simulation
from adc.adc import Source_V
from adc.definitions.mock_dac_adc import make_adc as make_dac
from adc.definitions.mock_offinj_adc import make_adc as make_offinj
from adc.definitions.mock_sh_adc import make_adc as make_sh
from adc.definitions.mock_fr_adc import make_adc as make_fr
from signals.generator import generate_sine
from model.empirical import run_adc
from signals.loader import SIGNAL_SOURCE_KEY, load_signal
from tools.timeseries import Timeseries


class ReconstructionTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_source_interpolation_preserves_float32_values_and_boundary_behavior(self):
        time = np.linspace(0, 1, 101, dtype=np.float32)[::2]
        values = np.sin(time).astype(np.float32)
        source = Source_V(time, values)
        self.assertEqual(source.time_s.dtype, np.float64)
        self.assertEqual(source.data_V.dtype, np.float64)
        self.assertTrue(source.time_s.flags.c_contiguous)
        self.assertTrue(source.data_V.flags.c_contiguous)
        for t in [-.1, 0, .1234567, .5, 1, 1.1]:
            expected = float(np.interp(t, time, values)) if time[0] <= t <= time[-1] else 0
            self.assertEqual(source.run(t), expected)

    def test_preconverted_source_preserves_all_LC_events_and_power_traces(self):
        class PreviousSource(Source_V):
            def __init__(self, time_s, data_V):
                self.time_s, self.data_V = time_s, data_V
                self.reset()

        signal = generate_sine(frequency_Hz=100, sampling_frequency_Hz=100000, duration_s=.02, amplitude_V=.35, offset_V=.5)
        for factory in [make_dac, make_offinj, make_sh]:
            with self.subTest(adc=factory.__module__), redirect_stdout(StringIO()):
                with patch("adc.adc.Source_V", PreviousSource):
                    previous = run_adc(factory(), signal, fs_Hz=100000, progress=False)
                current = run_adc(factory(), signal, fs_Hz=100000, progress=False)
                np.testing.assert_array_equal(current.eb_txs_s, previous.eb_txs_s)
                np.testing.assert_array_equal(current.eb_dirs, previous.eb_dirs)
                np.testing.assert_array_equal(current.lvls_V, previous.lvls_V)
                np.testing.assert_array_equal(current.power_trace.time_s, previous.power_trace.time_s)
                np.testing.assert_array_equal(current.power_trace.power_W, previous.power_trace.power_W)

    def test_legacy_array_loader_requires_explicit_timing_and_selects_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "gsr.pkl"
            with filename.open("wb") as stream:
                pickle.dump((np.arange(8, dtype=float), np.arange(7, dtype=float) + 20), stream)
            with self.assertRaises(TypeError):
                load_signal(filename)
            first = load_signal(filename, start_s=0.01, end_s=0.03, source_sampling_frequency_Hz=100)
            np.testing.assert_allclose(first.time, [0, 0.01, 0.02])
            np.testing.assert_allclose(first.data, [1, 2, 3])
            second = load_signal(filename, source_sampling_frequency_Hz=100, source_array_index=1)
            np.testing.assert_allclose(second.data, np.arange(7) + 20)
            self.assertEqual(second.params[SIGNAL_SOURCE_KEY]["parameters"]["source_sampling_frequency_Hz"], 100)
            self.assertEqual(second.params[SIGNAL_SOURCE_KEY]["parameters"]["source_array_index"], 1)
            for options in [{"source_sampling_frequency_Hz": 0}, {"source_sampling_frequency_Hz": 100, "source_array_index": 2}]:
                with self.assertRaises(ValueError):
                    load_signal(filename, **options)

    def test_real_signal_build_uses_first_gsr_array_at_explicit_200_hz(self):
        with patch.multiple(driver, ECG_DURATION_S=0.04, GSR_DURATION_S=0.04, SINE_DURATION_S=0.02):
            signals = driver.build_signals()
        self.assertEqual(list(signals), ["ECG", "GSR", "Sine"])
        source = signals["GSR"].params[SIGNAL_SOURCE_KEY]["parameters"]
        self.assertEqual(source["source_sampling_frequency_Hz"], 200)
        self.assertEqual(source["source_array_index"], 0)
        np.testing.assert_allclose(np.diff(signals["GSR"].time), 0.005, atol=1e-8)
        for signal in signals.values():
            self.assertGreaterEqual(float(signal.data.min()), 0.1499)
            self.assertLessEqual(float(signal.data.max()), 0.8501)

    def test_lc_reconstruction_uses_events_with_no_time_shift_or_fitted_gain(self):
        adc = make_dac()
        signal = Timeseries("input", time=[0, 0.01], data=[0.5, 0.6])
        run = SimpleNamespace(get_eb_tx_s=lambda: [0.001, 0.003, 0.005, 0.007], get_eb_dirs=lambda: [1, 1, 1, -1])
        with patch.object(simulation, "run_adc", return_value=run) as simulate:
            reconstruction = driver.reconstruct_adc(adc, signal, simulation_frequency_Hz=10000, initial_hold_s=0.002)
        initial = np.rint(0.5 / adc.dp.lsb_V) * adc.dp.lsb_V
        np.testing.assert_allclose(reconstruction.time, [0, 0.001, 0.003, 0.005, 0.01], atol=1e-8)
        np.testing.assert_allclose(reconstruction.data, initial + np.array([0, 1, 2, 1, 1]) * adc.dp.lsb_V)
        padded = simulate.call_args.args[1]
        self.assertEqual(float(padded.data[0]), 0.5)
        self.assertEqual(float(padded.data[10]), 0.5)

    def test_no_lc_events_still_yields_full_duration_constant_trace(self):
        adc = make_dac()
        signal = Timeseries("dc", time=[0, 0.01], data=[0.5, 0.5])
        run = SimpleNamespace(get_eb_tx_s=lambda: [], get_eb_dirs=lambda: [])
        with patch.object(simulation, "run_adc", return_value=run):
            reconstruction = driver.reconstruct_adc(adc, signal, simulation_frequency_Hz=10000)
        np.testing.assert_allclose(reconstruction.time, signal.time)
        self.assertEqual(len(reconstruction.data), 2)
        self.assertEqual(reconstruction.data[0], reconstruction.data[1])

    def test_fixed_rate_reconstruction_decodes_sample_codes_not_raw_input(self):
        adc = make_fr()
        signal = Timeseries("input", time=[0, 0.01], data=[0.5, 0.6])
        run = SimpleNamespace(sample_times_s=[0, 0.001, 0.002, 0.003, 0.004], sample_codes=[1, 2, 3, 4, 5])
        with patch.object(simulation, "run_adc", return_value=run):
            reconstruction = driver.reconstruct_adc(adc, signal, simulation_frequency_Hz=10000, initial_hold_s=0.002)
        np.testing.assert_allclose(reconstruction.time, [0, 0.001, 0.002, 0.01], atol=1e-8)
        np.testing.assert_allclose(reconstruction.data, np.array([3, 4, 5, 5]) * adc.dp.lsb_V)

    def test_input_range_and_sample_budget_are_validated(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            driver.reconstruct_adc(make_dac(), Timeseries("bad", time=[0, 0.01], data=[0, 1.1]))
        with self.assertRaisesRegex(ValueError, "MAX_SAMPLES_PER_RUN"):
            driver.reconstruct_adc(make_dac(), Timeseries("long", time=[0, 1], data=[0.2, 0.8]), max_samples=2)

    def test_preflight_checks_the_full_hold_without_allocating_or_simulating(self):
        signal = Timeseries("GSR", time=[0, 2], data=[0.2, 0.8])
        adc = make_dac()
        with patch.object(simulation, "run_adc", side_effect=AssertionError("Preflight must not simulate")), patch.object(simulation.np, "arange", side_effect=AssertionError("Preflight must not allocate the source grid")):
            samples = simulation.validate_reconstruction(adc, signal, 500_000, .002, 2_000_000)
            self.assertEqual(samples, 1_001_001)
            with self.assertRaisesRegex(ValueError, r"mock_dac_adc / GSR:.*1,001,001.*1,000,000"):
                simulation.validate_reconstruction(adc, signal, 500_000, .002, 1_000_000)

    def test_adc_progress_callbacks_report_steps_without_changing_outputs(self):
        signal = generate_sine(frequency_Hz=10, sampling_frequency_Hz=100000, duration_s=0.05, amplitude_V=0.1, offset_V=0.5)
        for factory in [make_dac, make_fr]:
            updates = []
            plain_adc, reporting_adc = factory(), factory()
            plain_adc.verbose = reporting_adc.verbose = False
            output = StringIO()
            with redirect_stdout(output):
                plain = run_adc(plain_adc, signal, fs_Hz=100000, progress=False)
                reporting = run_adc(reporting_adc, signal, fs_Hz=100000, progress=lambda completed, total: updates.append((completed, total)))
            self.assertEqual(output.getvalue(), "")
            self.assertGreater(len(updates), 2)
            self.assertLessEqual(len(updates), 202)
            total = updates[0][1]
            self.assertEqual(updates[0], (0, total))
            self.assertEqual(updates[-1], (total, total))
            self.assertEqual([completed for completed, _ in updates], sorted(completed for completed, _ in updates))
            self.assertTrue(all(count == total for _, count in updates))
            if plain_adc.sampling_kind == "fixed_rate":
                np.testing.assert_array_equal(plain.sample_times_s, reporting.sample_times_s)
                np.testing.assert_array_equal(plain.sample_codes, reporting.sample_codes)
            else:
                np.testing.assert_array_equal(plain.eb_txs_s, reporting.eb_txs_s)
                np.testing.assert_array_equal(plain.eb_dirs, reporting.eb_dirs)

    def test_status_updates_live_and_keeps_one_summary_per_adc(self):
        signals = {name: generate_sine(sampling_frequency_Hz=10000, duration_s=duration, amplitude_V=0.1) for name, duration in [("ECG", 0.004), ("Sine", 0.012)]}
        for progress in [False, True]:
            output = StringIO()
            with patch.multiple(driver, ADC_FACTORIES=[("DAC LC", make_dac), ("Fixed-rate", make_fr)], SIMULATION_FREQUENCY_HZ=50000, PROGRESS=progress, PLOT_RESULTS=False, SAVE_FIGURE=False), redirect_stdout(output):
                driver.run_reconstructions(signals)
            text = output.getvalue()
            self.assertEqual(text.count("\n"), 2)
            self.assertEqual(text.count("| done | signals: 2/2"), 2)
            self.assertIn("overall 100.00%", text)
            if progress:
                self.assertGreater(text.count("\r"), 6)
                self.assertGreater(text.count("ECG (1/2):"), 2)
                self.assertGreater(text.count("Sine (2/2):"), 2)
                self.assertIn("steps)", text)
                self.assertIn("| t=", text)
                percentages = [float(value) for value in re.findall(r"overall\s+([\d.]+)%", text)]
                self.assertEqual(percentages, sorted(percentages))
            else:
                self.assertNotIn("\r", text)

    def test_all_four_adcs_run_and_plot_as_rows_against_three_signal_columns(self):
        signals = {label: generate_sine(frequency_Hz=10, sampling_frequency_Hz=10000, duration_s=0.02, amplitude_V=0.1, offset_V=0.5, name=label) for label in ["ECG", "GSR", "Sine"]}
        with patch.multiple(driver, SIMULATION_FREQUENCY_HZ=50000, INITIAL_HOLD_S=0.001, PLOT_RESULTS=False, SAVE_FIGURE=False), redirect_stdout(StringIO()):
            returned, results = driver.run_reconstructions(signals)
        self.assertIs(returned, signals)
        self.assertEqual(len(results), 4)
        for reconstructions in results.values():
            self.assertEqual(list(reconstructions), list(signals))
            for name, reconstruction in reconstructions.items():
                self.assertTrue(np.all(np.isfinite(reconstruction.data)))
                np.testing.assert_allclose(reconstruction.time[[0, -1]], signals[name].time[[0, -1]])
        fig, axes = driver.plot_reconstructions(signals, results)
        fig.canvas.draw()
        self.assertEqual(axes.shape, (4, 3))
        for column, (name, signal) in enumerate(signals.items()):
            self.assertEqual(axes[0, column].get_title(), name)
            for row in range(4):
                np.testing.assert_array_equal(axes[row, column].lines[0].get_xdata(), signal.time)
                np.testing.assert_array_equal(axes[row, column].lines[0].get_ydata(), signal.data)
                self.assertEqual(axes[row, column].lines[1].get_drawstyle(), "steps-post")

    def test_first_adc_preview_is_saved_and_shown_before_starting_next_adc(self):
        first, second = Mock(wraps=make_dac), Mock(wraps=make_fr)
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=0.01)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "preview.pdf"

            def stop_at_preview(*, block):
                self.assertTrue(block)
                self.assertTrue(filename.exists())
                first.assert_called_once()
                second.assert_not_called()
                raise KeyboardInterrupt

            with patch.multiple(driver, ADC_FACTORIES=[("first", first), ("second", second)], SIMULATION_FREQUENCY_HZ=50000, PLOT_RESULTS=True, PLOT_AFTER_EACH_ADC=True, SAVE_FIGURE=True, FIGURE_FILE=filename):
                with patch.object(driver.plt, "show", side_effect=stop_at_preview), redirect_stdout(StringIO()):
                    with self.assertRaises(KeyboardInterrupt):
                        driver.run_reconstructions({"Sine": signal})


if __name__ == "__main__":
    unittest.main()
