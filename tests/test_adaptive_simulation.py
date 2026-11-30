import contextlib
import dataclasses
import io
import pathlib
import pickle
import tempfile
import unittest
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

from adc import adc as adc_model
from adc import power
from model import empirical
from model import empirical_plots
from model import simulation
from signals import generator
from tools import timeseries
from tools import ts_params


def make_adc(kind=adc_model.RES_GEN_TYPE.DAC_BASED_RES):
    """Build a noise-free converter for timestep comparisons."""
    design = adc_model.DesignParameters(res_gen_type=kind, lsb_range_b=5, cmp_tau_s=2e-6, loop_delay_s=20e-6, max_noise_V=0, lvl_discharge_V_s=0)
    return adc_model.LC_ADC(design_parameters=design, verbose=False)


def make_signal(sine=False):
    """Make a short input containing controlled crossings."""
    time   = np.linspace(0, .003, 301)
    values = .5 + .15 * np.sin(2 * np.pi * 400 * time) if sine else .3 + 100 * time
    return timeseries.Timeseries("sine" if sine else "ramp", time=time, data=values, f_Hz=1e5)


class AdaptiveSimulationTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_invalid_endpoints_are_rejected_by_settings_and_adc(self):
        for settings in ([0, 1, 100], [1, 0, 100, 1000], [0, 1, 0, 100], [0, 1, 1000, 100], [0, np.nan, 100, 1000]):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError): simulation.EmpiricalSimulationParameters(adaptive_sampling=settings).validate()
                adc = make_adc()
                adc.load_input_signal(make_signal())
                with self.assertRaises(ValueError): adc.run(adaptive_sampling=settings, progress=False)

    def test_offset_injection_waits_for_a_fresh_decision_after_every_update(self):
        signal = generator.generate_ramp_chirp(.2, .5, [10])
        for adaptive_sampling in ([.05, .45, 1e5, 1e6], None):
            with self.subTest(adaptive_sampling=adaptive_sampling):
                adc      = make_adc(adc_model.RES_GEN_TYPE.OFFSET_INJ)
                adc.dp.e_l_discharge_tau_s = np.inf  # Isolate event spacing from held-level leakage.
                adc.comps.e_l.tau_s = np.inf
                adc.dp.lsb_range_b = 7
                adc.dp.loop_delay_s = 200e-6
                adc.dp.cmp_tau_s    = 0
                run      = empirical.run_adc(adc, signal, fs_Hz=1e6, adaptive_sampling=adaptive_sampling, progress=False)
                time_s   = np.asarray(run.eb_txs_s)
                voltages = np.interp(time_s, signal.time, signal.data)
                interior = (run.eb_dirs[:-1] == run.eb_dirs[1:]) & (voltages[1:] > .24) & (voltages[1:] < .46)
                self.assertGreater(np.count_nonzero(interior), 20)
                np.testing.assert_allclose(np.abs(np.diff(voltages))[interior], adc.dp.lsb_V, atol=2e-5, rtol=0)  # One LSB within one fixed simulation step.

    def test_adaptive_events_follow_fine_reference_with_fewer_steps(self):
        for kind in (adc_model.RES_GEN_TYPE.DAC_BASED_RES, adc_model.RES_GEN_TYPE.OFFSET_INJ, adc_model.RES_GEN_TYPE.RETURN_TO_VM):
            for sine in (False, True):
                with self.subTest(kind=kind, sine=sine):
                    signal   = make_signal(sine)
                    adaptive = empirical.run_adc(make_adc(kind), signal, adaptive_sampling=[.05, .45, 1e5, 1e6], progress=False)
                    fixed    = empirical.run_adc(make_adc(kind), signal, fs_Hz=4e6, progress=False)
                    np.testing.assert_array_equal(adaptive.eb_dirs, fixed.eb_dirs)
                    if sine:
                        # Feedback timing errors accumulate; check improvement by refining both endpoints.
                        refined = empirical.run_adc(make_adc(kind), signal, adaptive_sampling=[.05, .45, 4e5, 4e6], progress=False)
                        np.testing.assert_array_equal(refined.eb_dirs, fixed.eb_dirs)
                        self.assertLess(np.max(abs(refined.eb_txs_s - fixed.eb_txs_s)), np.max(abs(adaptive.eb_txs_s - fixed.eb_txs_s)))
                        adaptive = refined
                    np.testing.assert_allclose(adaptive.eb_txs_s, fixed.eb_txs_s, atol=1e-5, rtol=0)
                    self.assertLess(len(adaptive.sim_input_signal.time), len(fixed.sim_input_signal.time))
                    self.assertEqual(len(adaptive.lvls_V), len(adaptive.sim_input_signal.time))
                    self.assertGreater(np.ptp(np.diff(adaptive.sim_input_signal.time)), 1e-6)
                    self.assertEqual(adaptive.sim_input_signal.time[-1], signal.time[-1])

    def test_fixed_mode_is_identical_when_option_is_omitted_or_none(self):
        signal   = make_signal()
        previous = empirical.run_adc(make_adc(), signal, fs_Hz=1e5, progress=False)
        explicit = empirical.run_adc(make_adc(), signal, fs_Hz=1e5, adaptive_sampling=None, progress=False)
        np.testing.assert_array_equal(previous.eb_txs_s, explicit.eb_txs_s)
        np.testing.assert_array_equal(previous.ress_V, explicit.ress_V)

    def test_pending_updates_land_on_their_deadlines(self):
        adc                 = make_adc(adc_model.RES_GEN_TYPE.OFFSET_INJ)
        adc.dp.loop_delay_s = 15e-6
        apply_step          = adc._apply_step
        deadlines           = []

        def check_step(time, direction):
            self.assertEqual(time, adc._pending_step[0])
            deadlines.append(time)
            apply_step(time, direction)

        with mock.patch.object(adc, "_apply_step", side_effect=check_step):
            empirical.run_adc(adc, make_signal(), adaptive_sampling=[.05, .45, 1e4, 1e4], progress=False)
        self.assertGreater(len(deadlines), 1)

    def test_long_timestamps_and_irregular_metadata_survive_save_load(self):
        signal   = timeseries.Timeseries("late", time=[100, 100.000003], data=[.5, .5], f_Hz=1e3, time_dtype=np.float64)
        progress = []
        run      = empirical.run_adc(make_adc(), signal, adaptive_sampling=[0, .45, 1e8, 1e8], progress=lambda done, total: progress.append((done, total)))
        loaded   = pickle.loads(pickle.dumps(run))
        np.testing.assert_array_equal(loaded.sim_input_signal.time, run.sim_input_signal.time)
        self.assertEqual(loaded.sim_input_signal.time.dtype, np.float64)
        self.assertTrue(np.all(np.diff(loaded.sim_input_signal.time) > 0))
        self.assertIsNone(loaded.sim_input_signal.params[ts_params.TSP_F_HZ])
        self.assertAlmostEqual(loaded.sim_input_signal.params[ts_params.TSP_LENGTH_S], 3e-6)
        self.assertEqual(progress[0][0], 0)
        self.assertEqual(progress[-1][0], progress[-1][1])
        self.assertTrue(np.all(np.diff(np.asarray(progress)[:, 0]) > 0))

    def test_adaptive_power_conserves_event_energy(self):
        adc                  = make_adc()
        adc.power_parameters = power.PowerParameters(idle_power_W=(2e-6, 2e-6), crossing_energy_J=1e-9)
        run                  = empirical.run_adc(adc, make_signal(), adaptive_sampling=[.05, .45, 1e5, 1e6], progress=False)
        time                 = run.sim_input_signal.time
        indices              = np.searchsorted(time, run.eb_txs_s)
        step_s               = np.concatenate(([1e-5], np.diff(time)))[indices]
        pulse_s              = np.maximum(adc.dp.loop_delay_s, step_s)
        fraction             = np.clip((time[-1] - run.eb_txs_s) / pulse_s, 0, 1)
        expected             = 2e-6 * (time[-1] - time[0]) + 1e-9 * fraction.sum()
        measured             = np.sum(np.diff(run.power_trace.time_s) * np.asarray(run.power_trace.power_W)[:-1])
        self.assertAlmostEqual(measured / expected, 1.0, places=10)

    def test_missing_paths_are_validated_and_rows_share_marked_step_traces(self):
        adc      = make_adc()
        settings = simulation.PlottingParameters(enabled=True, subplots=[["self.comps.Vin.outs_V", "self.comps.dac.outs"], ["self.comps.cmp_up.outs_V"], ["missing"]])
        adc.load_input_signal(make_signal())
        output = io.StringIO()
        with contextlib.redirect_stdout(output): rows = settings.validate(adc)
        self.assertEqual(output.getvalue(), "self.comps.dac.outs not found.\nmissing not found.\n")
        empirical.run_adc(adc, make_signal(), adaptive_sampling=[.05, .45, 1e5, 1e6], progress=False)
        fig, axes = empirical_plots.plot_run(adc, rows)
        self.assertEqual(len(fig.axes), 3)
        self.assertEqual(len(axes[2].lines), 0)
        self.assertTrue(axes[0].get_shared_x_axes().joined(axes[0], axes[2]))
        for ax in axes[:2]:
            for line in ax.lines:
                self.assertEqual(line.get_drawstyle(), "steps-post")
                self.assertEqual(line.get_marker(), ".")
                self.assertEqual(line.get_markersize(), 2)
                np.testing.assert_array_equal(line.get_xdata(), adc.sim_input_signal.time)

    def test_saved_workflow_uses_adaptive_cache_and_only_configured_figure(self):
        settings = simulation.SimulationParameters(empirical=simulation.EmpiricalSimulationParameters(adaptive_sampling=[.05, .45, 1e5, 1e6]), runtime=simulation.RuntimeParameters(verbosity=0), plotting=simulation.PlottingParameters(enabled=True, subplots=[["self.ress_V"]])).validate()
        changed  = dataclasses.replace(settings, plotting=simulation.PlottingParameters(enabled=True, subplots=[["self.ups"], ["self.dns"]]))
        fixed    = dataclasses.replace(settings, empirical=simulation.EmpiricalSimulationParameters())
        self.assertEqual(settings.empirical_id, changed.empirical_id)
        self.assertEqual(settings.id, changed.id)
        self.assertNotEqual(settings.empirical_id, fixed.empirical_id)
        signal = make_signal()
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = pathlib.Path(directory)
            (root / "adc").symlink_to(pathlib.Path(__file__).resolve().parents[1] / "adc", target_is_directory=True)
            _, entry = simulation.run_empirical_test("offinj_adc", signal, settings, root=root)
            self.assertEqual(entry["run"].metadata["adaptive_sampling"], settings.empirical.adaptive_sampling)
            with mock.patch.object(simulation, "run_adc", side_effect=AssertionError("Cached run must be reused")):
                _, cached = simulation.run_empirical_test("offinj_adc", signal, changed, root=root)
            np.testing.assert_array_equal(cached["run"].sim_input_signal.time, entry["run"].sim_input_signal.time)
            with mock.patch.object(plt, "show"):
                figure = simulation.plot_saved_experiment("offinj_adc", signal, changed, root=root)
            self.assertEqual(len(plt.get_fignums()), 1)
            self.assertEqual(len(figure[1]), 2)
