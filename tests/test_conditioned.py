from dataclasses import asdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
import ast
import csv
import pickle
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adc.adc import DesignParameters, LC_ADC
from adc.power import PowerParameters, PowerTrace, crop_power_trace
from adc.definitions.mock_dac_adc import make_adc as make_dac
from adc.definitions.mock_offinj_adc import make_adc as make_offinj
from adc.definitions.mock_sh_adc import make_adc as make_sh
from adc.definitions.mock_fr_adc import make_adc as make_fr
from model.empirical import run_adc
from model.conditioned import ReconstructionObservation, ConditionedComparison, measure_width_intervals, measure_directional_rates
from model.conditioned_io import get_time_domain_simulation, save_comparisons
from model.conditioned_plots import plot_conditioned_comparison
from model.matrices import CharacterizationBundle, compute_D1, implicit_edges, increasing_axis, uniform_axis
from model.matrix_io import get_characterizations
from model.matrix_plots import plot_matrices
from model.reconstruction import reconstruct_adc
from model.weighting import WeightedPower, get_weighted_characterization, uniform_D1, extract_power_metrics, extract_width_metrics, extract_crossing_rate, extract_directional_widths, extract_directional_rates, extract_slope_asymmetry
from model.distributions import power_histogram, directional_means, distribution_mean, width_asymmetry, normalized_width_asymmetry, crossing_drift, drift_per_second, drift_voltage, inverse_frequency_distribution
from signals.generator import generate_sine
from tools.timeseries import Timeseries


def make_adc():
    return LC_ADC("fixture", DesignParameters(lsb_range_b=4, loop_delay_s=1e-4, lvl_discharge_V_s=0), verbose=False, power_parameters=PowerParameters(idle_power_W=(2e-6, 2e-6), crossing_energy_J=1e-9))


def bundles():
    adc = make_adc()
    V, DV, widths = np.array([0.25, 0.75]), np.array([-20.0, 20.0]), np.array([0.01, 0.02, 0.03])
    W = np.zeros((2, 2, 3))
    W[:, 0, 0] = W[:, 1, 2] = 1.0
    width = CharacterizationBundle(adc.name, V, DV, widths, W, None, np.full(2, np.nan))
    set_count_matrices(width)
    power = CharacterizationBundle(adc.name, np.array([0.3, 0.5, 0.7]), DV, None, None, np.full((3, 2), 3e-6), np.full(3, np.nan))
    set_power_histogram(power)
    D = {"width": uniform_D1(V, DV), "power": uniform_D1(power.amplitude_bins_V, DV)}
    return width, power, D


def set_power_histogram(bundle):
    """Exact discrete power PMFs for fixtures, without requiring ramp simulations."""
    bundle.power_bins_W = np.unique(bundle.P)
    bundle.power_histogram = (bundle.P[:, :, None] == bundle.power_bins_W).astype(float)


def set_count_matrices(bundle):
    """Count-PMF fixture: raw C1, count F1 and globally duration-weighted R1."""
    bundle.W1x = bundle.W
    bundle.W1xs = bundle.W.copy()
    valid = np.all(np.isfinite(bundle.W), axis=2)
    mean = np.sum(np.where(np.isfinite(bundle.W), bundle.W, 0) * bundle.width_bins_V, axis=2)
    slope = abs(bundle.derivative_bins_V_s)[None, :]
    bundle.C1 = np.divide(slope, mean, out=np.full_like(mean, np.nan), where=valid & (mean > 0))
    bundle.C1[:, bundle.derivative_bins_V_s == 0] = 0
    frequencies = abs(bundle.derivative_bins_V_s)[:, None] / bundle.width_bins_V
    bundle.frequency_bins_Hz = np.unique(frequencies)
    bundle.F1 = np.zeros((*bundle.W.shape[:2], len(bundle.frequency_bins_Hz)))
    for j in range(len(bundle.derivative_bins_V_s)):
        for k, frequency in enumerate(frequencies[j]):
            index = np.flatnonzero(bundle.frequency_bins_Hz == frequency)[0]
            bundle.F1[:, j, index] += bundle.W[:, j, k]
    bundle.F1xs = bundle.F1.copy()
    bundle.C1xs = bundle.C1.copy()
    bundle.R1 = inverse_frequency_distribution(bundle.F1, bundle.frequency_bins_Hz)
    bundle.R1xs = bundle.R1.copy()


def triangle():
    t = np.linspace(0, .3, 301)
    return Timeseries("triangle", time=t, data=np.interp(t, [0, .15, .3], [.3, .7, .3]))


class ConditionedTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_C1_weights_cells_without_biasing_width_probabilities_again(self):
        W, P, D = bundles()
        W.W[:] = [.5, 0, .5]
        set_count_matrices(W)
        W1C, P1C, F1C, R1C = get_weighted_characterization(D, W, P)
        expected = 20 / (.5 * .01 + .5 * .03)
        self.assertAlmostEqual(extract_crossing_rate(W1C), expected)
        mean, sigma = extract_width_metrics(W1C)
        self.assertAlmostEqual(mean, .02)
        self.assertAlmostEqual(sigma, .01)
        np.testing.assert_allclose(W1C.C1_Hz, expected / 4)
        self.assertAlmostEqual(W1C.C1_Hz.sum(), expected)
        self.assertNotEqual(expected, 20 * (.5 / .01 + .5 / .03))

    def test_directional_widths_and_crossing_drift_need_no_waveform(self):
        W, P, D = bundles()
        W1C, _, _, _ = get_weighted_characterization(D, W, P)
        np.testing.assert_allclose(extract_directional_widths(W1C), [.03, .01])
        plus, minus = .5 * 20 / .03, .5 * 20 / .01
        np.testing.assert_allclose(extract_directional_rates(W1C), [plus, minus])
        drift = crossing_drift(plus, minus)
        self.assertAlmostEqual(drift, -.5)
        self.assertAlmostEqual(drift_per_second(drift, extract_crossing_rate(W1C)), plus - minus)
        self.assertAlmostEqual(drift_voltage(drift_per_second(drift, plus + minus), .02), .02 * (plus - minus))

    def test_no_D1_constructs_its_own_uniform_crossing_weights(self):
        W, P, uniform = bundles()
        baseline, _, _, _ = get_weighted_characterization(uniform, W, P)
        uniform["width"].D1[:] = [[0, .5], [0, .5]]
        signal_weighted, _, _, _ = get_weighted_characterization(uniform, W, P)
        self.assertAlmostEqual(extract_width_metrics(baseline)[0], .015)
        self.assertAlmostEqual(extract_width_metrics(signal_weighted)[0], .03)
        self.assertNotEqual(extract_crossing_rate(baseline), extract_crossing_rate(signal_weighted))

    def test_xs_selects_its_own_frequency_rate_and_count_matrices(self):
        W, P, D = bundles()
        W.C1xs[:] = 200
        W.F1xs[:] = 0
        W.F1xs[:, :, 1] = 1
        W.R1xs = inverse_frequency_distribution(W.F1xs, W.frequency_bins_Hz)
        width, _, frequency, rate = get_weighted_characterization(D, W, P, variant="xs")
        self.assertAlmostEqual(extract_crossing_rate(width), 200)
        expected = W.F1xs[0, 0]
        np.testing.assert_allclose(frequency.crossing_rate_mass_Hz.sum(axis=0) / 200, expected)
        np.testing.assert_allclose(rate.time_mass_by_slope.sum(axis=0), expected)

    def test_empty_activity_does_not_create_a_zero_frequency_sample(self):
        W, P, D = bundles()
        W.F1[:] = W.R1[:] = np.nan
        W.C1[:] = 0
        width, _, frequency, rate = get_weighted_characterization(D, W, P)
        self.assertEqual(extract_crossing_rate(width), 0)
        self.assertEqual(frequency.crossing_rate_mass_Hz.sum(), 0)
        self.assertEqual(rate.time_mass_by_slope.sum(), 0)
        self.assertEqual(rate.supported_time, 0)

    def test_equal_log_cells_are_not_weighted_by_their_bin_width(self):
        D = uniform_D1([.25, .75], [-200, -1, 0, 1, 200])
        np.testing.assert_allclose(D.D1, .1)

    def test_power_metrics_use_only_values_and_time_weights(self):
        W, P, D = bundles()
        P.P[:] = [[1e-6, 2e-6], [3e-6, 4e-6], [5e-6, 6e-6]]
        set_power_histogram(P)
        _, P1C, _, _ = get_weighted_characterization(D, W, P)
        np.testing.assert_allclose(extract_power_metrics(P1C), [3.5e-6, np.std(P.P)])

    def test_power_sigma_uses_time_weights_and_population_variance(self):
        power = WeightedPower(np.array([1e-6, 5e-6]), np.array([.75, .25]))
        mean, sigma = extract_power_metrics(power)
        self.assertAlmostEqual(mean / 1e-6, 2)
        self.assertAlmostEqual(sigma / 1e-6, np.sqrt(3))

    def test_unknown_power_mass_does_not_produce_any_fabricated_full_record_moment(self):
        power = WeightedPower(np.array([1e-6, np.nan]), np.array([.75, .25]))
        mean, sigma = extract_power_metrics(power)
        self.assertTrue(np.isnan(mean))
        self.assertTrue(np.isnan(sigma))

    def test_incomplete_power_coverage_is_not_treated_as_zero_power_or_renormalized(self):
        from model.distributions import extract_power_median
        distribution = WeightedPower(np.array([1e-6, 3e-6]), np.array([.2, .3]))
        self.assertTrue(np.isnan(extract_power_metrics(distribution)).all())
        self.assertTrue(np.isnan(extract_power_median(distribution)))

    def test_unmeasured_width_states_are_skipped_with_full_time_denominator(self):
        W, P, D = bundles()
        full, _, _, _ = get_weighted_characterization(D, W, P)
        W.W[0] = np.nan
        set_count_matrices(W)
        partial, _, _, _ = get_weighted_characterization(D, W, P)
        self.assertAlmostEqual(extract_crossing_rate(partial), extract_crossing_rate(full) / 2)
        np.testing.assert_allclose(extract_width_metrics(partial), extract_width_metrics(full))
        self.assertAlmostEqual(partial.supported_time, .5)

    def test_one_direction_does_not_invent_an_opposite_width(self):
        W, P, D = bundles()
        D["width"].D1[:] = [[0, .5], [0, .5]]
        weighted, _, _, _ = get_weighted_characterization(D, W, P)
        self.assertTrue(np.isnan(extract_directional_widths(weighted)[1]))
        self.assertEqual(crossing_drift(*extract_directional_rates(weighted)), 1)

    def test_nonuniform_derivative_centers_have_correct_midpoint_edges(self):
        slopes = np.array([-200, -10, -1, 0, 1, 10, 200])
        np.testing.assert_allclose(implicit_edges(slopes), [-295, -105, -5.5, -.5, .5, 5.5, 105, 295])
        increasing_axis(slopes, "Derivative")
        with self.assertRaises(ValueError):
            uniform_axis(slopes, "Amplitude")
        with self.assertRaises(ValueError):
            increasing_axis([0, 1, 1], "Derivative")

    def test_D1_with_logarithmic_slopes_is_duration_weighted(self):
        signal = Timeseries("ramp", time=[0, .1, .3], data=[.3, .4, .6])
        D = compute_D1(signal, [.25, .75], [-200, -10, -1, 0, 1, 10, 200])
        self.assertAlmostEqual(D.D1.sum(), 1)
        self.assertAlmostEqual(D.D1[:, 4].sum(), 1)

    def test_D1_created_at_load_time_is_used_as_given(self):
        W, P, D = bundles()
        D["width"].D1[:] = [[.25, 0], [.75, 0]]
        with patch("model.matrices.compute_D1", side_effect=AssertionError("Weighting must not reload a signal")):
            weighted, _, _, _ = get_weighted_characterization(D, W, P)
        self.assertAlmostEqual(extract_width_metrics(weighted)[0], .01)

    def test_explicit_DC_bin_uses_DC_power_without_inventing_a_width(self):
        W, P, _ = bundles()
        W.derivative_bins_V_s = P.derivative_bins_V_s = np.array([-1., 0., 1.])
        W.W = np.repeat(W.W[:, :1], 3, axis=1)
        W.W[:, 1] = np.nan
        set_count_matrices(W)
        P.P = np.tile([3e-6, 2e-6, 3e-6], (3, 1))
        set_power_histogram(P)
        signal = Timeseries("DC", time=[0, .2], data=[.5, .5])
        D = {"width": compute_D1(signal, W.amplitude_bins_V, W.derivative_bins_V_s), "power": compute_D1(signal, P.amplitude_bins_V, P.derivative_bins_V_s)}
        weighted_width, weighted_power, _, _ = get_weighted_characterization(D, W, P)
        self.assertEqual(extract_crossing_rate(weighted_width), 0)
        self.assertTrue(np.isnan(extract_width_metrics(weighted_width)[0]))
        np.testing.assert_allclose(extract_power_metrics(weighted_power), [2e-6, 0], atol=1e-20)

    def test_log_grid_characterizes_both_matrices_and_plots_without_uniform_stretch(self):
        adc = make_adc()
        V, DV = [.3, .5, .7], [-20, -1, 0, 1, 20]
        b = adc.characterize(V, DV, 10000, 1, [.2, .8], dc_values_V=[.2, .8], dc_max_duration_s=.001, max_samples_per_run=10000)
        self.assertEqual(b.W.shape[:2], (3, 5))
        self.assertTrue(b.power_valid.all())
        fig, axes = plot_matrices(b)
        fig.canvas.draw()
        coords = axes[0].collections[0].get_coordinates()
        np.testing.assert_allclose(coords[:, 0, 1], implicit_edges(DV))

    def test_power_histograms_include_within_state_variance(self):
        W, P, D = bundles()
        P.power_bins_W = np.array([1e-6, 5e-6])
        P.power_histogram = np.tile([.75, .25], (3, 2, 1))
        P.P[:] = 2e-6  # Identical state means must not erase within-state sigma.
        _, distribution, _, _ = get_weighted_characterization(D, W, P)
        np.testing.assert_allclose(extract_power_metrics(distribution), [2e-6, np.sqrt(3) * 1e-6])

    def test_native_pulses_conserve_energy_with_overlap_and_cropped_boundaries(self):
        trace = PowerTrace()
        trace.record(0, 2, 4, 2, 1)
        trace.record(1, 2, 4, 2, 1)
        trace.record(4, 2)
        distribution = power_histogram(trace.time_s, trace.power_W)
        mean, sigma = extract_power_metrics(distribution)
        self.assertAlmostEqual(mean, 4)
        self.assertAlmostEqual(sigma, np.sqrt(2))
        time, power = crop_power_trace(trace.time_s, trace.power_W, .5, 2.5)
        self.assertAlmostEqual(np.sum(np.diff(time) * power[:-1]), 10)

    def test_all_ADC_simulators_emit_native_power_and_conserve_pulse_energy(self):
        signal = generate_sine(frequency_Hz=10, duration_s=.03, sampling_frequency_Hz=50000, amplitude_V=.1, offset_V=.5)
        for factory in [make_dac, make_offinj, make_sh, make_fr]:
            with self.subTest(adc=factory.__module__):
                adc = factory()
                adc.power_parameters = PowerParameters(idle_power_W=(2e-6, 2e-6), crossing_energy_J=1e-9, conversion_energy_J=1e-9)
                run = run_adc(adc, signal, fs_Hz=50000, progress=False)
                time, power = np.asarray(run.power_trace.time_s), np.asarray(run.power_trace.power_W)
                self.assertTrue(np.all(np.diff(time) > 0))
                self.assertGreater(power.max(), 2e-6)
                if adc.sampling_kind == "fixed_rate":
                    events = run.sample_times_s
                    pulse_duration = adc.dp.conversion_time_s
                else:
                    events = run.get_eb_tx_s()
                    pulse_duration = max(adc.dp.loop_delay_s, float(run.sim_input_signal.time[1] - run.sim_input_signal.time[0]))
                fractions = np.clip((time[-1] - events) / pulse_duration, 0, 1)
                expected = 2e-6 * (time[-1] - time[0]) + fractions.sum() * 1e-9
                self.assertAlmostEqual(np.sum(np.diff(time) * power[:-1]) / expected, 1, places=7)
                mean, sigma = extract_power_metrics(power_histogram(time, power))
                self.assertGreater(sigma, 0)
                self.assertAlmostEqual(mean * (time[-1] - time[0]) / expected, 1, places=7)

    def test_native_power_recording_does_not_change_ADC_outputs(self):
        signal = generate_sine(frequency_Hz=10, duration_s=.02, sampling_frequency_Hz=50000, amplitude_V=.1, offset_V=.5)
        for factory in [make_dac, make_offinj, make_sh, make_fr]:
            with self.subTest(adc=factory.__module__):
                adc = factory()
                with_power = run_adc(adc, signal, fs_Hz=50000, progress=False)
                if adc.sampling_kind == "fixed_rate":
                    times, values = with_power.sample_times_s.copy(), with_power.sample_codes.copy()
                else:
                    times, values = with_power.get_eb_tx_s().copy(), with_power.get_eb_dirs().copy()
                    self.assertEqual(len(adc.comps.Vin.outs_V), len(adc.sim_input_signal.time))
                adc.power_parameters = None
                without_power = run_adc(adc, signal, fs_Hz=50000, progress=False)
                if adc.sampling_kind == "fixed_rate":
                    np.testing.assert_array_equal(times, without_power.sample_times_s)
                    np.testing.assert_array_equal(values, without_power.sample_codes)
                else:
                    np.testing.assert_array_equal(times, without_power.get_eb_tx_s())
                    np.testing.assert_array_equal(values, without_power.get_eb_dirs())

    def test_power_characterization_has_conditional_histograms_for_all_ADCs(self):
        for factory in [make_dac, make_offinj, make_sh, make_fr]:
            with self.subTest(adc=factory.__module__):
                bundle = factory().characterize_power([.3, .5, .7], [-20, 0, 20], 50000, 1, [.2, .8], dc_values_V=[.2, .8], settling_time_s=.001, dc_max_duration_s=.002)
                self.assertTrue(bundle.power_valid.all())
                np.testing.assert_allclose(bundle.power_histogram.sum(axis=2), 1)
                step = np.diff(bundle.power_bins_W)[0]
                np.testing.assert_allclose(np.sum(bundle.power_histogram * bundle.power_bins_W, axis=2), bundle.P, atol=step / 2 + 1e-15)

    def test_width_characterization_remains_independent_of_power_parameters(self):
        adc = make_adc()
        options = dict(settling_time_s=.001, dc_max_duration_s=.001)
        first = adc.characterize_widths([.3, .5, .7], [-20, 20], 10000, 1, [.2, .8], **options)
        # Deliberately does not cover the width sweep. It must not be consulted.
        adc.power_parameters = PowerParameters(idle_amplitudes_V=(.4, .6), idle_power_W=(1, 2))
        second = adc.characterize_widths([.3, .5, .7], [-20, 20], 10000, 1, [.2, .8], **options)
        np.testing.assert_array_equal(first.W, second.W)

    def test_histogram_rejects_invalid_trace_instead_of_inventing_mass(self):
        for time, power in [([0, 0], [1, 1]), ([0, 1], [-1, 1]), ([0, 1], [np.nan, 1])]:
            with self.assertRaises(ValueError):
                power_histogram(time, power)

    def test_time_power_histogram_uses_duration_not_sample_counts(self):
        distribution = power_histogram([0, 1, 4], [1, 5, 5])
        np.testing.assert_allclose(extract_power_metrics(distribution), [4, np.sqrt(3)])
        with self.assertRaises(ValueError):
            power_histogram([0, 1, 4], [1, 5, 5], [0, 1])

    def test_time_domain_drift_uses_all_directional_counts(self):
        plus, minus = measure_directional_rates([1, 1, -1, 1], .2)
        self.assertEqual(crossing_drift(plus, minus), .5)
        self.assertAlmostEqual(drift_per_second(.5, plus + minus), 10)
        self.assertTrue(np.isnan(crossing_drift(0, 0)))
        self.assertEqual(drift_per_second(np.nan, 0), 0)

    def test_only_crossing_widths_and_matching_normalization_are_reported(self):
        W, P, D = bundles()
        W.W[:] = [.5, 0, .5]
        W.W[:, 0] = [1, 0, 0]
        set_count_matrices(W)
        widths, _, _, _ = get_weighted_characterization(D, W, P)
        plus, minus = extract_directional_widths(widths)
        np.testing.assert_allclose([plus, minus], [.02, .01])
        mean, _ = extract_width_metrics(widths)
        delta = width_asymmetry(plus, minus)
        self.assertAlmostEqual(normalized_width_asymmetry(delta, mean), delta / mean)

    def test_simulated_widths_do_not_discard_direction_changes(self):
        signal = Timeseries("input", time=[0, 1, 3, 4, 5], data=[0, .1, .5, .4, .2])
        widths, signs, duration = measure_width_intervals(signal, [0, 1, 3, 4, 5], [1, 1, 1, -1, -1])
        np.testing.assert_allclose(widths, [.1, .4, .1, .2], atol=1e-7)
        np.testing.assert_allclose(duration, [1, 2, 1, 1])
        np.testing.assert_allclose(directional_means(widths, signs, np.ones(len(widths))), [.25, .15], atol=1e-7)

    def test_zero_input_excursion_intervals_are_retained_in_width_statistics(self):
        signal = Timeseries("partly flat", time=[0,1,2,3], data=[.5,.5,.6,.6])
        widths, directions, intervals = measure_width_intervals(signal, [0,1,2,3], [1,1,1,-1])
        np.testing.assert_allclose(widths, [0,.1,0], atol=1e-7)
        np.testing.assert_array_equal(directions, [1,1,-1])
        np.testing.assert_array_equal(intervals, [1,1,1])
        self.assertAlmostEqual(distribution_mean(widths, np.ones(3)), .1 / 3, places=7)

    def test_real_SH_flat_input_conversions_have_valid_zero_input_widths(self):
        signal = Timeseries("flat", time=[0,.03], data=[.5,.5], f_Hz=100000)
        observation = reconstruct_adc(make_sh(), signal, simulation_frequency_Hz=100000, return_observation=True)
        self.assertGreater(len(observation.event_times_s), 1)
        widths, directions, intervals = measure_width_intervals(observation.input_signal, observation.event_times_s, observation.event_directions)
        self.assertEqual(len(widths), len(observation.event_times_s) - 1)
        np.testing.assert_array_equal(widths, np.zeros(len(widths)))
        np.testing.assert_array_equal(directions, observation.event_directions[1:])
        np.testing.assert_array_equal(intervals, np.diff(observation.event_times_s))

    def test_zero_input_excursion_does_not_relax_event_validation(self):
        signal = Timeseries("flat", time=[0,1], data=[.5,.5])
        for times, directions in [([.1,.1],[1,1]), ([.2,.1],[1,1]), ([.1,np.nan],[1,1]), ([.1,.2],[1,0]), ([.1,.2],[1]), ([-.1,.2],[1,1]), ([.1,1.1],[1,1])]:
            with self.subTest(times=times, directions=directions), self.assertRaises(ValueError):
                measure_width_intervals(signal, times, directions)
        for times, directions in [([],[]), ([.1],[1])]:
            result = measure_width_intervals(signal, times, directions)
            self.assertTrue(all(len(values) == 0 for values in result))

    def test_D1_slope_asymmetry_is_time_probability_not_crossing_probability(self):
        D = uniform_D1([.25, .75], [-2, 0, 2])
        D.D1[:] = [[.1, .2, .1], [.05, .2, .25]]
        self.assertAlmostEqual(extract_slope_asymmetry(D), .2)

    def test_old_mean_only_power_cannot_silently_supply_sigma(self):
        W, P, D = bundles()
        P.power_histogram = None
        with self.assertRaisesRegex(ValueError, "recharacterize"):
            get_weighted_characterization(D, W, P)

    def test_observation_preserves_exact_timestamps_and_metadata(self):
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=.012, amplitude_V=.1)
        obs = reconstruct_adc(make_adc(), signal, simulation_frequency_Hz=50000, return_observation=True)
        loaded = pickle.loads(pickle.dumps(obs))
        np.testing.assert_array_equal(loaded.input_signal.time, obs.input_signal.time)
        self.assertTrue(np.all(np.diff(loaded.input_signal.time) > 0))
        self.assertEqual(obs.metadata["adc_parameters"], asdict(make_adc().dp))
        np.testing.assert_array_equal(loaded.power_time_s, obs.power_time_s)
        np.testing.assert_array_equal(loaded.instantaneous_power_W, obs.instantaneous_power_W)
        self.assertIn("observation_version", obs.metadata)

    def test_observations_crop_native_power_for_all_ADCs(self):
        signal = generate_sine(frequency_Hz=10, duration_s=.013, sampling_frequency_Hz=10000, amplitude_V=.1, offset_V=.5)
        for factory in [make_dac, make_offinj, make_sh, make_fr]:
            with self.subTest(adc=factory.__module__):
                obs = reconstruct_adc(factory(), signal, simulation_frequency_Hz=50000, return_observation=True)
                self.assertAlmostEqual(obs.power_time_s[0], signal.time[0], places=8)
                self.assertAlmostEqual(obs.power_time_s[-1], signal.time[-1], places=8)
                self.assertGreaterEqual(extract_power_metrics(power_histogram(obs.power_time_s, obs.instantaneous_power_W))[1], 0)

    def test_simulation_cache_does_not_depend_on_metric_parameters(self):
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=.01, amplitude_V=.1)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "simulation.pkl"
            first = get_time_domain_simulation(make_adc(), signal, 50000, cache_file=filename, progress=False)
            with patch("model.conditioned_io.reconstruct_adc", side_effect=AssertionError("Must load")), redirect_stdout(StringIO()):
                second = get_time_domain_simulation(make_adc(), signal, 50000, cache_file=filename)
            np.testing.assert_array_equal(first.event_times_s, second.event_times_s)

    def test_simulation_reports_live_and_final_minutes_and_labels_cache_loads(self):
        adc = make_adc()
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=.003, amplitude_V=.1)
        observation = reconstruct_adc(adc, signal, simulation_frequency_Hz=50000, return_observation=True)

        def simulate(*args, **kwargs):
            kwargs["progress"](1, 2)
            kwargs["progress"](2, 2)
            return observation

        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "simulation.pkl"
            output = StringIO()
            with patch("model.conditioned_io.perf_counter", side_effect=[0,60,120,180,312]), patch("model.conditioned_io.reconstruct_adc", side_effect=simulate), redirect_stdout(output):
                first = get_time_domain_simulation(adc, signal, 50000, cache_file=filename, progress=True)
            self.assertIn("elapsed 1.0 min", output.getvalue())
            self.assertIn("elapsed 2.0 min", output.getvalue())
            self.assertIn("simulation elapsed: 4.2 min", output.getvalue())
            output = StringIO()
            with patch("model.conditioned_io.perf_counter", side_effect=[1000,1072]), patch("model.conditioned_io.reconstruct_adc", side_effect=AssertionError("Must load cache")), redirect_stdout(output):
                loaded = get_time_domain_simulation(adc, signal, 50000, cache_file=filename, progress=False)
            self.assertIn("cache load: 1.2 min", output.getvalue())
            self.assertNotIn("simulation elapsed:", output.getvalue())
            self.assertEqual(first.metadata, loaded.metadata)

    def test_simulation_reports_elapsed_time_even_when_it_fails(self):
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=.003, amplitude_V=.1)
        output = StringIO()
        with patch("model.conditioned_io.perf_counter", side_effect=[0,60,312]), patch("model.conditioned_io.reconstruct_adc", side_effect=ValueError("simulation failed")), redirect_stdout(output):
            with self.assertRaisesRegex(ValueError, "simulation failed"):
                get_time_domain_simulation(make_adc(), signal, 50000, progress=False)
        self.assertIn("simulation elapsed: 4.2 min", output.getvalue())

    def test_settings_cell_timer_resets_on_each_interactive_execution(self):
        cell = Path("run_conditioned_comparison.py").read_text().split("#In[]:")[2]
        namespace = {"np": np, "ROOT": Path(".")}
        for clock_values, expected in [([10,76], "1.1 min"), ([1000,1012], "0.2 min")]:
            output = StringIO()
            with patch("time.perf_counter", side_effect=clock_values) as clock, redirect_stdout(output):
                namespace["perf_counter"] = clock
                exec(compile(cell, "settings cell", "exec"), namespace)
            self.assertIn(f"Cell 1 — settings: {expected}", output.getvalue())

    def test_sample_budget_is_forwarded_without_invalidating_completed_observations(self):
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=.01, amplitude_V=.1)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "simulation.pkl"
            with patch("model.conditioned_io.reconstruct_adc", wraps=reconstruct_adc) as simulate:
                first = get_time_domain_simulation(make_adc(), signal, 50000, max_samples=2000, cache_file=filename, progress=False)
            self.assertEqual(simulate.call_args.kwargs["max_samples"], 2000)
            original_bytes = filename.read_bytes()
            with patch("model.conditioned_io.reconstruct_adc", side_effect=AssertionError("Must reuse completed result")), redirect_stdout(StringIO()):
                loaded = get_time_domain_simulation(make_adc(), signal, 50000, max_samples=1, cache_file=filename, progress=False)
            np.testing.assert_array_equal(first.event_times_s, loaded.event_times_s)
            self.assertNotIn("max_samples", loaded.metadata)
            with self.assertRaisesRegex(ValueError, "max_samples=1"):
                get_time_domain_simulation(make_adc(), signal, 50000, max_samples=1, cache_file=filename, force=True, progress=False)
            self.assertEqual(filename.read_bytes(), original_bytes)

    def test_all_inputs_are_preflighted_before_characterization_or_any_simulation(self):
        tree = ast.parse(Path("run_conditioned_comparison.py").read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "MAX_SAMPLES_PER_RUN":
                    node.value = ast.Constant(value=1_000_000)
                if node.targets[0].id == "SIMULATION_FREQUENCY_HZ":
                    node.value = ast.Constant(value=500_000)
                if node.targets[0].id == "USE_CHARACTERIZATION_SIGNAL":
                    node.value = ast.Constant(value=False)
        ast.fix_missing_locations(tree)

        def synthetic_input(name, **kwargs):
            return Timeseries(kwargs["output_name"], time=[0, .001 if name == "ecg" else 2], data=[.3, .7])

        namespace = {"__file__": str(Path("run_conditioned_comparison.py").resolve()), "__name__": "__main__"}
        with patch("signals.loader.load_signal", side_effect=synthetic_input), patch("model.matrix_io.get_characterizations") as characterize, patch("model.reconstruction.run_adc") as simulate, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, r"GSR:.*1,001,001"):
                exec(compile(tree, "run_conditioned_comparison.py", "exec"), namespace)
        characterize.assert_not_called()
        simulate.assert_not_called()

    def test_incomplete_power_stops_comparison_before_signal_simulations(self):
        W, P, _ = bundles()
        P.power_histogram[1] = np.nan
        tree = ast.parse(Path("run_conditioned_comparison.py").read_text())
        replacements = {"USE_CHARACTERIZATION_SIGNAL": "False", "AMPLITUDE_BINS_V": "np.array([.25,.75])", "POWER_AMPLITUDE_BINS_V": "np.array([.3,.5,.7])", "DERIVATIVE_BINS_V_S": "np.array([-20.,20.])"}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements:
                node.value = ast.parse(replacements[node.targets[0].id], mode="eval").body
        ast.fix_missing_locations(tree)

        def flat_input(name, **kwargs):
            return Timeseries(kwargs["output_name"], time=[0,.01], data=[.5,.5])

        namespace = {"__file__": str(Path("run_conditioned_comparison.py").resolve()), "__name__": "__main__"}
        with patch("signals.loader.load_signal", side_effect=flat_input), patch("model.matrix_io.get_characterizations", return_value=(W,P)), patch("model.conditioned_io.get_time_domain_simulation") as simulate, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "power characterization covers only"):
                exec(compile(tree, "run_conditioned_comparison.py", "exec"), namespace)
        simulate.assert_not_called()

    def test_observation_cache_rejects_old_energy_only_observations(self):
        signal = generate_sine(sampling_frequency_Hz=10000, duration_s=.01, amplitude_V=.1)
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "simulation.pkl"
            old = get_time_domain_simulation(make_adc(), signal, 50000, cache_file=filename, progress=False)
            old.metadata.pop("observation_version")
            with filename.open("wb") as stream:
                pickle.dump(old, stream)
            with patch("model.conditioned_io.reconstruct_adc", wraps=reconstruct_adc) as simulate:
                new = get_time_domain_simulation(make_adc(), signal, 50000, cache_file=filename, progress=False)
            simulate.assert_called_once()
            self.assertIn("observation_version", new.metadata)

    def test_export_and_plot_receive_precomputed_metrics_only(self):
        comparison = ConditionedComparison("fixture", "triangle", {"average_power_W": 3e-6, "sigma_power_W": .5e-6}, {"average_power_W": 2e-6, "sigma_power_W": .2e-6}, {"width_supported_time": 1, "moving_time": 1, "power_supported_time": 1}, {}, unweighted={"average_power_W": 4e-6})
        with tempfile.TemporaryDirectory() as directory:
            save_comparisons({"triangle": comparison}, directory)
            with (Path(directory) / "metrics.csv").open() as f:
                rows = list(csv.DictReader(f))
            row = rows[0]
            self.assertEqual(float(row["predicted"]), 3)
            self.assertEqual(float(row["unweighted"]), 4)
            self.assertAlmostEqual(float(row["reference"]), .2)
            self.assertEqual(row["reference_label"], "TD σ(P)")
            self.assertEqual(row["reference_error_unit"], "% of TD σ")
            self.assertAlmostEqual(float(row["reference_error"]), 5)
            self.assertAlmostEqual(float(row["uniform_reference_error"]), 10)
            sigma_row = next(row for row in rows if row["metric"] == "sigma_power_W")
            self.assertEqual(float(sigma_row["predicted"]), .5)
            self.assertFalse(any("peak" in row["metric"] or "minimum_power" in row["metric"] or "maximum_state_power" in row["metric"] for row in rows))
        fig, _ = plot_conditioned_comparison("fixture", {"triangle": comparison})
        fig.canvas.draw()

    def test_interactive_script_has_explicit_load_weight_extract_and_measure_steps(self):
        # Inspect without importing: this deliberately flat experiment executes its cells at top level.
        text = Path("run_conditioned_comparison.py").read_text()
        ast.parse(text)
        for expression in ["adc     = ", ".make_adc()", "compute_D1(signal,", "get_weighted_characterization(D1[name], W1, P1, variant=WIDTH_VARIANT)", "extract_power_metrics(P1C)", "extract_width_metrics(W1C)", "measure_directional_rates(observation.event_directions, duration_s)", "np.geomspace(", "max_samples=MAX_SAMPLES_PER_RUN"]:
            self.assertIn(expression, text)
        self.assertNotIn("compare_conditioned(", text)
        self.assertNotIn("ADC_FACTORY", text)
        self.assertNotIn("get_power_trajectory", text)
        self.assertNotIn("POWER_WINDOW", text)
        self.assertLess(text.index("model_metrics = {}"), text.index("observations = {}"))

    def test_matrix_functions_do_not_accept_signals_observations_or_measured_counts(self):
        import inspect
        import model.weighting as weighting
        functions = [weighting.get_weighted_characterization, weighting.extract_width_metrics, weighting.extract_directional_widths, weighting.extract_directional_rates, weighting.extract_slope_asymmetry, weighting.extract_signed_mean_slope, weighting.weighted_rates, weighting.extract_rate_mean, weighting.extract_rate_median, weighting.extract_rate_sigma]
        for function in functions:
            names = inspect.signature(function).parameters
            self.assertFalse(any("signal" in name or "observation" in name or "event" in name or "adc" in name for name in names), function.__name__)
        self.assertNotIn("np.interp", inspect.getsource(weighting))

    def test_reduced_flat_driver_exports_all_metrics_without_window_analysis(self):
        self._check_reduced_flat_driver(use_chirp=False)

    def test_reduced_chirp_driver_exports_independent_prediction_and_measurement(self):
        self._check_reduced_flat_driver(use_chirp=True)

    def test_chirp_D1_matches_analytic_ramp_occupancy_without_simulation(self):
        cells = Path("run_conditioned_comparison.py").read_text().split("#In[]:")
        namespace = {"__file__": str(Path("run_conditioned_comparison.py").resolve())}
        with patch("signals.loader.load_signal", side_effect=AssertionError("Chirp must not load recordings")), patch("model.matrix_io.get_characterizations", side_effect=AssertionError("Input PMF must not use characterization results")), patch("model.conditioned_io.get_time_domain_simulation", side_effect=AssertionError("Input PMF must not use observations")), redirect_stdout(StringIO()):
            for cell in cells[1:4]:
                exec(compile(cell, "chirp input cells", "exec"), namespace)
        signal = namespace["signals"]["Chirp"]
        self.assertEqual(signal.data[0], signal.data[-1])
        slopes = namespace["DERIVATIVE_BINS_V_S"][namespace["DERIVATIVE_BINS_V_S"] > 0]
        low, high = .15, .85
        span = high - low
        self.assertEqual(signal.params["LC-matrix signal source"]["generator"], "generate_chirp")
        self.assertAlmostEqual(signal.time[-1], 2 * span * np.sum(1 / slopes))
        actual_slopes = np.diff(signal.data) / np.diff(signal.time)
        relative_errors = np.min(abs(abs(actual_slopes[:, None]) / slopes - 1), axis=1)
        self.assertLess(relative_errors.max(), 1e-9)
        for pmf in namespace["D1"]["Chirp"].values():
            edges = implicit_edges(pmf.amplitude_bins_V)
            lengths = np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low))
            speeds = abs(pmf.derivative_bins_V_s)
            dwell = np.divide(1, speeds, out=np.zeros_like(speeds), where=speeds != 0)
            expected = np.outer(lengths / span, dwell / dwell.sum())
            np.testing.assert_allclose(pmf.D1, expected, atol=1e-12, rtol=1e-10)
            self.assertAlmostEqual(pmf.coverage, 1)

    def _check_reduced_flat_driver(self, use_chirp):
        # Exercise the actual interactive cells with tiny synthetic inputs and
        # temporary caches only. Never import or execute the full baseline.
        tree = ast.parse(Path("run_conditioned_comparison.py").read_text())
        with tempfile.TemporaryDirectory() as directory:
            replacements = {
                "USE_CHARACTERIZATION_SIGNAL": repr(use_chirp),
                "adc": "dac_adc.make_adc()",  # Fixed fixture ADC, independent of the user's interactive selection.
                "ROOT": f"Path({directory!r})",
                "AMPLITUDE_BINS_V": "np.array([.25, .5, .75])",
                "POWER_AMPLITUDE_BINS_V": "np.array([.25, .5, .75])",
                "DERIVATIVE_BINS_V_S": "np.array([-20., 0., 20.])",
                "DC_VALUES_V": "np.array([.25, .5, .75])",
                "FULL_SCALE_V": "[.15, .85]",
                "CHARACTERIZATION_RUNS_N": "1",
                "SIMULATION_FREQUENCY_HZ": "50000.",
                "POWER_BINS_N": "257",
                "PROGRESS": "False",
                "PLOT_RESULTS": "False",
            }
            for node in tree.body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements:
                    node.value = ast.parse(replacements[node.targets[0].id], mode="eval").body
            ast.fix_missing_locations(tree)

            def synthetic_input(name, **kwargs):
                self.assertFalse(use_chirp, "Chirp mode must not load biological inputs")
                series = Timeseries(kwargs["output_name"], time=[0, .025, .05], data=[.3, .7, .3])
                return series

            namespace = {"__file__": str(Path("run_conditioned_comparison.py").resolve()), "__name__": "__main__"}
            output = StringIO()
            with patch("signals.loader.load_signal", side_effect=synthetic_input), redirect_stdout(output):
                exec(compile(tree, "run_conditioned_comparison.py", "exec"), namespace)
            self.assertEqual(set(namespace["comparisons"]), {"Chirp"} if use_chirp else {"ECG", "GSR", "Sine"})
            for cell in range(9):
                self.assertRegex(output.getvalue(), rf"Cell {cell} — [^\n]+: \d+\.\d min")
            for comparison in namespace["comparisons"].values():
                for source in [comparison.unweighted, comparison.predicted, comparison.empirical]:
                    self.assertTrue(np.isfinite(source["sigma_power_W"]))
                    self.assertTrue(np.isfinite(source["normalized_width_asymmetry"]))
                    self.assertTrue(np.isfinite(source["median_level_width_V"]))
                    self.assertTrue(np.isfinite(source["mean_crossing_frequency_Hz"]))
                    for key in ["mean_event_rate_Hz", "median_event_rate_Hz", "sigma_event_rate_Hz"]:
                        self.assertTrue(np.isfinite(source[key]))
                    self.assertFalse(any(key.startswith("time_") for key in source))
                    self.assertAlmostEqual(source["drift_rate_levels_s"], source["crossing_drift"] * source["average_crossing_rate_Hz"])
                self.assertFalse(any("window" in row["metric"] for row in comparison.rows()))
                self.assertEqual(comparison.arrays["C1"].ndim, 2)
                self.assertEqual(comparison.arrays["R1"].ndim, 3)
                self.assertAlmostEqual(np.nansum(comparison.arrays["R1"]), 1)
                self.assertAlmostEqual(comparison.arrays["R1C"].time_mass_by_slope.sum(), 1)
            output = Path(directory) / "outputs" / "dac_conditioned_comparison"
            self.assertTrue((output / "metrics.csv").exists())
            self.assertEqual(len(list(output.glob("*_comparison.pdf"))), 1)
            self.assertTrue((output / "mock_dac_adc_comparison.pdf").exists())
            if use_chirp:
                provenance = namespace["signals"]["Chirp"].params["LC-matrix signal source"]
                self.assertEqual(provenance["parameters"]["derivative_bins_V_s"], [-20., 0., 20.])
                self.assertEqual(provenance["generator"], "generate_chirp")
            else:
                self.assertEqual(namespace["comparisons"]["Sine"].metadata["periods"], 3)


if __name__ == "__main__":
    unittest.main()
