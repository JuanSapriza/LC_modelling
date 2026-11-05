"""Count-normalized W1/F1, R1, and native turnaround behavior (tiny simulations)."""

from unittest.mock import patch
import unittest
import numpy as np

from adc.adc import LC_ADC, DesignParameters, RES_GEN_TYPE
from adc.power import PowerParameters
from adc.definitions.mock_dac_adc import make_adc as make_dac
from model.empirical import run_adc
from model.matrices import crossing_intervals, interval_histogram, rate_matrix, _simulate, FORMAT_VERSION
from model.weighting import weighted_widths, weighted_frequencies, weighted_rates, extract_width_metrics, extract_width_median, extract_frequency_mean, extract_frequency_median, extract_frequency_sigma, extract_crossing_rate, extract_rate_mean, extract_rate_median, extract_rate_sigma
from model.distributions import distribution_mean, distribution_sigma, distribution_median, inverse_frequency_distribution, normalized_error
from model.conditioned import measure_crossing_frequencies, measure_event_rates, measure_width_intervals
from tools.timeseries import Timeseries


def ideal_adc():
    return LC_ADC("count_fixture", DesignParameters(res_gen_type=RES_GEN_TYPE.DAC_BASED_RES, lsb_range_b=4, loop_delay_s=1e-4, cmp_tau_s=0, max_noise_V=0, lvl_discharge_V_s=0), verbose=False, power_parameters=PowerParameters(idle_power_W=(1e-6, 1e-6), crossing_energy_J=1e-9))


class CountCharacterizationTests(unittest.TestCase):
    def test_one_vote_per_interval_and_local_normalization(self):
        axis, W, outside = interval_histogram([.25, .25], [0, 0], [.001, .002], [.25, .75], 1, [.001, .002])
        np.testing.assert_array_equal(W[0, 0], [.5, .5])
        self.assertTrue(np.isnan(W[1, 0]).all())
        self.assertEqual(outside, 0)
        # Durations differ, but they do not enter the histogram probabilities.
        R = rate_matrix([.25, .25], [0, 0], [.001, .002], [.25, .75], 1)
        self.assertAlmostEqual(R[0, 0], 2 / .003)

    def test_F1_and_R1_have_distinct_mean_median_and_sigma(self):
        C1 = np.array([[2 / .003]])
        D1 = np.ones((1, 1))
        W1 = np.array([[[.5, .5]]])
        F1 = np.array([[[.5, .5]]])
        frequencies = np.array([500., 1000.])
        R1 = inverse_frequency_distribution(F1, frequencies)
        W1C = weighted_widths(D1, C1, W1, np.array([.001, .002]), np.array([1.]))
        F1C = weighted_frequencies(D1, C1, F1, frequencies)
        R1C = weighted_rates(D1, C1, R1, frequencies)
        self.assertAlmostEqual(extract_width_metrics(W1C)[0], .0015)
        self.assertAlmostEqual(extract_crossing_rate(W1C), 666.6666666667)
        self.assertAlmostEqual(extract_frequency_mean(F1C), 750)
        self.assertAlmostEqual(extract_frequency_sigma(F1C), 250)
        self.assertEqual(extract_width_median(W1C), .0015)
        self.assertEqual(extract_frequency_median(F1C), 750)
        np.testing.assert_allclose(R1, [[[2 / 3, 1 / 3]]])
        self.assertAlmostEqual(extract_rate_mean(R1C), 2 / .003)
        self.assertAlmostEqual(extract_rate_median(R1C), 500)
        self.assertAlmostEqual(extract_rate_sigma(R1C), 500 * np.sqrt(2) / 3)
        np.testing.assert_allclose(W1C.crossing_rate_mass_Hz[0] / W1C.crossing_rate_mass_Hz.sum(), [.5, .5])

    def test_D1_C1_weights_entire_cells_for_both_distributions(self):
        D1 = np.array([[.5], [.5]])
        C1 = np.array([[1000.], [500.]])
        W1 = np.array([[[1., 0.]], [[0., 1.]]])
        F1 = np.array([[[0., 1.]], [[1., 0.]]])
        width = weighted_widths(D1, C1, W1, np.array([.001, .002]), np.array([1.]))
        frequency = weighted_frequencies(D1, C1, F1, np.array([500., 1000.]))
        np.testing.assert_allclose(width.crossing_rate_mass_Hz[0], [500, 250])
        np.testing.assert_allclose(frequency.crossing_rate_mass_Hz[0], [250, 500])
        np.testing.assert_allclose(width.C1_Hz, [[500], [250]])

    def test_R1_normalizes_globally_not_per_operating_point(self):
        frequencies = np.array([500., 1000.])
        F1 = np.array([[[1., 0.]], [[0., 1.]], [[np.nan, np.nan]]])
        R1 = inverse_frequency_distribution(F1, frequencies)
        np.testing.assert_allclose(R1[:2, 0], [[2 / 3, 0], [0, 1 / 3]])
        self.assertTrue(np.isnan(R1[2]).all())
        self.assertAlmostEqual(np.nansum(R1), 1)
        self.assertFalse(np.allclose(np.nansum(R1, axis=2), 1))
        np.testing.assert_array_equal(F1[:2, 0], [[1, 0], [0, 1]])

    def test_R1_conditioning_commutes_with_inverse_frequency_and_marginalization(self):
        frequencies = np.array([500., 1000.])
        F1 = np.array([[[1., 0.]], [[0., 1.]], [[np.nan, np.nan]]])
        C1 = np.array([[500.], [1000.], [np.nan]])
        D1 = np.array([[.6], [.3], [.1]])
        R1 = inverse_frequency_distribution(F1, frequencies)
        F1C = weighted_frequencies(D1, C1, F1, frequencies)
        R1C = weighted_rates(D1, C1, R1, frequencies)
        np.testing.assert_allclose(R1C.time_mass_by_slope, inverse_frequency_distribution(F1C.crossing_rate_mass_Hz, frequencies))
        np.testing.assert_allclose(R1C.time_mass_by_slope, [[2 / 3, 1 / 3]])
        self.assertAlmostEqual(R1C.supported_time, .9)

    def test_inverse_frequency_reweighting_handles_empty_and_invalid_support(self):
        self.assertTrue(np.isnan(inverse_frequency_distribution([np.nan, np.nan], [500, 1000])).all())
        np.testing.assert_array_equal(inverse_frequency_distribution([0, 0], [500, 1000]), [0, 0])
        np.testing.assert_array_equal(inverse_frequency_distribution([0, 1], [0, 1000]), [0, 1])
        for mass, frequencies in [([1], [0]), ([1], [-1]), ([-1], [500]), ([1], [np.nan])]:
            with self.assertRaises(ValueError):
                inverse_frequency_distribution(mass, frequencies)

    def test_t_domain_uses_complete_intervals_and_duration_weights(self):
        # Two 1 ms and two 2 ms intervals; no padding to the recording boundaries.
        events = np.array([.002, .003, .005, .006, .008])
        frequencies = measure_crossing_frequencies(events)
        rates, mass = measure_event_rates(events)
        np.testing.assert_allclose(rates, frequencies)
        np.testing.assert_allclose(mass, [1 / 6, 2 / 6, 1 / 6, 2 / 6])
        self.assertAlmostEqual(distribution_mean(frequencies, np.ones(4)), 750)
        self.assertAlmostEqual(distribution_median(frequencies, np.ones(4)), 750)
        self.assertAlmostEqual(distribution_sigma(frequencies, np.ones(4)), 250)
        self.assertAlmostEqual(distribution_mean(rates, mass), 4 / .006)
        self.assertAlmostEqual(distribution_median(rates, mass), 500)
        self.assertAlmostEqual(distribution_sigma(rates, mass), 500 * np.sqrt(2) / 3)
        self.assertNotAlmostEqual(distribution_mean(rates, mass), len(events) / .01)
        for timestamps in [[], [.002]]:
            values, weights = measure_event_rates(timestamps)
            self.assertEqual(len(values), 0)
            self.assertTrue(np.isnan(distribution_mean(values, weights)))
        for timestamps in [[0, 0], [1, 0], [0, np.nan]]:
            with self.assertRaises(ValueError):
                measure_event_rates(timestamps)

    def test_known_ramp_anchor_and_first_crossing_not_used_as_width(self):
        time = np.array([0., .1, .2])
        signal = .25 + 2 * time
        x, xs, widths, frequency, dt = crossing_intervals([.1, .11, .13], .25, 2, 0, time, signal)
        np.testing.assert_allclose(x, [.47, .51])
        np.testing.assert_allclose(xs, x)
        np.testing.assert_allclose(widths, [.02, .04])
        np.testing.assert_allclose(frequency, [100, 50])
        self.assertEqual(len(widths), 2)

    def test_xs_uses_the_actual_aligned_input_not_the_reconstructed_ramp(self):
        x, xs, *_ = crossing_intervals([.1, .11, .13], .25, 2, 0, [0, .1, .2], [.25, .46, .68])
        self.assertFalse(np.allclose(x, xs))

    def test_actual_characterization_retains_both_variants_F1_and_R1(self):
        adc = ideal_adc()
        with patch("model.matrices._simulate", wraps=_simulate) as simulate:
            bundle = adc.characterize([.3, .5, .7], [-20, 0, 20], 10000, 1, [.2, .8], power_amplitude_bins_V=[.35, .65], dc_values_V=[.3, .5, .7], settling_time_s=.001, dc_max_duration_s=.001)
        self.assertEqual(simulate.call_count, 7)  # Two ramps, five distinct DC holds, never per matrix.
        self.assertEqual(bundle.format_version, FORMAT_VERSION)
        np.testing.assert_allclose(bundle.W1x, bundle.W1xs, equal_nan=True)
        np.testing.assert_allclose(bundle.F1, bundle.F1xs, equal_nan=True)
        np.testing.assert_allclose(bundle.R1, bundle.R1xs, equal_nan=True)
        np.testing.assert_allclose(bundle.C1, bundle.C1xs, equal_nan=True)
        self.assertEqual(bundle.R1.shape, bundle.F1.shape)
        self.assertEqual(bundle.C1.shape, bundle.F1.shape[:2])
        self.assertAlmostEqual(np.nansum(bundle.R1), 1)
        np.testing.assert_allclose(bundle.R1, inverse_frequency_distribution(bundle.F1, bundle.frequency_bins_Hz), equal_nan=True)
        self.assertEqual(bundle.settings["R1_definition"], "globally_normalized_F1_over_frequency")
        valid = np.all(np.isfinite(bundle.W1x), axis=2)
        np.testing.assert_allclose(bundle.W1x[valid].sum(axis=1), 1)
        fvalid = np.all(np.isfinite(bundle.F1), axis=2)
        np.testing.assert_allclose(bundle.F1[fvalid].sum(axis=1), 1)
        self.assertEqual(bundle.settings["width_conditioning"], "interval_count")
        self.assertEqual(bundle.settings["amplitude_conditioning"], "crossing_endpoint")

    def test_weighted_median_and_undefined_error_reference(self):
        self.assertEqual(distribution_median([3, 1, 2], [.1, .1, .8]), 2)
        self.assertTrue(np.isnan(distribution_median([], [])))
        self.assertTrue(np.isnan(normalized_error(1, 0, 0)))

    def test_all_intervals_including_reversals_enter_frequency_measurement(self):
        np.testing.assert_allclose(measure_crossing_frequencies([0, .001, .003]), [1000, 500])
        with self.assertRaises(ValueError):
            measure_crossing_frequencies([0, 0])
        widths, directions, durations = measure_width_intervals(Timeseries("flat", time=[0, 1], data=[.5, .5]), [.1, .2], [1, -1])
        np.testing.assert_array_equal(widths, [0])
        np.testing.assert_array_equal(directions, [-1])
        np.testing.assert_allclose(durations, [.1])

    def test_native_DAC_does_not_emit_at_opposite_same_level_recrossings(self):
        for factory in [ideal_adc, make_dac]:
            for sign in [1, -1]:
                with self.subTest(adc=factory.__name__, direction=sign):
                    adc = factory()
                    q = adc.dp.lsb_V
                    base = float(adc.comps.dac.out_vals_V[7])
                    time = np.array([0, .01, .02, .03, .04, .05, .06, .07])
                    values = base + sign * q * np.array([0, 0, 1.5, .9, 1.1, .9, 1.1, -.5])
                    run = run_adc(adc, Timeseries("recross", time=time, data=values, f_Hz=100000), fs_Hz=100000, progress=False)
                    events = run.get_eb_tx_s()
                    directions = run.get_eb_dirs()
                    keep = events > .01  # Exclude initialization, not any turnaround event.
                    np.testing.assert_array_equal(directions[keep], [sign, -sign])
                    self.assertFalse(np.any((events[keep] > .025) & (events[keep] < .06)))

    def test_mock_DAC_fast_timing_removes_the_reproduced_slow_ramp_burst(self):
        adc = make_dac()
        slope = -2.3281500688904004
        _, events, directions = _simulate(adc, .85, slope, .007, 500_000, .001, 1170002066, False, 10000)
        self.assertGreater(len(events), 1)
        np.testing.assert_array_equal(directions, -1)
        self.assertGreater(np.diff(events).min(), .25 * adc.dp.lsb_V / abs(slope))

    def test_positive_frequency_distribution_can_have_sigma_greater_than_mean(self):
        values, mass = np.array([1000., 49000.]), np.array([.9, .1])
        self.assertAlmostEqual(distribution_mean(values, mass), 5800)
        self.assertAlmostEqual(distribution_sigma(values, mass), 14400)
        self.assertTrue(np.all(values > 0))


if __name__ == "__main__":
    unittest.main()
