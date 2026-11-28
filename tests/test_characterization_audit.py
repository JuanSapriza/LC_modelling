"""Exact-recording closure and counterexamples to finite-record weighting assumptions."""

import unittest
import numpy as np
from adc.adc import LC_ADC, DesignParameters, RES_GEN_TYPE
from adc.power import PowerParameters
from model.matrices import CharacterizationBundle, DatasetPMF, characterize_adc, interval_histogram, rate_matrix
from model.characterization_audit import audit_bundle, audit_exposure_candidate
from model.exposure_diagnostic import characterize_exposure, predict_exposure
from model.weighting import weighted_widths, extract_width_metrics


class CharacterizationAuditTests(unittest.TestCase):
    def test_exposure_candidate_preserves_counts_and_actual_output_directions(self):
        bundle = CharacterizationBundle("fixture", np.array([.25, .75]), np.array([1., 2.]), np.array([.01, .59]), None, None, np.zeros(2), frequency_bins_Hz=np.array([1 / .59, 100.]))
        recording = dict(start_V=0., slope_V_s=1., settling_time_s=0., end_s=1., input_time_s=np.array([0., 1.]), input_values_V=np.array([0., 1.]), events_s=np.array([.19, .2, .79]), directions=np.array([-1, 1, -1]))
        artifact = characterize_exposure(bundle, [recording])
        D1 = DatasetPMF(bundle.amplitude_bins_V, bundle.derivative_bins_V_s, np.array([[.5, 0], [.5, 0]]), 1., 1.)
        # Prediction is detached from recordings, including direction labels.
        recording["events_s"][:] = 0
        recording["directions"][:] = 1
        prediction = predict_exposure(artifact, D1)
        np.testing.assert_allclose(prediction["width_mass_Hz"].sum(axis=0), [1, 1])
        np.testing.assert_allclose(prediction["directional_event_rates_Hz"], [1, 2])
        self.assertAlmostEqual(prediction["supported_time"], 1)

    def test_observer_captures_the_same_realizations_without_changing_matrices(self):
        adc = LC_ADC("audit_fixture", DesignParameters(res_gen_type=RES_GEN_TYPE.DAC_BASED_RES, lsb_range_b=5, cmp_tau_s=0, loop_delay_s=0, max_noise_V=.0001), verbose=False, power_parameters=PowerParameters(idle_power_W=(1e-6, 1e-6), crossing_energy_J=1e-9))
        options = dict(amplitude_bins_V=[.2, .4, .6, .8], derivative_bins_V_s=[-20., 0., 20.], simulation_frequency_Hz=50_000, runs_n=2, full_scale_V=[.1, .9], dc_values_V=[.5], dc_max_duration_s=.002, frequency_bins_n=129, power_bins_n=129)
        plain = characterize_adc(adc, **options)
        recordings = []
        observed = characterize_adc(adc, observation_callback=lambda **record: recordings.append(record), **options)
        for name in ("W1x", "W1xs", "F1", "R1", "C1", "P", "power_histogram"):
            np.testing.assert_array_equal(getattr(plain, name), getattr(observed, name))
        self.assertEqual(len(recordings), len(observed.settings["noise_seeds"]))
        self.assertEqual([record["seed"] for record in recordings], observed.settings["noise_seeds"])
        result = audit_bundle(observed, recordings)
        self.assertLess(result["maximum_ramp_width_identity_error_V"], 1e-12)
        pooled = result["rows"][-1]
        for statistic in ("mean", "sigma"):
            self.assertAlmostEqual(pooled["power"]["same_bins"][statistic], pooled["power"]["predicted"][statistic], places=14)
        candidate = audit_exposure_candidate(observed, recordings)
        self.assertEqual(len(candidate["rows"]), 3)
        same_record = candidate["rows"][0]
        self.assertAlmostEqual(same_record["supported_time"], 1)
        for statistic in ("mean", "median", "sigma"):
            self.assertAlmostEqual(same_record["width"]["candidate"][statistic], same_record["width"]["observed_same_bins"][statistic], places=12)

    def test_endpoint_interval_duration_is_not_geometric_cell_dwell(self):
        # A 1 V/s ramp spends .5 s in each cell. Its complete intervals have
        # endpoints .2 and .79 V, with durations .01 and .59 s respectively.
        amplitudes, durations = np.array([.2, .79]), np.array([.01, .59])
        centers, W, _ = interval_histogram(amplitudes, [0, 0], durations, [.25, .75], 1, [.01, .59])
        C = rate_matrix(amplitudes, [0, 0], durations, [.25, .75], 1)
        predicted = weighted_widths(np.array([[.5], [.5]]), C, W, centers, np.array([1.]))
        mean, _ = extract_width_metrics(predicted)
        self.assertAlmostEqual(mean, 2 / (1 / .01 + 1 / .59))
        self.assertGreater(abs(mean - durations.mean()), .25)
        # Duration occupancy of endpoint-assigned intervals reconstructs counts,
        # but it is an observation-derived diagnostic, not a valid input PMF.
        diagnostic = weighted_widths((durations / durations.sum())[:, None], C, W, centers, np.array([1.]))
        self.assertAlmostEqual(extract_width_metrics(diagnostic)[0], durations.mean())


if __name__ == "__main__":
    unittest.main()
