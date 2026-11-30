"""DC characterization against analytic retention and known interval excursions."""

import unittest
import numpy as np
from adc.adc import LC_ADC, DesignParameters, RES_GEN_TYPE
from signals.generator import generate_hold, generate_triangle, generate_linear_probe, SIGNAL_SOURCE_KEY
from model.level_observation import ProbeResult, run_level_probe, measure_level_intervals
from model.level_characterization import characterize_levels, initial_decay_velocity, solve_width_decay, ramp_cell_rates
from model.level_prediction import cancellation_curve, predict_dc, predict_local_level_metrics, predict_up_rate, predict_probe_duration
from model.matrices import DatasetPMF, compute_D1


def make_adc(kind):
    return LC_ADC("level_test", DesignParameters(res_gen_type=kind, lsb_range_b=5, cmp_tau_s=0., loop_delay_s=0., max_noise_V=0., lvl_discharge_V_s=1., e_l_discharge_tau_s=np.inf if kind == RES_GEN_TYPE.OFFSET_INJ else .1), verbose=False)


class LevelCharacterizationTests(unittest.TestCase):
    def test_retention_traces_follow_physics_and_have_unique_endpoint(self):
        for kind in (RES_GEN_TYPE.RETURN_TO_VM, RES_GEN_TYPE.OFFSET_INJ, RES_GEN_TYPE.DAC_BASED_RES):
            with self.subTest(kind=kind):
                observation = run_level_probe(make_adc(kind), generate_hold(.5, .017), 50_000, feedback=False)
                self.assertEqual(len(observation.time_s), 851)
                self.assertTrue(np.all(np.diff(observation.time_s) > 0))
                self.assertEqual(observation.time_s[-1], .017)
                initial = observation.level_V[0]
                expected = initial * np.exp(-observation.time_s / .1) if kind == RES_GEN_TYPE.RETURN_TO_VM else initial - observation.time_s if kind == RES_GEN_TYPE.OFFSET_INJ else np.full_like(observation.time_s, initial)
                np.testing.assert_allclose(observation.level_V, expected, atol=2e-13)
                velocity = -initial / .1 if kind == RES_GEN_TYPE.RETURN_TO_VM else -1. if kind == RES_GEN_TYPE.OFFSET_INJ else 0.
                self.assertAlmostEqual(initial_decay_velocity(observation), velocity, delta=1e-5)
                self.assertEqual(len(observation.events_s), 0)

    def test_relative_width_excludes_level_reset_jumps(self):
        time = np.arange(11, dtype=float) / 10
        level = .5 - time
        level[4:] += .4
        level[8:] += .4
        refresh = np.zeros(11, dtype=bool)
        refresh[[4, 8]] = True
        observation = ProbeResult(time, np.full(11, .5), level, refresh, np.array([.2, .6, 1.]), np.ones(3))
        metrics = measure_level_intervals(observation, 0.)
        np.testing.assert_allclose(metrics["width_V"], [.4, .4])
        self.assertAlmostEqual(metrics["drift_interpolated_time_fraction"], .2)

    def test_dc_width_agrees_with_known_offset_injection_step(self):
        adc = make_adc(RES_GEN_TYPE.OFFSET_INJ)
        observation = run_level_probe(adc, generate_hold(.5, .3), 50_000)
        metrics = measure_level_intervals(observation, .02)
        self.assertGreater(len(metrics["width_V"]), 5)
        np.testing.assert_allclose(metrics["width_V"], adc.dp.lsb_V, atol=2.1e-5)

    def test_heldout_decay_interpolation_and_unavailable_direction(self):
        artifact, recordings = characterize_levels(make_adc(RES_GEN_TYPE.RETURN_TO_VM), [.2, .5, .8], duration_s=.15, decay_duration_s=.02, repetitions=1)
        for voltage in (.35, .65):
            measured = run_level_probe(make_adc(RES_GEN_TYPE.RETURN_TO_VM), generate_hold(voltage, .02), feedback=False)
            self.assertAlmostEqual(float(cancellation_curve(artifact, voltage)), initial_decay_velocity(measured), delta=1e-8)
        dc = predict_dc(artifact, [.35, .65])
        self.assertTrue(np.all(np.isnan(dc["width_mean_V"][:, 1])))
        self.assertTrue(np.isnan(cancellation_curve(artifact, .9)))
        before = artifact.velocity_V_s.copy()
        recordings[0]["free_decay"].level_V[:] = 123.
        np.testing.assert_array_equal(artifact.velocity_V_s, before)
        D1 = DatasetPMF(np.array([.35, .65]), np.array([-10., 0.]), np.array([[.25, .25], [.25, .25]]), 1., 1.)
        prediction = predict_local_level_metrics(artifact, D1)
        self.assertAlmostEqual(prediction["unsupported_time"], .5)
        self.assertEqual(prediction["directional_rate_Hz"][1], 0.)
        self.assertIsNone(prediction["directional_width_mean_V"][1])

    def test_two_slope_solve_recovers_width_and_decay_and_predicts_linearity(self):
        width, velocity = .03, -2.
        dc_rate, slope = -velocity / width, 1.
        reference_rate = dc_rate + slope / width
        artifact, diagnostics = solve_width_decay(np.array([.5]), np.array([dc_rate]), np.array([reference_rate]), slope, dc_up_counts=np.array([90]), ramp_up_counts=np.array([200]))
        self.assertTrue(diagnostics["identifiable"][0])
        self.assertAlmostEqual(artifact.width_mean_V[0, 0], width, delta=1e-12)
        self.assertAlmostEqual(artifact.velocity_V_s[0], velocity, delta=1e-12)
        # The model must reproduce the DC rate and extrapolate linearly.
        self.assertAlmostEqual(float(predict_up_rate(artifact, 0.)[0]), dc_rate, delta=1e-12)
        self.assertAlmostEqual(float(predict_up_rate(artifact, 2.)[0]), dc_rate + 2 / width, delta=1e-12)
        self.assertAlmostEqual(float(cancellation_curve(artifact, .5)), velocity, delta=1e-12)
        # Near-cancellation probe planning is frozen from the artifact alone.
        two_cells, two_diagnostics = solve_width_decay(np.array([.4, .6]), np.array([dc_rate, dc_rate]), np.array([reference_rate, reference_rate]), slope)
        plan = predict_probe_duration(two_cells, .8 * velocity, target_events=10, max_duration_s=100.)
        self.assertGreater(plan["predicted_events_per_sweep"], 0)
        self.assertLess(plan["duration_s"], 100.)
        self.assertAlmostEqual(plan["duration_s"], 10. * plan["sweep_time_s"] / plan["predicted_events_per_sweep"], delta=1e-12)
        below = predict_probe_duration(two_cells, 1.2 * velocity, target_events=10, max_duration_s=100.)
        self.assertEqual(below["predicted_events_per_sweep"], 0)
        self.assertEqual(below["duration_s"], 100.)

    def test_two_slope_solve_marks_degenerate_cells_unidentifiable(self):
        artifact, diagnostics = solve_width_decay(np.array([.2, .5, .8]), np.array([0., 50., 50.]), np.array([80., 40., 150.]), 1.)
        np.testing.assert_array_equal(diagnostics["identifiable"], [False, False, True])
        self.assertTrue(np.isnan(artifact.width_mean_V[0, 0]))
        self.assertTrue(np.isnan(artifact.width_mean_V[1, 0]))
        self.assertAlmostEqual(artifact.width_mean_V[2, 0], 1. / 100.)
        # Missing cells must not silently become zero rate.
        self.assertTrue(np.isnan(predict_up_rate(artifact, 2.)[0]))

    def test_ramp_cell_rates_use_dwell_time_and_directions(self):
        time = np.arange(11, dtype=float)
        observation = ProbeResult(time, .1 + .1 * time, np.zeros(11), np.zeros(11, dtype=bool), np.array([.5, 1., 2., 6., 8.]), np.array([1, 1, -1, 1, -1]))
        rates = ramp_cell_rates(np.array([.25, .75]), 1., [observation])
        np.testing.assert_allclose(rates["dwell_s"], [.5, .5])
        np.testing.assert_array_equal(rates["counts"], [[2, 1], [1, 1]])
        np.testing.assert_allclose(rates["up_rate_Hz"], [4., 2.])
        np.testing.assert_allclose(rates["down_rate_Hz"], [2., 2.])

    def test_slow_triangle_units_and_pmf(self):
        signal = generate_triangle(2., .15, .85, periods_n=2)
        np.testing.assert_allclose(abs(np.diff(signal.data) / np.diff(signal.time)), 2.8, atol=1e-10)
        self.assertEqual(signal.time[-1], 1.)
        self.assertEqual(signal.params[SIGNAL_SOURCE_KEY]["generator"], "generate_triangle")
        pmf = compute_D1(signal, np.linspace(.15, .85, 141), [-2.8, 0., 2.8])
        self.assertAlmostEqual(pmf.coverage, 1.)
        np.testing.assert_allclose(pmf.D1.sum(axis=0), [.5, 0., .5], atol=1e-12)
        ramp = generate_linear_probe(.85, -2., .35)
        self.assertAlmostEqual(ramp.data[-1], .15)


if __name__ == "__main__":
    unittest.main()
