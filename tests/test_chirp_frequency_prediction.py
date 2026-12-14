"""Checks for matrix-only frequency prediction and independent-grid occupancy."""

import unittest
import numpy as np

from model import chirp_prediction


def metrics(sample):
    """Run the shared statistics on one matrix sample."""
    return chirp_prediction.weighted_metrics(sample["values"], sample["weights"], sample["coverage"])


class FrequencyPredictionTests(unittest.TestCase):
    def test_interval_and_time_conditioning(self):
        W1                  = [[np.array([.5, .5])]]
        values, F1, R1, C1 = chirp_prediction.frequency_matrices(W1, 1, [-.5, 0], [[np.array([.25, .75, 1.25])]], [500], [[None]])
        np.testing.assert_allclose(values, [[[1000, 500]]])
        np.testing.assert_allclose(R1, [[[1 / 3, 2 / 3]]])
        self.assertAlmostEqual(C1[0, 0], 2000 / 3)
        time_sample  = chirp_prediction.matrix_samples([[1]], values, R1)
        event_sample = chirp_prediction.matrix_samples([[1]], values, F1, C1)
        self.assertAlmostEqual(metrics(time_sample)["mean"], 2000 / 3)
        self.assertAlmostEqual(metrics(event_sample)["mean"], 750)

    def test_zero_width_uses_positive_edge_for_both_directions(self):
        W1                  = [[np.array([1.0]), np.array([1.0])]]
        edges               = [[np.array([.4, -.3]), np.array([-.4, .3])]]
        values, F1, R1, C1 = chirp_prediction.frequency_matrices(W1, 1, [-1], edges, [-3, 3], [[None, None]])
        np.testing.assert_allclose(values, [[[10], [10]]])
        np.testing.assert_allclose(C1, [[10, 10]])

    def test_no_crossings_preserve_zero_rate_time(self):
        W1                  = [[np.array([1.0]), None]]
        values, F1, R1, C1 = chirp_prediction.frequency_matrices(W1, 1, [0], [[np.array([.5, 1.5]), None]], [10, 20], [[None, "no crossings"]])
        time_sample         = chirp_prediction.matrix_samples([[.25, .75]], values, R1)
        event_sample        = chirp_prediction.matrix_samples([[.25, .75]], values, F1, C1)
        time_metrics        = metrics(time_sample)
        self.assertEqual(time_sample["coverage"], 1)
        self.assertAlmostEqual(time_metrics["mean"], 2.5)
        self.assertAlmostEqual(time_metrics["median"], 0)
        self.assertAlmostEqual(time_metrics["sigma"], np.sqrt(18.75))
        self.assertAlmostEqual(metrics(event_sample)["mean"], 10)

    def test_missing_support_is_not_zero_rate(self):
        values, F1, R1, C1 = chirp_prediction.frequency_matrices([[None]], 1, [0], [[None]], [10], [["mixed crossings"]])
        sample             = chirp_prediction.matrix_samples([[1]], values, R1)
        self.assertEqual(sample["coverage"], 0)
        self.assertTrue(np.isnan(metrics(sample)["mean"]))

    def test_excluded_cells_carry_no_weight_and_do_not_reduce_coverage(self):
        values, F1, R1, C1 = chirp_prediction.frequency_matrices([[np.array([1.0]), None]], 1, [0], [[np.array([.5, 1.5]), None]], [10, 20], [[None, "mixed crossings"]])
        missing            = chirp_prediction.matrix_samples([[.25, .75]], values, R1)
        excluded           = chirp_prediction.matrix_samples([[.25, .75]], values, R1, excluded=[[False, True]])
        self.assertAlmostEqual(missing["coverage"], .25)
        self.assertTrue(np.isnan(metrics(missing)["mean"]))
        self.assertEqual(excluded["coverage"], 1)
        self.assertAlmostEqual(excluded["excluded_mass"], .75)
        self.assertAlmostEqual(metrics(excluded)["mean"], 10)

    def test_crossing_distribution_weights_cells_by_their_rates(self):
        values      = np.array([[[100.0], [200.0]]])
        probability = np.ones_like(values)
        rates       = values[..., 0]
        occupancy   = np.array([[.5, .5]])
        time        = chirp_prediction.matrix_samples(occupancy, values, probability)
        crossings   = chirp_prediction.matrix_samples(occupancy, values, probability, rates)
        self.assertAlmostEqual(metrics(time)["mean"], np.sum(occupancy * rates))
        self.assertAlmostEqual(metrics(crossings)["mean"], 500 / 3)

    def test_unequal_grids_split_mass_equally_and_conserve_it(self):
        source    = [-np.inf, 0, np.inf]
        target    = [-np.inf, -1, 0, 2, np.inf]
        occupancy = np.array([[.1, .2], [.3, .4]])
        mapped    = chirp_prediction.remap_occupancy(occupancy, source, source, target, target)
        expected  = np.repeat(np.repeat(occupancy / 4, 2, axis=0), 2, axis=1)
        np.testing.assert_allclose(mapped, expected)
        self.assertAlmostEqual(mapped.sum(), 1)
        restored = chirp_prediction.remap_occupancy(mapped, target, target, source, source)
        np.testing.assert_allclose(restored, occupancy)

    def test_identity_remap_and_common_power_metrics(self):
        edges     = [-np.inf, 0, 1, np.inf]
        occupancy = np.full((3, 3), 1 / 9)
        powers    = np.arange(9).reshape(3, 3)
        mapped    = chirp_prediction.remap_occupancy(occupancy, edges, edges, edges, edges)
        sample    = chirp_prediction.matrix_samples(mapped, powers)
        expected  = chirp_prediction.power_metrics(occupancy, powers)[0]
        self.assertEqual(metrics(sample), expected)
