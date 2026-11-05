"""Formatting checks use synthetic scalars only: no ADC simulations or caches."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model.conditioned import ConditionedComparison
from model.conditioned_plots import TABLE_SECTIONS, comparison_table_rows, format_pair, format_secondary, format_value, format_reference_error, plot_conditioned_comparison, print_comparison, signal_header_lines


def example_comparisons():
    metrics = {
        "average_power_W": 2e-6, "sigma_power_W": .5e-6,
        "median_power_W": 1.5e-6,
        "average_crossing_rate_Hz": 1000, "slope_asymmetry": .02,
        "mean_crossing_frequency_Hz": 1200, "median_crossing_frequency_Hz": 1100, "sigma_crossing_frequency_Hz": 100,
        "mean_event_rate_Hz": 1000, "median_event_rate_Hz": 900, "sigma_event_rate_Hz": 80,
        "average_level_width_V": .004, "sigma_level_width_V": .0002,
        "median_level_width_V": .0039,
        "positive_level_width_V": .0012, "negative_level_width_V": .0045,
        "positive_median_level_width_V": .0011, "negative_median_level_width_V": .0044,
        "directional_width_difference_V": -.0033, "normalized_width_asymmetry": -.825,
        "crossing_drift": .01, "drift_rate_levels_s": 10, "drift_rate_V_s": .04,
        "input_endpoint_change_V": .0001,
    }
    comparisons = {}
    for name in ["ECG", "GSR", "Sine"]:
        metadata = {"duration_s": .3, "reconstruction_step_V": .004}
        if name == "Sine":
            metadata.update(frequency_Hz=10, periods=3)
        comparisons[name] = ConditionedComparison("fixture", name, dict(metrics), dict(metrics), {"width_supported_time": .95, "power_supported_time": 1}, {}, metadata=metadata, unweighted=dict(metrics))
    return comparisons


class ConditionedFormattingTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_absolute_relative_and_directional_values_share_cells(self):
        self.assertEqual(format_pair(.0012, .0045, 1e3), "1.20 / 4.50")
        self.assertEqual(format_secondary(.0002, .1, 1e3), "0.200 (10.0%)")
        self.assertEqual(format_secondary(.04, 10, 1e3, 1, ""), "40.0 (10.0)")
        self.assertEqual(format_secondary(.000003327, .000823, 1e6, digits=2), "3.3 (0.082%)")

    def test_significant_digits_are_fixed_per_row_including_trailing_zeros(self):
        for value, text in [(1.2, "1.20"), (.2, "0.200"), (10, "10.0"), (1000, "1.00e+03"), (9.999, "10.0")]:
            self.assertEqual(format_value(value), text)
        self.assertEqual(format_value(1.256, digits=2), "1.3")

    def test_categories_and_single_uniform_reference_column(self):
        rows = comparison_table_rows(example_comparisons())
        self.assertEqual([label for label, values in rows if values is None], ["Power", "Crossing activity — inter-crossing frequency (F1)", "Crossing activity — event rate (R1)", "Distortion — crossing widths", "Drift"])
        self.assertTrue(all(len(values) == 13 for _, values in rows if values is not None))
        labels = [label for label, _ in rows]
        self.assertIn("μ(P) [µW]", labels)
        self.assertIn("η(P) [µW]", labels)
        self.assertIn("σ(P) [µW]", labels)
        self.assertIn("μ(w) [mV]", labels)
        self.assertIn("η(w) [mV]", labels)
        self.assertIn("μ(w↑) / μ(w↓) [mV]", labels)
        self.assertIn("η(w↑) / η(w↓) [mV]", labels)
        self.assertIn("Δw [µV] (%w)", labels)
        self.assertIn("μ(fₓ) [kHz]", labels)
        self.assertIn("σ(fₓ) [kHz]", labels)
        for label in ["μ(r) [kHz]", "η(r) [kHz]", "σ(r) [kHz]"]:
            self.assertIn(label, labels)
        self.assertFalse(any("boundary check" in label or "N/T" in label for label in labels))
        self.assertFalse(any("time" in label for label in labels))
        self.assertFalse(any("slope asymmetry" in label for label in labels))
        self.assertFalse(any("normalized" in label for label in labels))

    def test_signal_properties_belong_to_the_grouped_header(self):
        comparison = example_comparisons()["Sine"]
        lines = signal_header_lines(comparison)
        self.assertIn("D1 slope asymmetry: 2.00 pp", lines)
        self.assertIn("Duration: 0.300 s", lines)
        self.assertIn("Endpoint ΔV: 0.100 mV", lines)
        self.assertIn("10.0 Hz · 3.00 periods", lines)
        self.assertFalse(any(row["metric"] == "slope_asymmetry" for row in comparison.rows()))

    def test_plot_has_merged_signal_headers_and_only_one_uniform_header(self):
        comparisons = example_comparisons()
        before = deepcopy(comparisons)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig, ax = plot_conditioned_comparison("fixture", comparisons)
            fig.canvas.draw()
        self.assertFalse(any("Glyph" in str(warning.message) for warning in caught))
        texts = [text.get_text() for text in ax.texts]
        self.assertEqual(texts.count("𝒰\nUniform"), 1)
        for name in comparisons:
            self.assertEqual(texts.count(name), 1)
        self.assertEqual(texts.count("Model"), 3)
        self.assertEqual(texts.count("t-domain"), 3)
        self.assertEqual(texts.count("Error (%)"), 3)
        self.assertEqual(texts.count("𝒰\nError (%)"), 3)
        self.assertIn("1.20", texts)  # 1200 Hz displayed as kHz, not rescaled analysis.
        self.assertIn("1.20 / 4.50", texts)
        self.assertIn("-3.3e+03\n(-82%)", texts)
        self.assertIn("40.0\n(10.0)", texts)  # Existing drift values, no renormalization.
        positions = {text.get_text(): text.get_position()[0] for text in ax.texts if text.get_text() in comparisons}
        self.assertLess(positions["Sine"], positions["ECG"])
        self.assertLess(positions["ECG"], positions["GSR"])
        for name in comparisons:
            self.assertEqual(comparisons[name].predicted, before[name].predicted)
            self.assertEqual(comparisons[name].empirical, before[name].empirical)
        # Name and signal-info cells span both method columns, not separate tables.
        widths = [patch.get_width() for patch in ax.patches]
        self.assertGreaterEqual(sum(abs(width - .65 / 3) < 1e-12 for width in widths), 6)

    def test_console_uses_the_same_grouped_layout(self):
        stream = StringIO()
        with redirect_stdout(stream):
            print_comparison("fixture", example_comparisons())
        text = stream.getvalue()
        self.assertEqual(text.count("Model"), 5)  # Headers, matrix description, error definition.
        self.assertEqual(text.count("t-domain"), 6)
        self.assertIn("μ(P) [µW]", text)
        self.assertIn("1.20 / 4.50", text)
        self.assertIn("10.0 Hz · 3.00 periods", text)
        self.assertIn("𝒰 Error (%)", text)
        self.assertLess(text.index("D1 slope asymmetry"), text.index("\nPower\n"))

    def test_reference_errors_use_the_requested_denominators(self):
        comparison = example_comparisons()["Sine"]
        comparison.predicted.update(average_power_W=3e-6, mean_crossing_frequency_Hz=1000, sigma_crossing_frequency_Hz=150, average_level_width_V=.005, median_level_width_V=.0045, drift_rate_V_s=.04)
        comparison.empirical.update(average_power_W=2e-6, mean_crossing_frequency_Hz=800, sigma_crossing_frequency_Hz=100, average_level_width_V=.004, median_level_width_V=.0035, drift_rate_V_s=.02)
        rows = {row["metric"]: row for row in comparison.rows()}
        self.assertAlmostEqual(rows["average_power_W"]["reference_error"], .5)
        self.assertAlmostEqual(rows["mean_crossing_frequency_Hz"]["reference_error"], 200 / 1100)
        self.assertAlmostEqual(rows["sigma_crossing_frequency_Hz"]["reference_error"], 50 / 1100)
        self.assertAlmostEqual(rows["average_level_width_V"]["reference_error"], .25)
        self.assertAlmostEqual(rows["median_level_width_V"]["reference_error"], .25)
        self.assertAlmostEqual(rows["drift_rate_V_s"]["reference_error"], 5)
        self.assertEqual(rows["drift_rate_V_s"]["reference_error_unit"], "%w/s")

    def test_rate_errors_have_their_own_t_domain_three_sigma_reference(self):
        comparison = example_comparisons()["Sine"]
        comparison.empirical.update(mean_event_rate_Hz=600, median_event_rate_Hz=500, sigma_event_rate_Hz=50)
        comparison.predicted.update(mean_event_rate_Hz=750, median_event_rate_Hz=650, sigma_event_rate_Hz=200)
        rows = {row["metric"]: row for row in comparison.rows()}
        for key in ["mean_event_rate_Hz", "median_event_rate_Hz", "sigma_event_rate_Hz"]:
            self.assertAlmostEqual(rows[key]["reference"], 750)
            self.assertAlmostEqual(rows[key]["reference_error"], .2)
            self.assertAlmostEqual(rows[key]["uniform_reference_error"], (comparison.unweighted[key] - comparison.empirical[key]) / 750)
        self.assertEqual(rows["mean_crossing_frequency_Hz"]["reference"], 1500)
        self.assertNotIn("average_crossing_rate_Hz", rows)  # Internal drift input, not another reported metric.

    def test_both_errors_use_two_significant_digits_and_the_same_reference(self):
        comparison = example_comparisons()["Sine"]
        comparison.predicted["mean_crossing_frequency_Hz"] = 1000
        comparison.empirical.update(mean_crossing_frequency_Hz=800, sigma_crossing_frequency_Hz=100)
        spec = TABLE_SECTIONS[1][1][0]
        self.assertEqual(format_reference_error(comparison, spec), "18")
        self.assertEqual(format_reference_error(comparison, spec, uniform=True), "36")
        rows = {row["metric"]: row for row in comparison.rows()}
        self.assertAlmostEqual(rows["mean_crossing_frequency_Hz"]["uniform_reference_error"], 400 / 1100)
        self.assertEqual(rows["mean_crossing_frequency_Hz"]["unit"], "kHz")
        self.assertEqual(rows["mean_crossing_frequency_Hz"]["scale"], 1e-3)
        self.assertEqual(comparison.empirical["mean_crossing_frequency_Hz"], 800)

    def test_uniform_errors_are_relative_to_each_signals_t_domain(self):
        comparisons = example_comparisons()
        comparisons["ECG"].empirical["average_power_W"] = 1e-6
        rows = dict(comparison_table_rows(comparisons))
        cells = rows["μ(P) [µW]"]
        self.assertEqual(cells[0], "2.00")
        self.assertEqual(cells[4], "0.0")  # Uniform vs Sine's 2 µW.
        self.assertEqual(cells[8], "1.0e+02")  # Same uniform vs ECG's 1 µW.

    def test_cannot_mix_ADCs_in_a_single_table(self):
        comparisons = example_comparisons()
        comparisons["Sine"].adc_name = "other"
        with self.assertRaises(ValueError):
            comparison_table_rows(comparisons)


if __name__ == "__main__":
    unittest.main()
