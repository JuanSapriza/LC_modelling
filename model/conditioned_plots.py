"""Presentation only: precomputed scalars, explicit precision, and reference errors."""

import numpy as np
from matplotlib.patches import Rectangle
from figures.format import paper


TABLE_SECTIONS = [
    ("Power — errors: % of TD σ(P)", [
        {"label": "μ(P) [µW]", "key": "average_power_W", "scale": 1e6},
        {"label": "η(P) [µW]", "key": "median_power_W", "scale": 1e6},
        {"label": "σ(P) [µW]", "key": "sigma_power_W", "scale": 1e6},
    ]),
    ("Crossing activity — inter-crossing frequency (F1); errors: % of TD σ(fₓ)", [
        {"label": "μ(fₓ) [kHz]", "key": "mean_crossing_frequency_Hz", "scale": 1e-3},
        {"label": "η(fₓ) [kHz]", "key": "median_crossing_frequency_Hz", "scale": 1e-3},
        {"label": "σ(fₓ) [kHz]", "key": "sigma_crossing_frequency_Hz", "scale": 1e-3},
    ]),
    ("Crossing activity — event rate (R1); errors: % of TD σ(r)", [
        {"label": "μ(r) [kHz]", "key": "mean_event_rate_Hz", "scale": 1e-3},
        {"label": "η(r) [kHz]", "key": "median_event_rate_Hz", "scale": 1e-3},
        {"label": "σ(r) [kHz]", "key": "sigma_event_rate_Hz", "scale": 1e-3},
    ]),
    ("Distortion — crossing widths; errors: % of TD μ(w)", [
        {"label": "μ(w) [mV]", "key": "average_level_width_V", "scale": 1e3},
        {"label": "η(w) [mV]", "key": "median_level_width_V", "scale": 1e3},
        {"label": "σ(w) [mV]", "key": "sigma_level_width_V", "scale": 1e3},
    ]),
    ("Drift — width-referenced errors (units below)", [
        {"label": "μ(w↑) / μ(w↓) [mV]", "key": "positive_level_width_V", "pair": "negative_level_width_V", "scale": 1e3},
        {"label": "η(w↑) / η(w↓) [mV]", "key": "positive_median_level_width_V", "pair": "negative_median_level_width_V", "scale": 1e3},
        {"label": "Δw [µV] (%w)", "key": "directional_width_difference_V", "secondary": "normalized_width_asymmetry", "scale": 1e6, "digits": 2},
        {"label": "Drift/s [mV/s] (levels/s)", "key": "drift_rate_V_s", "secondary": "drift_rate_levels_s", "scale": 1e3, "secondary_scale": 1, "suffix": ""},
        {"label": "Drift/crossing [% nominal level]", "key": "crossing_drift", "scale": 100},
    ]),
]


def ordered_comparisons(comparisons):
    names = [name for name in ("Sine", "ECG", "GSR") if name in comparisons]
    names.extend(name for name in comparisons if name not in names)
    return {name: comparisons[name] for name in names}


def format_value(value, scale=1.0, digits=3):
    if not np.isfinite(value):
        return "N/A"
    number = float(f"{value * scale:.{digits}g}")
    if number == 0:
        return "0." + "0" * (digits - 1)
    exponent = int(np.floor(np.log10(abs(number))))
    if exponent >= digits or exponent < -3:
        return f"{number:.{digits - 1}e}"
    return f"{number:.{max(0, digits - 1 - exponent)}f}"


def format_pair(positive, negative, scale=1.0, digits=3):
    return f"{format_value(positive, scale, digits)} / {format_value(negative, scale, digits)}"


def format_secondary(value, secondary, scale=1.0, secondary_scale=100.0, suffix="%", digits=3):
    extra = format_value(secondary, secondary_scale, digits)
    return f"{format_value(value, scale, digits)} ({extra + suffix if np.isfinite(secondary) else extra})"


def format_metric(metrics, spec):
    primary = metrics.get(spec["key"], np.nan)
    scale, digits = spec.get("scale", 1), spec.get("digits", 3)
    if "pair" in spec:
        return format_pair(primary, metrics.get(spec["pair"], np.nan), scale, digits)
    if "secondary" in spec:
        return format_secondary(primary, metrics.get(spec["secondary"], np.nan), scale, spec.get("secondary_scale", 100), spec.get("suffix", "%"), digits)
    return format_value(primary, scale, digits)


def metric_sections(metrics):
    return [(name, [(spec["label"], format_metric(metrics, spec)) for spec in specs]) for name, specs in TABLE_SECTIONS]


def format_error(value):
    """Signed percentage with one decimal; rounded zeros have no sign or suffix."""
    if not np.isfinite(value):
        return "N/A"
    percent = float(f"{value * 100:.1f}")
    return f"{percent:+.1f}%" if percent != 0 else "0.0"


def format_reference_error(comparison, spec, *, uniform=False):
    field = "uniform_reference_error" if uniform else "reference_error"
    errors = {row["metric"]: row[field] for row in comparison.rows()}
    if "pair" in spec:
        return f"{format_error(errors.get(spec['key'], np.nan))} / {format_error(errors.get(spec['pair'], np.nan))}"
    return format_error(errors.get(spec["key"], np.nan))


def signal_header_lines(comparison):
    metadata = comparison.metadata
    duration = metadata.get("duration_s", np.nan)
    if not np.isfinite(duration) and "D1_W" in comparison.arrays:
        duration = comparison.arrays["D1_W"].duration_s
    lines = [
        f"D1 slope asymmetry: {format_value(comparison.predicted.get('slope_asymmetry', np.nan), 100)} pp",
        f"Duration: {format_value(duration)} s",
        f"Endpoint ΔV: {format_value(comparison.empirical.get('input_endpoint_change_V', np.nan), 1e3)} mV",
    ]
    if "periods" in metadata:
        lines.append(f"{format_value(metadata.get('frequency_Hz', np.nan))} Hz · {format_value(metadata['periods'])} periods")
    return lines


def comparison_table_rows(comparisons):
    comparisons = ordered_comparisons(comparisons)
    values = list(comparisons.values())
    if not values or len({comparison.adc_name for comparison in values}) != 1:
        raise ValueError("A comparison table needs signals from exactly one ADC")
    rows = []
    for category, specs in TABLE_SECTIONS:
        rows.append((category, None))
        for spec in specs:
            cells = [format_metric(values[0].unweighted, spec)]
            for comparison in values:
                cells.extend([format_metric(comparison.empirical, spec), format_metric(comparison.predicted, spec), format_reference_error(comparison, spec), format_reference_error(comparison, spec, uniform=True)])
            rows.append((spec["label"], cells))
    return rows


def coverage_notes(comparisons):
    notes = []
    for name, comparison in ordered_comparisons(comparisons).items():
        frequency = comparison.coverage.get("frequency_supported_time", np.nan)
        frequency_text = f"{frequency:.2%}" if np.isfinite(frequency) else "N/A"
        moving = comparison.coverage.get("moving_time", np.nan)
        supported_moving = comparison.coverage['width_supported_time'] / moving if moving > 0 else np.nan
        moving_text = f"{supported_moving:.2%}" if np.isfinite(supported_moving) else "N/A"
        notes.append(f"{name}: support — widths {comparison.coverage['width_supported_time']:.2%} of record ({moving_text} of nonzero-slope-bin time), F1/R1 {frequency_text}; power {comparison.coverage['power_supported_time']:.2%}.")
    return notes


def table_notes(comparisons):
    return [
        "𝒰: uniform operating-point time. Model: W1C=D1*C1*W1; F1C=D1*C1*F1; R1C=normalize(F1C/fx).",
        "Model/uniform error = 100(value − t-domain)/TD ref. Power, F1 and R1: their own TD σ, for μ, η and σ alike.",
        "Widths/directional widths/Δw: TD μ(w), not σ. Zero or unknown references give N/A; no mean-based fallback.",
        "R1 weights complete intervals by Δt; no boundary padding. σ is population spread, not a symmetric range or Gaussian fit.",
        "Drift/s error units: %w/s; drift/crossing error units: %w/crossing. Other errors: %.",
        *coverage_notes(comparisons),
    ]


def print_comparison(adc_label, comparisons):
    comparisons = ordered_comparisons(comparisons)
    rows = comparison_table_rows(comparisons)
    label_width = max(len(label) for label, _ in rows) + 2
    value_width, error_width = 20, 20
    print(f"\n{adc_label}")
    print(" " * label_width + "𝒰".center(value_width) + "".join(name.center(2 * value_width + 2 * error_width) for name in comparisons))
    headers = [signal_header_lines(comparison) for comparison in comparisons.values()]
    for index in range(max(map(len, headers))):
        print(" " * (label_width + value_width) + "".join((lines[index] if index < len(lines) else "").center(2 * value_width + 2 * error_width) for lines in headers))
    print("Metric".ljust(label_width) + "Uniform".center(value_width) + "".join("t-domain".center(value_width) + "Model".center(value_width) + "Error (% TD ref)".center(error_width) + "𝒰 Error (% TD ref)".center(error_width) for _ in comparisons))
    for label, cells in rows:
        if cells is None:
            print(f"\n{label}")
        else:
            print(label.ljust(label_width) + "".join(cell.center(error_width if index > 0 and (index - 1) % 4 >= 2 else value_width) for index, cell in enumerate(cells)))
    for note in table_notes(comparisons):
        print(note)


def _draw_cell(ax, x, top, width, height, text, *, facecolor="white", color=paper.BLACK, bold=False, left=False, fontsize=10, fontfamily=None):
    ax.add_patch(Rectangle((x, top - height), width, height, transform=ax.transAxes, facecolor=facecolor, edgecolor=paper.LIGHT_GRAY, linewidth=.5))
    options = {"fontfamily": "DejaVu Serif" if fontfamily is None else fontfamily}
    return ax.text(x + .006 if left else x + width / 2, top - height / 2, text, transform=ax.transAxes, ha="left" if left else "center", va="center", fontsize=fontsize, color=color, fontweight="bold" if bold else "normal", **options)


def plot_conditioned_comparison(adc_label, comparisons):
    comparisons = ordered_comparisons(comparisons)
    rows = comparison_table_rows(comparisons)
    fig, ax = paper.subplots(columns=2, height_in=11.0, constrained_layout=True)
    ax.set_axis_off()
    label_width, reference_width = .25, .10
    group_width = (1 - label_width - reference_width) / len(comparisons)
    widths = [group_width * .30, group_width * .30, group_width * .20, group_width * .20]
    header_heights = [.035, .115, .045]
    header_height = sum(header_heights)
    top = .97
    _draw_cell(ax, 0, top, label_width, header_height, "Metric", bold=True, left=True, facecolor=paper.VERY_LIGHT_GRAY)
    _draw_cell(ax, label_width, top, reference_width, header_height, "𝒰\nUniform", facecolor=paper.VERY_LIGHT_GRAY, fontsize=13, fontfamily="STIXGeneral")
    for index, (name, comparison) in enumerate(comparisons.items()):
        x = label_width + reference_width + index * group_width
        _draw_cell(ax, x, top, group_width, header_heights[0], name, bold=True, facecolor=paper.VERY_LIGHT_GRAY)
        _draw_cell(ax, x, top - header_heights[0], group_width, header_heights[1], "\n".join(signal_header_lines(comparison)), fontsize=9)
        for method, width, color in zip(["t-domain", "Model", "Error\n(% TD ref)", "𝒰 Error\n(% TD ref)"], widths, [paper.BLACK, paper.BLOOD_RED, paper.DARK_GRAY, paper.DARK_GRAY]):
            _draw_cell(ax, x, top - sum(header_heights[:2]), width, header_heights[2], method, color=color, bold=not method.startswith("𝒰"), fontsize=7 if "Error" in method else 9, fontfamily="STIXGeneral" if method.startswith("𝒰") else None)
            x += width
    top -= header_height
    row_height = (top - .17) / len(rows)
    for label, cells in rows:
        if cells is None:
            _draw_cell(ax, 0, top, 1, row_height, label, facecolor=paper.VERY_LIGHT_GRAY, bold=True, left=True)
        else:
            _draw_cell(ax, 0, top, label_width, row_height, label, left=True, fontsize=9)
            _draw_cell(ax, label_width, top, reference_width, row_height, cells[0].replace(" (", "\n("), fontsize=9)
            x = label_width + reference_width
            for index, cell in enumerate(cells[1:]):
                method = index % 4
                text = cell.replace(" / ", " /\n") if method >= 2 else cell.replace(" (", "\n(")
                _draw_cell(ax, x, top, widths[method], row_height, text, color=[paper.BLACK, paper.BLOOD_RED, paper.DARK_GRAY, paper.DARK_GRAY][method], fontsize=7 if method >= 2 else 9)
                x += widths[method]
        top -= row_height
    for index, note in enumerate(table_notes(comparisons)):
        ax.text(0, top - .012 - index * .017, note, transform=ax.transAxes, va="top", fontsize=8, fontfamily="STIXGeneral" if index == 0 else "DejaVu Serif")
    fig.suptitle(f"{adc_label}: characterization and t-domain comparison")
    return fig, ax
