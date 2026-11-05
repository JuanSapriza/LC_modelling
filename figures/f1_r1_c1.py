"""Count-weighted F1, duration-weighted R1, and mean crossing rate C1.

Run from the repository root: MPLBACKEND=Agg python figures/f1_r1_c1.py
Add --show for an interactive preview. No ADC simulation or cache is needed.
"""

#In[]:
# Imports and shared publication format

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
for directory in (ROOT, ROOT.parent):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))

from format import paper
from model.distributions import distribution_mean, inverse_frequency_distribution


#In[]:
# Plot configuration (the shared format supplies the single-column width)

OUTPUT_STEM = ROOT / "figs" / "f1_r1_c1"
DISTRIBUTION_COLORS = (paper.DARK_GRAY, paper.BLOOD_RED)  # F1, R1
HEIGHT_IN = 3.1  # About 1.8 in tall when scaled to an IEEE 3.5 in column.
PNG_DPI = 600
FREQUENCY_BIN_WIDTH_HZ = 60.0  # Five times finer than the original 300 Hz bins.
FREQUENCY_LIMITS_HZ = (200.0, 1900.0)
EVENT_WINDOW_MS = 10.0
EVENT_WINDOW_CENTERS_MS = (70.0, 165.0)


#In[]:
# Varying-rate example; weights are probability masses, not densities

def build_example():
    segment_frequencies_Hz = np.array([900.0, 600.0, 300.0, 600.0, 900.0, 1200.0, 1800.0, 1500.0, 1800.0, 900.0])
    segment_counts = np.array([9, 12, 12, 12, 18, 24, 36, 30, 36, 18])
    frequency_edges_Hz = np.arange(150.0, 1950.0 + FREQUENCY_BIN_WIDTH_HZ / 2, FREQUENCY_BIN_WIDTH_HZ)
    frequencies_Hz = (frequency_edges_Hz[:-1] + frequency_edges_Hz[1:]) / 2

    # Vary the rate between the original segment centers, rather than merely
    # subdividing six discrete spikes into otherwise empty narrower bins.
    segment_centers = np.cumsum(segment_counts) - segment_counts / 2
    # Continue varying at both recording boundaries: constant endpoint padding
    # would otherwise create an artificial accumulation near 900 Hz.
    control_positions = np.concatenate(([0.0], segment_centers, [segment_counts.sum()]))
    control_rates_Hz = np.concatenate(([600.0], segment_frequencies_Hz, [1350.0]))
    varying_rates_Hz = np.interp(np.arange(segment_counts.sum()) + 0.5, control_positions, control_rates_Hz)
    interval_bins = np.searchsorted(frequency_edges_Hz, varying_rates_Hz, side="right") - 1
    interval_frequencies_Hz = frequencies_Hz[interval_bins]
    interval_durations_s = 1.0 / interval_frequencies_Hz
    event_edges_s = np.concatenate(([0.0], np.cumsum(interval_durations_s)))
    boundaries_s = event_edges_s[np.concatenate(([0], np.cumsum(segment_counts)))]
    counts, _ = np.histogram(interval_frequencies_Hz, bins=frequency_edges_Hz)
    F1 = counts / counts.sum()
    R1 = inverse_frequency_distribution(F1, frequencies_Hz)
    arithmetic_mean_Hz = distribution_mean(frequencies_Hz, F1)
    C1_Hz = len(interval_durations_s) / interval_durations_s.sum()

    # Verify the duration weighting independently of the shared F1/f utility.
    duration_mass = np.array([interval_durations_s[interval_frequencies_Hz == frequency].sum() for frequency in frequencies_Hz])
    np.testing.assert_allclose(F1.sum(), 1.0)
    np.testing.assert_allclose(R1.sum(), 1.0)
    np.testing.assert_allclose(R1, duration_mass / duration_mass.sum())
    np.testing.assert_allclose(distribution_mean(frequencies_Hz, R1), C1_Hz)
    np.testing.assert_allclose(event_edges_s[-1], boundaries_s[-1])

    return dict(segment_frequencies_Hz=segment_frequencies_Hz, segment_counts=segment_counts, interval_frequencies_Hz=interval_frequencies_Hz, event_edges_s=event_edges_s, boundaries_s=boundaries_s, frequency_edges_Hz=frequency_edges_Hz, frequencies_Hz=frequencies_Hz, F1=F1, R1=R1, arithmetic_mean_Hz=arithmetic_mean_Hz, C1_Hz=C1_Hz)


#In[]:
# Figure construction

def create_figure(example):
    fig = paper.figure(columns=1, height_in=HEIGHT_IN)
    timeline = fig.add_axes([0.14, 0.83, 0.70, 0.10])
    histogram = fig.add_axes([0.14, 0.20, 0.70, 0.49])

    for ax in (timeline, histogram):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", length=3)

    # Each tick is the right endpoint of one complete interval. The
    # initial reference at t = 0 is not counted; the join adds no extra event.
    timeline.vlines(1000 * example["event_edges_s"][1:], 0.12, 0.90, color=paper.DARK_GRAY, linewidth=0.55, clip_on=False)
    timeline.set(xlim=(0.0, 1000 * example["boundaries_s"][-1]), ylim=(0.0, 1.0), yticks=[], xticks=[200])
    timeline.spines["left"].set_visible(False)
    timeline.text(0.0, 1.02, "Event timestamps", transform=timeline.transAxes, ha="left", va="bottom")
    timeline.text(0.0, -0.18, "Time (ms)", transform=timeline.transAxes, ha="left", va="top")
    timeline.text(-0.13, 0.5, "(a)", transform=timeline.transAxes, ha="left", va="center")

    for name, color in zip(("F1", "R1"), DISTRIBUTION_COLORS):
        histogram.stairs(example[name], example["frequency_edges_Hz"], fill=True, color=color, alpha=0.12, linewidth=0)
        histogram.stairs(example[name], example["frequency_edges_Hz"], color=color, linewidth=1.3, label=name)
    probability_scale = max(example["F1"].max(), example["R1"].max()) / 0.35
    histogram.set(xlim=FREQUENCY_LIMITS_HZ, ylim=(0, 0.50 * probability_scale), xticks=[300, 600, 900, 1200, 1500, 1800], yticks=np.arange(0, 0.50 * probability_scale, 0.05), ylabel="Probability")
    histogram.set_xlabel(r"Inter-event frequency $f_\mathrm{x}$ (Hz)", loc="left")
    histogram.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    histogram.text(-0.13, 1.04, "(b)", transform=histogram.transAxes, ha="left", va="bottom")
    histogram.legend(loc="upper left", bbox_to_anchor=(0.02, 1.06), ncol=1, alignment="left", frameon=False, handlelength=1.0, labelspacing=0.18, borderaxespad=0.2)
    for name, value_Hz, side in (("C1", example["C1_Hz"], -1), ("F1 mean", example["arithmetic_mean_Hz"], 1)):
        histogram.vlines(value_Hz, 0, 0.33 * probability_scale, color=paper.BLACK, linestyle="--", linewidth=0.9)
        histogram.text(value_Hz + side * 25, 0.27 * probability_scale, f"{name}\n{value_Hz:.0f} Hz", ha="right" if side < 0 else "left", va="center", linespacing=1.1)

    conditioning = histogram.twinx()
    curve_frequencies_Hz = np.linspace(*FREQUENCY_LIMITS_HZ, 500)
    conditioning.plot(curve_frequencies_Hz, 1000 / curve_frequencies_Hz, color=paper.MID_GRAY, linestyle=":", linewidth=1.2, zorder=1)
    # Typeset the key and fraction on the same math axis before rotating the
    # complete label, so the dots align with the fraction bar at any DPI.
    conditioning.set(ylim=(0, 6), yticks=[1, 3, 5], ylabel=r"$\cdots\cdots\;\frac{1}{f_\text{x}}$ (ms)")
    conditioning.spines[["top", "left"]].set_visible(False)
    conditioning.tick_params(axis="y", direction="out", length=3, colors=paper.MID_GRAY)
    conditioning.spines["right"].set_color(paper.MID_GRAY)
    conditioning.yaxis.label.set_color(paper.MID_GRAY)

    # Equal-duration boxes make event counts directly comparable. Every label
    # counts actual timestamps, and each arrow targets the modal frequency bin
    # of the highlighted events, not an arbitrarily selected histogram point.
    event_times_ms = 1000 * example["event_edges_s"][1:]
    for midpoint_ms in EVENT_WINDOW_CENTERS_MS:
        left_ms = midpoint_ms - EVENT_WINDOW_MS / 2
        selected = (event_times_ms > left_ms) & (event_times_ms <= left_ms + EVENT_WINDOW_MS)
        window_frequencies_Hz, window_counts = np.unique(example["interval_frequencies_Hz"][selected], return_counts=True)
        target_Hz = window_frequencies_Hz[np.argmax(window_counts)]
        box_bottom = -0.15
        timeline.add_patch(Rectangle((left_ms, box_bottom), EVENT_WINDOW_MS, 1.16, facecolor=paper.VERY_LIGHT_GRAY, edgecolor=paper.MID_GRAY, linewidth=0.8, zorder=0, clip_on=False))
        arrow_start = (midpoint_ms, box_bottom)
        arrow_end = (target_Hz, 0.38 * probability_scale)
        arrow = ConnectionPatch(xyA=arrow_start, coordsA=timeline.transData, xyB=arrow_end, coordsB=histogram.transData, connectionstyle="arc3,rad=0", arrowstyle="-|>", mutation_scale=10, linewidth=0.9, color=paper.MID_GRAY, shrinkA=3, shrinkB=2)
        fig.add_artist(arrow)
        start_figure = fig.transFigure.inverted().transform(timeline.transData.transform(arrow_start))
        end_figure = fig.transFigure.inverted().transform(histogram.transData.transform(arrow_end))
        label_x, label_y = (start_figure + end_figure) / 2
        label_offset = -0.015 if midpoint_ms == EVENT_WINDOW_CENTERS_MS[1] else 0.015
        fig.text(label_x + label_offset, label_y, f"{selected.sum()} events", ha="right" if label_offset < 0 else "left", va="center")
    return fig


#In[]:
# Standalone execution and vector/raster export

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Display the figure after saving it.")
    args = parser.parse_args()
    example = build_example()
    fig = create_figure(example)
    for extension in ("pdf", "png"):
        path = OUTPUT_STEM.with_suffix(f".{extension}")
        # Preserve the exact shared single-column canvas width in both formats.
        paper.savefig(fig, path, bbox_inches=None, dpi=PNG_DPI)
        print(f"Saved {path.relative_to(ROOT.parent)}")
    print(f"F1 mean: {example['arithmetic_mean_Hz']:.1f} Hz; C1 (R1 mean): {example['C1_Hz']:.1f} Hz")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
