"""Illustrative F1/P1 characterization, width conversion, and ECG occupancy.

Run: MPLBACKEND=Agg python figures/characterization_construction.py
Add --show for an interactive preview. Synthetic noisy crossings, behavioral
power, cell shading, and conditional profiles are explanatory, not calibrated
ADC results. The Poisson-shaped width profile is schematic, not a numerical
transform of the drawn Gaussian. D1 is an actual duration-weighted histogram
of the synthetic ECG. No characterization caches or model metrics change.
"""

#In[]:
# Imports and shared publication format

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.path import Path as MplPath
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from format import paper


#In[]:
# Plot configuration

OUTPUT_STEM = ROOT / "figs" / "characterization_construction"
HEIGHT_IN = 3.48  # 60% of the original 5.8 in canvas height.
PNG_DPI = 600
PROFILE_SHEAR = 0.0  # Horizontal shift per unit height: -0.22 was the strong left tilt; +0.23 was the original right tilt.
PROFILE_HEIGHT = 0.12  # Compact height for the shortened, closely spaced profiles.
PROFILE_AXIS_END = (1.31, 0.09)
PROFILE_COLOR = paper.DARK_RED
PROFILE_AXIS_COLOR = paper.DARK_GRAY
PROFILE_FILL_ALPHA = 0.20
MATRIX_GAP = 0.11  # Figure-width fraction; leaves space for both ECG periods.
AXIS_ARROW_WIDTH_PT = 1.4
MAPPING_ARROW_WIDTH_PT = 1.5
BASELINE_AMPLITUDE_GAIN = 0.20  # Shared by the synthetic power trace and P1 shading.
SLOPES_V_S = np.array([1.0, 2.0, 4.0, 8.0])
RUNS_N = 5
TIMING_NOISE_SCALE = 0.75  # 50% more jitter than the preceding 0.5 setting.
RUN_SHADES = np.linspace(0.0, 0.86, RUNS_N)
AMPLITUDE_ROWS_N = 16
SLOPE_COLUMNS_N = 8
D1_ROWS_N = 32
D1_COLUMNS_N = 16
SELECTED_COLUMN = 6  # Third positive slope: [-8, -4, -2, -1, 1, 2, 4, 8].
SELECTED_ROW = 4  # A voltage cell in the lower half.
RANDOM_SEED = 14
ECG_SLOPE_EDGES_V_S = np.linspace(-24.0, 24.0, D1_COLUMNS_N + 1)


#In[]:
# Reproducible synthetic ramp experiment

def build_ecg_example():
    time_s = np.linspace(0.0, 2.0, 4001)
    voltage_V = 0.5 + 0.002 * np.sin(2 * np.pi * time_s)
    # P, Q, R, S, T components; adjacent beats supply smooth boundary tails.
    components = ((0.10, 0.045, 0.08), (0.20, 0.015, -0.16), (0.25, 0.027, 0.44), (0.29, 0.017, -0.19), (0.55, 0.09, 0.15))
    for beat in range(-1, 3):
        for center, sigma, amplitude in components:
            voltage_V += amplitude * np.exp(-0.5 * ((time_s - beat - center) / sigma)**2)
    dt_s = np.diff(time_s)
    midpoint_V = 0.5 * (voltage_V[:-1] + voltage_V[1:])
    derivative_V_s = np.diff(voltage_V) / dt_s
    mass, _, _ = np.histogram2d(midpoint_V, derivative_V_s, bins=(np.linspace(0, 1, D1_ROWS_N + 1), ECG_SLOPE_EDGES_V_S), weights=dt_s)
    np.testing.assert_allclose(mass.sum(), time_s[-1] - time_s[0])
    mass /= mass.sum()
    # Half-height of the rising P component in the second ECG period.
    marked_time_s = 1.10 - 0.045 * np.sqrt(2 * np.log(2))
    marked_index = int(np.argmin(np.abs(time_s - marked_time_s)))
    marked_row = int(np.searchsorted(np.linspace(0, 1, D1_ROWS_N + 1), midpoint_V[marked_index], side="right") - 1)
    marked_column = int(np.searchsorted(ECG_SLOPE_EDGES_V_S, derivative_V_s[marked_index], side="right") - 1)
    return dict(time_s=time_s, voltage_V=voltage_V, D1=mass, marked_index=marked_index, marked_cell=(marked_row, marked_column))


def build_example():
    rng = np.random.default_rng(RANDOM_SEED)
    signed_slopes_V_s = np.repeat(SLOPES_V_S, 2) * np.tile([1.0, -1.0], len(SLOPES_V_S))
    durations_s = 1.0 / np.abs(signed_slopes_V_s)
    ramp_edges_s = np.concatenate(([0.0], np.cumsum(durations_s)))
    ramp_voltages_V = np.tile([0.0, 1.0], len(SLOPES_V_S) + 1)[:len(ramp_edges_s)]
    threshold_levels_V = np.linspace(0.05, 0.95, 10)
    event_runs_s = []
    for _ in range(RUNS_N):
        threshold_offset_V = rng.normal(0.0, 0.006 * TIMING_NOISE_SCALE)
        ramp_events = []
        for index, slope_V_s in enumerate(signed_slopes_V_s):
            levels_V = threshold_levels_V + threshold_offset_V + rng.normal(0.0, 0.0125 * TIMING_NOISE_SCALE, len(threshold_levels_V))
            levels_V = np.clip(levels_V, 0.01, 0.99)
            times_s = ramp_edges_s[index] + (levels_V - ramp_voltages_V[index]) / slope_V_s
            ramp_events.append(np.sort(times_s))
        event_runs_s.append(np.concatenate(ramp_events))

    power_time_s = np.linspace(0.0, ramp_edges_s[-1], 15001)
    input_V = np.interp(power_time_s, ramp_edges_s, ramp_voltages_V)
    baseline_power_mW = 0.18 * (1 + BASELINE_AMPLITUDE_GAIN * input_V)
    pulse_duration_s = 0.009
    power_runs_mW = []
    for events_s in event_runs_s:
        power_noise_mW = rng.normal(0.0, 0.004, len(power_time_s))
        conversion_envelope = np.zeros_like(power_time_s)
        for event_s in events_s:
            phase = (power_time_s - event_s) / pulse_duration_s
            active = (phase >= 0) & (phase <= 1)
            # This illustrative circuit has one active-power state. Overlapping
            # pulses share that state instead of producing an artificial spike.
            conversion_envelope[active] = np.maximum(conversion_envelope[active], np.sin(np.pi * phase[active])**0.25)
        power_runs_mW.append(baseline_power_mW + power_noise_mW + 0.60 * conversion_envelope)
    power_runs_mW = np.asarray(power_runs_mW)

    third_rising_index = 4
    selected_time_s = ramp_edges_s[third_rising_index:third_rising_index + 2]
    np.testing.assert_allclose(np.diff(ramp_voltages_V) / np.diff(ramp_edges_s), signed_slopes_V_s)
    np.testing.assert_allclose(SLOPES_V_S[1:] / SLOPES_V_S[:-1], 2.0)
    assert all(np.all(np.diff(events_s) > 0) for events_s in event_runs_s)
    assert np.all(np.isfinite(power_runs_mW)) and np.all(power_runs_mW > 0)
    return dict(ramp_edges_s=ramp_edges_s, ramp_voltages_V=ramp_voltages_V, signed_slopes_V_s=signed_slopes_V_s, event_runs_s=event_runs_s, power_time_s=power_time_s, power_mW=power_runs_mW[0], power_runs_mW=power_runs_mW, baseline_power_mW=baseline_power_mW, selected_time_s=selected_time_s, ecg=build_ecg_example())


#In[]:
# Drawing helpers (all styling is separate from the synthetic experiment)

def draw_matrix(fig, bounds, label, seed, amplitude_gain=None, occupancy=None, highlight=True):
    ax = fig.add_axes(bounds)
    rows_n, columns_n = occupancy.shape if occupancy is not None else (AMPLITUDE_ROWS_N, SLOPE_COLUMNS_N)
    row_centers = (np.arange(rows_n) + 0.5) / rows_n
    column_centers = (np.arange(columns_n) + 0.5) / columns_n
    rng = np.random.default_rng(seed)
    half_noise = rng.uniform(-0.03, 0.03, (rows_n, columns_n // 2))
    symmetric_noise = np.concatenate((half_noise, half_noise[:, ::-1]), axis=1)
    cell_noise = symmetric_noise + rng.uniform(-0.015, 0.015, (rows_n, columns_n))
    horizontal_distance = np.abs(2 * column_centers[None, :] - 1)
    if amplitude_gain is None:
        strength = 0.08 + 0.22 * row_centers[:, None] + 0.22 * horizontal_distance + cell_noise
    else:
        # For P1, darker shades follow the same 20% amplitude-dependent
        # baseline as the trace; weaker texture keeps that trend visible.
        strength = (0.24 + 0.20 * horizontal_distance) * (1 + amplitude_gain * row_centers[:, None]) + 0.35 * cell_noise
    strength = np.clip(strength, 0.06, 0.55)
    if occupancy is not None:
        # Smooth only the displayed colors, not the duration-weighted D1 data.
        # The occupied loop fades into white; borders and the lower region
        # stay white instead of carrying unrelated background texture.
        gradient = gaussian_filter((occupancy / occupancy.max())**0.20, sigma=(0.85, 0.7), mode="constant", cval=0.0)
        strength = 0.93 * (gradient / gradient.max())**0.85
        columns = np.arange(columns_n)
        rows = np.arange(rows_n)
        horizontal_fade = np.clip(np.minimum(columns - 1, columns_n - 2 - columns) / 2, 0, 1)
        vertical_fade = np.clip(np.minimum(rows, rows_n - 2 - rows) / 2, 0, 1)
        strength *= vertical_fade[:, None] * horizontal_fade[None, :]
        strength[strength < 0.01] = 0.0
    base_color = paper.DARK_RED if occupancy is not None else paper.BLOOD_RED
    rgb = np.ones((*strength.shape, 3)) * (1 - strength[..., None]) + np.asarray(to_rgb(base_color)) * strength[..., None]
    ax.imshow(rgb, extent=(0, 1, 0, 1), origin="lower", interpolation="nearest", aspect="equal", zorder=0)
    for x in np.linspace(0, 1, columns_n + 1):
        ax.plot([x, x], [0, 1], color=paper.MID_GRAY, linewidth=0.35)
    for y in np.linspace(0, 1, rows_n + 1):
        ax.plot([0, 1], [y, y], color=paper.MID_GRAY, linewidth=0.35)
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=paper.BLACK, linewidth=0.75, clip_on=False, zorder=4))

    cell_x = SELECTED_COLUMN / SLOPE_COLUMNS_N
    cell_y = SELECTED_ROW / AMPLITUDE_ROWS_N
    if highlight:
        ax.add_patch(Rectangle((cell_x, 0), 1 / SLOPE_COLUMNS_N, 1, facecolor="none", edgecolor=paper.BLOOD_RED, linewidth=1.6, zorder=5))
        ax.add_patch(Rectangle((cell_x, cell_y), 1 / SLOPE_COLUMNS_N, 1 / AMPLITUDE_ROWS_N, facecolor=paper.LIGHT_RED, edgecolor=paper.BLOOD_RED, linewidth=1.0, zorder=6))
    arrow_kw = dict(arrowstyle="-|>", color=paper.BLACK, linewidth=AXIS_ARROW_WIDTH_PT, mutation_scale=12)
    horizontal = ax.annotate("", xy=(1.16, 0.5), xytext=(-0.04, 0.5), arrowprops=arrow_kw, annotation_clip=False)
    vertical = ax.annotate("", xy=(0.5, 1.16), xytext=(0.5, -0.04), arrowprops=arrow_kw, annotation_clip=False)
    horizontal.arrow_patch.set_clip_on(False)
    vertical.arrow_patch.set_clip_on(False)
    ax.text(1.16, 0.56, r"$\dot{V}$", ha="center", va="bottom")
    ax.text(0.54, 1.10, r"$V$", ha="left", va="center")
    ax.text(0.0, 1.045, label, ha="left", va="bottom")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    return ax


def draw_conditional_profile(ax, kind):
    origin = np.array([(SELECTED_COLUMN + 0.5) / SLOPE_COLUMNS_N, (SELECTED_ROW + 0.5) / AMPLITUDE_ROWS_N])
    end = np.asarray(PROFILE_AXIS_END)
    direction = end - origin
    # Change PROFILE_SHEAR above to iterate on perspective without changing
    # the distributions; zero is midway between the previous two tilts.
    height_direction = np.array([PROFILE_SHEAR, 1.0])
    # Midway between the original and the most recent, earlier placement.
    u = np.linspace(-0.27, 0.87, 360)
    if kind == "frequency":
        density = np.exp(-0.5 * ((u - 0.535) / 0.0925)**2)
        axis_label, distribution_label = r"$f_\text{x}$", r"$\mathcal{P}(f_\text{x})$"
    elif kind == "power":
        density = 0.67 * np.exp(-0.5 * ((u - 0.395) / 0.07)**2) + np.exp(-0.5 * ((u - 0.69) / 0.0525)**2)
        axis_label, distribution_label = r"$P$", r"$\mathcal{P}(P)$"
    elif kind == "width":
        u = np.linspace(0.31, 0.87, 11)
        density = np.empty(len(u))
        density[0] = np.exp(-3.0)
        for index in range(1, len(u)):
            density[index] = density[index - 1] * 3.0 / index
        density /= density.max()
        axis_label, distribution_label = r"$w$", r"$\mathcal{P}(w)$"
    else:
        raise ValueError(f"Unknown profile kind: {kind}")
    # Halve the distance from the visible axis origin at the matrix edge.
    # The full black axis remains longer, leaving space beyond the profile.
    profile_x = 1.0 + 0.5 * (origin[0] + u * (1.45 - origin[0]) - 1.0)
    axis_u = (profile_x - origin[0]) / direction[0]
    baseline = origin[None, :] + axis_u[:, None] * direction
    curve = baseline + PROFILE_HEIGHT * density[:, None] * height_direction
    if kind == "width":
        # Continue the schematic left tail almost to the selected-cell origin.
        tail_u = np.linspace(0.02, axis_u[0], 40, endpoint=False)
        tail_fraction = np.linspace(0.0, 1.0, len(tail_u), endpoint=False)
        tail_baseline = origin[None, :] + tail_u[:, None] * direction
        tail = tail_baseline + PROFILE_HEIGHT * density[0] * tail_fraction[:, None]**4 * height_direction
        baseline = np.concatenate((tail_baseline, baseline))
        curve = np.concatenate((tail, curve))
    ax.annotate("", xy=end, xytext=origin, arrowprops=dict(arrowstyle="-|>", color=PROFILE_AXIS_COLOR, linewidth=AXIS_ARROW_WIDTH_PT, mutation_scale=12), annotation_clip=False, zorder=7)
    area = np.concatenate((baseline, curve[::-1]))
    ax.fill(area[:, 0], area[:, 1], facecolor=PROFILE_COLOR, edgecolor="none", alpha=PROFILE_FILL_ALPHA, clip_on=False, zorder=7.5)
    ax.plot(curve[:, 0], curve[:, 1], color=PROFILE_COLOR, linewidth=1.4, clip_on=False, zorder=8)
    ax.text(end[0] + 0.02, end[1] - 0.03, axis_label, color=PROFILE_AXIS_COLOR, ha="center", va="top", clip_on=False)
    peak = curve[np.argmax(curve[:, 1])]
    ax.text(max(peak[0], 1.13), peak[1] + 0.01, distribution_label, color=PROFILE_COLOR, ha="center", va="bottom", clip_on=False)
    return origin


def add_metrics_panel(fig):
    ax = fig.add_axes([0.775, 0.05, 0.215, 0.90])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    brace_vertices = [(-0.15, 1.03), (-0.075, 1.03), (-0.10, 0.985), (-0.10, 0.90), (-0.10, 0.65), (-0.10, 0.56), (-0.075, 0.52), (-0.045, 0.505), (-0.075, 0.49), (-0.10, 0.45), (-0.10, 0.36), (-0.10, 0.11), (-0.10, 0.025), (-0.075, -0.02), (-0.15, -0.02)]
    brace_codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 3 + [MplPath.LINETO] + [MplPath.CURVE4] * 6 + [MplPath.LINETO] + [MplPath.CURVE4] * 3
    ax.add_patch(PathPatch(MplPath(brace_vertices, brace_codes), fill=False, edgecolor=paper.BLACK, linewidth=1.3, capstyle="round", joinstyle="round", clip_on=False))
    ax.text(0, 1, "(h) Time- and crossing-conditioned\nstatistical metrics", ha="left", va="top", linespacing=1.15)
    names = ("Time-weighted frequency\ndistribution", "Power distribution", "Event-rate contributions", "Frequency contributions", "Width contributions")
    for y, name in zip((0.72, 0.55, 0.38, 0.21, 0.04), names):
        ax.text(0, y, "✔", fontfamily="DejaVu Sans", fontsize=13, color=paper.BLACK, ha="left", va="center")
        ax.text(0.095, y, name, ha="left", va="center", linespacing=1.1)
    return ax


def trim_unused_right_margin(fig, metrics_ax):
    # Crop the canvas, not the existing artwork: preserve every panel's size
    # and location in inches, including arrows positioned in figure space.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    right_in = max(text.get_window_extent(renderer).x1 for text in metrics_ax.texts) / fig.dpi
    old_width_in = fig.get_figwidth()
    width_in = min(old_width_in, right_in + 0.06)
    scale_x = old_width_in / width_in
    bounds = [ax.get_position(original=True).bounds for ax in fig.axes]
    fig.set_size_inches(width_in, fig.get_figheight(), forward=True)
    for ax, (left, bottom, width, height) in zip(fig.axes, bounds):
        ax.set_position((left * scale_x, bottom, width * scale_x, height))
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x * scale_x, y))
    for artist in fig.artists:
        if isinstance(artist, FancyArrowPatch) and not isinstance(artist, ConnectionPatch):
            artist.set_transform(Affine2D().scale(scale_x, 1) + fig.transFigure)


#In[]:
# Double-column canvas: ramps, characterization, and signal occupancy

def create_figure(example):
    fig = paper.figure(columns=2, height_in=HEIGHT_IN)
    input_ax = fig.add_axes([0.06, 0.74, 0.255, 0.16])
    events_ax = fig.add_axes([0.06, 0.39, 0.255, 0.19], sharex=input_ax)
    power_ax = fig.add_axes([0.06, 0.105, 0.255, 0.15], sharex=input_ax)
    for ax in (input_ax, events_ax, power_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", length=3)
        ax.set_xticks([])
    input_ax.plot(example["ramp_edges_s"], example["ramp_voltages_V"], color=paper.BLACK, linewidth=1.1)
    input_ax.set(xlim=(0, example["ramp_edges_s"][-1]), ylim=(0, 1), yticks=[0, 1], ylabel="Input signal")
    input_ax.set_title("(a) Ramps with varying slopes", loc="left", pad=6)
    input_ax.tick_params(axis="x", labelbottom=False)

    levels = np.arange(1, RUNS_N + 1)
    for events_s, level, gray in zip(example["event_runs_s"], levels, RUN_SHADES):
        events_ax.vlines(events_s, level - 0.22, level + 0.22, color=str(gray), linewidth=0.6)
    events_ax.set(ylim=(5.5, 0.5), yticks=[levels[0], levels[-1]], yticklabels=["1", str(RUNS_N)], ylabel="Run")
    events_ax.annotate("…", xy=(0, levels[-1]), xycoords=("axes fraction", "data"), xytext=(-6.5, -6), textcoords="offset points", ha="right", va="center", fontsize=11, annotation_clip=False)
    events_ax.set_title("(b) ADC events", loc="left", pad=5)
    events_ax.tick_params(axis="x", labelbottom=False)
    repeat_arrow = ConnectionPatch(xyA=(0.36, -0.10), coordsA=input_ax.transAxes, xyB=(0.36, 1.30), coordsB=events_ax.transAxes, arrowstyle="-|>", mutation_scale=12, linewidth=AXIS_ARROW_WIDTH_PT, color=paper.DARK_GRAY)
    fig.add_artist(repeat_arrow)
    fig.text(0.163, 0.677, "Run repeatedly\nthrough the ADC", ha="left", va="center", linespacing=1.15)

    for index in range(RUNS_N - 1, -1, -1):
        power_ax.plot(example["power_time_s"], example["power_runs_mW"][index], color=paper.BLACK, alpha=0.2, linewidth=0.325, zorder=RUNS_N - index)
    power_ax.set(ylim=(0, 0.95), yticks=[], ylabel="Power", xlabel="Time")
    power_ax.set_title("(c) Instantaneous power", loc="left", pad=5)

    matrix_width = 0.11
    matrix_height = matrix_width * paper.DOUBLE_COLUMN_WIDTH_IN / HEIGHT_IN
    F1_ax = draw_matrix(fig, [0.36, 0.53, matrix_width, matrix_height], r"(d) $F_1$", RANDOM_SEED + 1)
    P1_ax = draw_matrix(fig, [0.36, 0.055, matrix_width, matrix_height], r"(e) $P_1$", RANDOM_SEED + 2, amplitude_gain=BASELINE_AMPLITUDE_GAIN)
    draw_conditional_profile(F1_ax, "frequency")
    draw_conditional_profile(P1_ax, "power")
    start_s, stop_s = example["selected_time_s"]
    for source_ax in (input_ax, events_ax, power_ax):
        bottom, top = source_ax.get_ylim()
        source_ax.add_patch(Rectangle((start_s, bottom), stop_s - start_s, top - bottom, facecolor="none", edgecolor=paper.BLOOD_RED, linewidth=1.2, clip_on=False, zorder=10))
    for source_ax, target_ax in ((events_ax, F1_ax), (power_ax, P1_ax)):
        bottom, top = source_ax.get_ylim()
        column_edge = (SELECTED_COLUMN / SLOPE_COLUMNS_N, 0.13)
        arrow = ConnectionPatch(xyA=(stop_s, (bottom + top) / 2), coordsA=source_ax.transData, xyB=column_edge, coordsB=target_ax.transData, arrowstyle="-|>", mutation_scale=12, color=paper.BLOOD_RED, linewidth=MAPPING_ARROW_WIDTH_PT, shrinkA=3, shrinkB=2, zorder=9)
        fig.add_artist(arrow)

    matrix_gap = MATRIX_GAP
    right_matrix_x = 0.36 + matrix_width + matrix_gap
    W1_ax = draw_matrix(fig, [right_matrix_x, 0.53, matrix_width, matrix_height], r"(f) $W_1$", RANDOM_SEED + 1)
    draw_conditional_profile(W1_ax, "width")
    conversion = FancyArrowPatch((0.36 + matrix_width + 0.005, 0.86), (right_matrix_x - 0.005, 0.86), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=12, linewidth=AXIS_ARROW_WIDTH_PT, color=paper.BLACK)
    fig.add_artist(conversion)
    fig.text(0.36 + matrix_width + matrix_gap / 2, 0.89, r"$w=\frac{|\dot{V}|}{f_{\mathrm{x}}}$", ha="center", va="bottom")

    # Draw the two-period input underneath D1 so its tail enters behind the
    # opaque occupancy matrix, rather than passing across the foreground.
    ecg_ax = fig.add_axes([right_matrix_x - 0.0925 + 0.005, 0.24, 0.0925, 0.26], zorder=-1)
    # Only the horizontal extent is compressed; preserve the original voltage
    # scale and waveform, without vertical compression or drawing shear.
    ecg_ax.plot(example["ecg"]["time_s"], example["ecg"]["voltage_V"], color=paper.DARK_GRAY, linewidth=1.7)
    ecg_ax.set(xlim=(0, 2), ylim=(0.25, 1.0))
    ecg_ax.set_axis_off()
    D1_ax = draw_matrix(fig, [right_matrix_x, 0.055, matrix_width, matrix_height], r"(g) $D_1$", RANDOM_SEED + 3, occupancy=example["ecg"]["D1"], highlight=False)
    D1_ax.set_zorder(2)
    marked_index = example["ecg"]["marked_index"]
    ecg_point = (example["ecg"]["time_s"][marked_index], example["ecg"]["voltage_V"][marked_index])
    row, column = example["ecg"]["marked_cell"]
    occupancy_point = ((column + 0.5) / D1_COLUMNS_N, (row + 0.5) / D1_ROWS_N)
    for ax, point in ((ecg_ax, ecg_point), (D1_ax, occupancy_point)):
        ax.plot(*point, marker="o", markersize=3.5, markerfacecolor=paper.BLOOD_RED, markeredgecolor="white", markeredgewidth=0.6, linestyle="none", zorder=12)
    occupancy_arrow = ConnectionPatch(xyA=ecg_point, coordsA=ecg_ax.transData, xyB=occupancy_point, coordsB=D1_ax.transData, arrowstyle="-|>", mutation_scale=11, color=paper.BLOOD_RED, linewidth=MAPPING_ARROW_WIDTH_PT, shrinkA=3, shrinkB=4, zorder=20)
    fig.add_artist(occupancy_arrow)
    metrics_ax = add_metrics_panel(fig)
    trim_unused_right_margin(fig, metrics_ax)
    return fig


#In[]:
# Standalone export

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Display the figure after saving it.")
    args = parser.parse_args()
    example = build_example()
    fig = create_figure(example)
    for suffix in ("pdf", "png"):
        path = OUTPUT_STEM.with_suffix(f".{suffix}")
        paper.savefig(fig, path, bbox_inches=None, dpi=PNG_DPI)
        print(f"Saved {path.relative_to(ROOT.parent)}")
    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
