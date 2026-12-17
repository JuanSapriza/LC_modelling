"""Trace-independent presentation of chirp width cells and undefined-cell reasons."""

import importlib
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import cm
from matplotlib import ticker
from matplotlib import patches
from matplotlib.ticker import PercentFormatter
from mpl_toolkits import axes_grid1
from model import distributions

matrix_format = importlib.import_module("figures.format.matrix-heatmap")


def bin_label(low, high):
    """Label a left-inclusive bin, including infinite overflow limits."""
    return f"[{low:g}, {high:g})"


def clamped_edges(edges):
    """Place infinite overflow edges one full bin beyond the finite ends."""
    edges  = np.asarray(edges, dtype=float)
    finite = edges[np.isfinite(edges)]
    if len(finite) == 0: return np.asarray([matrix_format.VOLTAGE_TICKS[0], matrix_format.VOLTAGE_TICKS[-1]])
    if len(finite) == 1: return np.asarray([min(matrix_format.VOLTAGE_TICKS[0], finite[0] - .5), finite[0], max(matrix_format.VOLTAGE_TICKS[-1], finite[0] + .5)])
    return np.where(edges == -np.inf, finite[0] - (finite[1] - finite[0]), np.where(edges == np.inf, finite[-1] + (finite[-1] - finite[-2]), edges))


def slope_position(edges, value):
    """Fractional position of a slope value on the equal-width slope axis, log-interpolated inside its cell."""
    index = int(np.searchsorted(edges, value, side="right")) - 1
    if edges[index] == value: return float(index)
    low, high = abs(edges[index]), abs(edges[index + 1])
    if low <= 0 or high <= 0 or not np.isfinite(high) or high == low: return float(index)
    magnitude = abs(value)
    return index + (np.log10(magnitude) - np.log10(low)) / (np.log10(high) - np.log10(low))


def slope_ticks(slope_limits_V_s):
    """Label the zero edge and the decade magnitudes present in the grid on the equal-width slope axis."""
    limits  = np.asarray(slope_limits_V_s, dtype=float)
    finite  = limits[np.isfinite(limits)]
    if not np.any(finite > 0): return np.asarray([float(np.searchsorted(limits, 0))]), ["0"]
    lowest  = max(0, int(np.ceil(np.log10(finite[finite > 0].min()))))
    highest = int(np.floor(np.log10(finite.max())))
    ticks   = [(float(np.searchsorted(limits, 0)), "0")]   # Mirrored grids always carry zero as a shared cell edge.
    for exponent in range(lowest, highest + 1):
        for value in (10.0**exponent, -(10.0**exponent)):
            ticks.append((slope_position(limits, value), f"{value:g}"))
    order     = np.argsort([position for position, _ in ticks])
    positions = np.asarray([position for position, _ in ticks])[order]
    labels    = [label for _, label in ticks]
    return positions, [labels[i] for i in order]


def slope_minor_ticks(slope_limits_V_s):
    """Place unlabeled logarithmic ticks within the finite positive and negative slope ranges."""
    limits    = np.asarray(slope_limits_V_s, dtype=float)
    positive  = limits[np.isfinite(limits) & (limits > 0)]
    if not len(positive): return np.asarray([])
    positions = []
    for exponent in range(int(np.floor(np.log10(positive.min()))), int(np.floor(np.log10(positive.max()))) + 1):
        for multiple in range(1, 10):
            value = multiple * 10.0**exponent
            if value < positive.min() or value > positive.max() or (multiple == 1 and exponent >= 0): continue
            positions.extend([slope_position(limits, -value), slope_position(limits, value)])
    return np.sort(positions)


def undefined_cell_messages(reasons, amplitude_edges_V, slope_edges_V_s):
    """List undefined cells by reason and their amplitude/slope ranges."""
    categories = list(dict.fromkeys(["no crossings", "mixed crossings"] + [reason for row in reasons for reason in row if reason is not None]))
    messages   = []
    for reason in categories:
        locations = []
        for amplitude_index, row in enumerate(reasons):
            for slope_index, cell_reason in enumerate(row):
                if cell_reason != reason: continue
                amplitude = bin_label(amplitude_edges_V[amplitude_index], amplitude_edges_V[amplitude_index + 1])
                slope     = bin_label(slope_edges_V_s[slope_index], slope_edges_V_s[slope_index + 1])
                locations.append(f"({amplitude}, {slope})")
        messages.append(f"Undefined cells ({reason}): {len(locations)} [{', '.join(locations)}]")
    return messages


RELATIVE_CMAP = matrix_format.RELATIVE_CMAP


def color_scale(color_mode):
    """Return the shared cell/colorbar scale and its label."""
    if color_mode not in matrix_format.HUE_LIMITS: raise ValueError(f"Unknown color mode: {color_mode}")
    cmap = matrix_format.RELATIVE_CMAP if color_mode == "relative" else matrix_format.DIFFERENCE_CMAP
    return cm.ScalarMappable(norm=colors.Normalize(*matrix_format.HUE_LIMITS[color_mode], clip=True), cmap=cmap), matrix_format.HUE_LABELS[color_mode]


def cell_colors(matrix, medians_V, sigma_V, baseline_width_V, sigma_max_V, color_mode="difference"):
    """Map cell medians to hue by color mode and dispersion to color strength; undefined cells are gray."""
    valid    = np.asarray([[cell is not None for cell in row] for row in matrix])
    medians  = np.asarray(medians_V, dtype=float)
    sigma    = np.asarray(sigma_V, dtype=float)
    scale, _ = color_scale(color_mode)
    percent  = 1e2 * np.abs(medians) / baseline_width_V
    if color_mode != "relative": percent = percent - 100
    if color_mode == "difference signed": percent = np.sign(medians) * percent
    hue      = scale.to_rgba(percent)[..., :3]
    strength = sigma / sigma_max_V if sigma_max_V > 0 else np.zeros_like(sigma)
    strength = matrix_format.MIN_COLOR_STRENGTH + (1 - matrix_format.MIN_COLOR_STRENGTH) * strength
    rgb      = 1.0 + strength[..., None] * (hue - 1.0)
    rgb[~valid] = matrix_format.UNDEFINED_COLOR
    return rgb


def interpolated_directions(directions):
    """Linearly fill bounded direction gaps along rows then columns for display only."""
    values = np.asarray(directions, dtype=float).copy()
    for rows in (values, values.T):
        for row in rows:
            known = np.flatnonzero(np.isfinite(row))
            if len(known) < 2: continue
            missing = np.flatnonzero(~np.isfinite(row))
            row[missing] = np.interp(missing, known, row[known], left=np.nan, right=np.nan)
    return values


def direction_interfaces(directions, amplitude_edges_V, interpolate=True):
    """Return cell-edge boundaries between opposite directions after display-only gap interpolation."""
    values     = interpolated_directions(directions) if interpolate else np.asarray(directions, dtype=float)
    directions = np.where(np.isfinite(values), np.where(values >= 0, 1, -1), np.nan)
    y          = np.arange(len(amplitude_edges_V), dtype=float)
    segments   = []
    for row_index, row in enumerate(directions):
        for index in range(len(row) - 1):
            if not np.isfinite(row[index]) or not np.isfinite(row[index + 1]) or row[index] == row[index + 1]: continue
            segments.append(([index + 1, index + 1], [y[row_index], y[row_index + 1]]))
    for row_index in range(len(directions) - 1):
        for index, direction in enumerate(directions[row_index]):
            other = directions[row_index + 1][index]
            if not np.isfinite(direction) or not np.isfinite(other) or direction == other: continue
            segments.append(([index, index + 1], [y[row_index + 1], y[row_index + 1]]))
    return segments


def joined_interfaces(segments):
    """Join touching cell edges so dash spacing continues across the boundary."""
    remaining = [(tuple(zip(x, y))) for x, y in segments]
    lines     = []
    while remaining:
        points = list(remaining.pop())
        while True:
            for index, (first, last) in enumerate(remaining):
                if points[-1] == first: points.append(last)
                elif points[-1] == last: points.append(first)
                elif points[0] == last: points.insert(0, first)
                elif points[0] == first: points.insert(0, last)
                else: continue
                remaining.pop(index)
                break
            else: break
        lines.append(np.asarray(points).T)
    return lines


def division_lines(directions, amplitude_edges_V):
    """Connect boundary points and remove horizontal ends and isolated cell-edge fragments."""
    known = {point for x, y in direction_interfaces(directions, amplitude_edges_V, interpolate=False) for point in zip(x, y)}
    lines = []
    for line in joined_interfaces(direction_interfaces(directions, amplitude_edges_V)):
        points = line.T
        keep   = [index for index, point in enumerate(points) if tuple(point) in known or index in (0, len(points) - 1)]
        points = points[keep]
        while len(points) > 1 and points[0][1] == points[1][1]: points = points[1:]   # A horizontal spur at the start is not a boundary continuation.
        while len(points) > 1 and points[-1][1] == points[-2][1]: points = points[:-1]  # Likewise at the end.
        if len(points) > 2 or (len(points) == 2 and np.linalg.norm(points[1] - points[0]) > 1): lines.append(points.T)  # An isolated one-cell edge is omitted; longer cuts through empty regions stay.
    return lines


def inside_colorbar(fig, scale, axis, label, label_color="white", ticks=None):
    """Draw a colorbar with visible right-hand ticks and a bottom-aligned label inside it."""
    bar = fig.colorbar(scale, cax=axis, format=PercentFormatter(), ticks=ticks)
    bar.ax.tick_params(axis="y", which="major", right=True, labelright=True, left=False, labelleft=False, colors="black")
    bar.ax.text(*matrix_format.BAR_LABEL_POSITION, label, transform=bar.ax.transAxes, color=label_color, rotation=90, rotation_mode="anchor", ha="left", va="center", fontsize=matrix_format.BAR_LABEL_SIZE)
    return bar


def style_matrix_axes(ax, amplitude_edges_V, slope_edges_V_s, note):
    """Apply the shared cell-coordinate axes, ticks, guides, and small matrix note."""
    positions           = np.arange(len(slope_edges_V_s), dtype=float)
    amplitude_positions = np.arange(len(amplitude_edges_V), dtype=float)
    amplitude_limits    = clamped_edges(amplitude_edges_V)
    tick_positions, tick_labels = slope_ticks(slope_edges_V_s)
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_xticks(slope_minor_ticks(slope_edges_V_s), minor=True)
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=matrix_format.MINOR_TICK_LENGTH)
    voltage_ticks = matrix_format.VOLTAGE_TICKS
    ax.set_yticks(np.interp(voltage_ticks, amplitude_limits, amplitude_positions), [format(value, matrix_format.VOLTAGE_FORMAT) for value in voltage_ticks])
    zero_edge = float(np.searchsorted(slope_edges_V_s, 0))   # Mirrored center grids always carry zero as a shared cell edge.
    ax.axvline(zero_edge, color=matrix_format.GUIDE_COLOR, linewidth=matrix_format.GUIDE_WIDTH)
    if amplitude_limits[0] <= matrix_format.VOLTAGE_GUIDE <= amplitude_limits[-1]: ax.axhline(np.interp(matrix_format.VOLTAGE_GUIDE, amplitude_limits, amplitude_positions), color=matrix_format.GUIDE_COLOR, linewidth=matrix_format.GUIDE_WIDTH)
    ax.set_aspect("equal")                             # Every cell, including overflow rows, is square.
    ax.set_xlim(positions[0], positions[-1])
    ax.set_ylim(amplitude_positions[0], amplitude_positions[-1])
    ax.set_xlabel("Input slope (V/s)")
    ax.set_ylabel("Input voltage (V)")
    ax.set_title(note, color=matrix_format.NOTE_COLOR, fontsize=matrix_format.NOTE_SIZE, loc="left")


def plot_width_matrices(WW, medians_V, sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, color_mode="difference", nominal_width_V=None):
    """Draw WW using median hue and dispersion strength with shared paper-style axes."""
    defined   = np.asarray([[cell is not None for cell in row] for row in WW])
    sigma_max = float(np.max(sigma_V[defined])) if np.any(defined) else 0.0
    shades    = cell_colors(WW, medians_V, sigma_V, baseline_width_V, sigma_max, color_mode)
    fig, ax   = matrix_format.subplots(defined.shape, colorbars=2)
    ax.pcolormesh(np.arange(len(slope_edges_V_s)), np.arange(len(amplitude_edges_V)), shades, edgecolors=matrix_format.CELL_EDGE_COLOR, linewidth=matrix_format.CELL_EDGE_WIDTH)
    for x, y in division_lines(directions, amplitude_edges_V): ax.plot(x, y, color=matrix_format.DIRECTION_COLOR, linewidth=matrix_format.DIRECTION_WIDTH, linestyle=matrix_format.DIRECTION_STYLE, dash_capstyle="butt", zorder=4)
    note          = matrix_format.NOTE if nominal_width_V is None else f"{matrix_format.NOTE}; nominal/median: {nominal_width_V * 1e3:1.1f}/{baseline_width_V * 1e3:1.1f} mV"
    style_matrix_axes(ax, amplitude_edges_V, slope_edges_V_s, note)
    scale, hue_label = color_scale(color_mode)
    divider       = axes_grid1.make_axes_locatable(ax)
    hue_axis      = divider.append_axes("right", size=matrix_format.COLORBAR_SIZE, pad=matrix_format.HUE_PAD)
    strength_axis = divider.append_axes("right", size=matrix_format.COLORBAR_SIZE, pad=matrix_format.INTENSITY_PAD)
    inside_colorbar(fig, scale, hue_axis, hue_label, label_color=matrix_format.HUE_LABEL_COLOR)
    reference     = np.asarray(plt.get_cmap(matrix_format.DIFFERENCE_CMAP)(0.0)[:3])  # Red at the bottom of the difference colormap.
    minimum       = 1.0 + matrix_format.MIN_COLOR_STRENGTH * (reference - 1.0)
    intensity_map = colors.LinearSegmentedColormap.from_list("pale_to_red", [minimum, reference])
    intensity     = cm.ScalarMappable(norm=colors.Normalize(0, 100), cmap=intensity_map)
    inside_colorbar(fig, intensity, strength_axis, matrix_format.INTENSITY_LABEL, label_color=matrix_format.STRENGTH_LABEL_COLOR, ticks=matrix_format.INTENSITY_TICKS)
    matrix_format.title(fig, "W1")
    return fig, ax


def plot_width_histogram(ax, probabilities, width_edges_V):
    """Plot stored cell probability masses in signed-width bins, marking unbounded end bins."""
    probability = np.asarray(probabilities, dtype=float)
    edges       = np.asarray(width_edges_V, dtype=float)
    if edges[0] > edges[-1]:
        edges       = edges[::-1]
        probability = probability[::-1]
    display_edges = clamped_edges(edges) * 1e3
    bars          = ax.bar(display_edges[:-1], probability, width=np.diff(display_edges), align="edge", color=matrix_format.HISTOGRAM_COLOR, edgecolor=matrix_format.SELECTED_CELL_COLOR, linewidth=matrix_format.CELL_EDGE_WIDTH)
    unbounded     = ~np.isfinite(edges[:-1]) | ~np.isfinite(edges[1:])
    for bar, overflow in zip(bars, unbounded):
        if overflow: bar.set_hatch(matrix_format.HISTOGRAM_HATCH)
    if np.any(unbounded & (probability > 0)):
        ax.legend(handles=[patches.Patch(facecolor=matrix_format.HISTOGRAM_COLOR, hatch=matrix_format.HISTOGRAM_HATCH, label="Unbounded end bins")], fontsize=matrix_format.NOTE_SIZE)
    ax.set_xlim(display_edges[0], display_edges[-1])
    ax.set_xlabel("Signed width (mV)")
    ax.set_ylabel("Probability per bin")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))


def plot_width_cell_histogram(WW, medians_V, sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, width_edges_V, amplitude_index, slope_index, color_mode="difference", undefined_reasons=None):
    """Repeat the width matrix with a selected cell and its conditional histogram alongside."""
    if not 0 <= amplitude_index < len(WW) or not 0 <= slope_index < len(WW[0]):
        raise IndexError(f"Width cell [{amplitude_index}, {slope_index}] is outside the {len(WW)} by {len(WW[0])} matrix")
    fig, ax = plot_width_matrices(WW, medians_V, sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, color_mode=color_mode)
    ax.add_patch(patches.Rectangle((slope_index, amplitude_index), 1, 1, fill=False, edgecolor=matrix_format.SELECTED_CELL_COLOR, linewidth=matrix_format.SELECTED_CELL_WIDTH, zorder=6, clip_on=False))
    histogram_ax = matrix_format.append_histogram_axes(fig, ax)
    probability  = WW[amplitude_index][slope_index]
    if probability is None:
        reason = "No defined width distribution" if undefined_reasons is None else undefined_reasons[amplitude_index][slope_index]
        histogram_ax.text(.5, .5, f"Undefined cell\n{reason}", transform=histogram_ax.transAxes, ha="center", va="center")
        histogram_ax.set_xticks([])
        histogram_ax.set_yticks([])
    else:
        plot_width_histogram(histogram_ax, probability, width_edges_V[amplitude_index][slope_index])
    amplitude = bin_label(amplitude_edges_V[amplitude_index], amplitude_edges_V[amplitude_index + 1])
    slope     = bin_label(slope_edges_V_s[slope_index], slope_edges_V_s[slope_index + 1])
    histogram_ax.set_title(f"Cell [{amplitude_index}, {slope_index}]\nV: {amplitude} V; V': {slope} V/s", fontsize=matrix_format.NOTE_SIZE)
    return fig, ax, histogram_ax


def plot_power_matrix(power_W, amplitude_edges_V, slope_edges_V_s):
    """Draw conditional mean supply power on the shared fixed blue/green/red power scale."""
    power_uW = np.asarray(power_W) * 1e6
    fig, ax  = matrix_format.subplots(power_uW.shape, colorbars=1)
    cmap     = matrix_format.POWER_CMAP.copy()
    cmap.set_bad(str(matrix_format.UNDEFINED_COLOR))
    mesh     = ax.pcolormesh(np.arange(len(slope_edges_V_s)), np.arange(len(amplitude_edges_V)), np.ma.masked_invalid(power_uW), cmap=cmap, norm=colors.Normalize(*matrix_format.POWER_LIMITS_UW, clip=True), edgecolors=matrix_format.CELL_EDGE_COLOR, linewidth=matrix_format.CELL_EDGE_WIDTH)
    style_matrix_axes(ax, amplitude_edges_V, slope_edges_V_s, matrix_format.POWER_NOTE)
    divider  = axes_grid1.make_axes_locatable(ax)
    bar_axis = divider.append_axes("right", size=matrix_format.COLORBAR_SIZE, pad=matrix_format.HUE_PAD)
    bar      = fig.colorbar(mesh, cax=bar_axis)
    bar.ax.text(*matrix_format.BAR_LABEL_POSITION, matrix_format.POWER_LABEL, transform=bar.ax.transAxes, color=matrix_format.HUE_LABEL_COLOR, rotation=90, rotation_mode="anchor", ha="left", va="center", fontsize=matrix_format.BAR_LABEL_SIZE)
    matrix_format.title(fig, matrix_format.POWER_TITLE)
    return fig, ax


def frequency_cell_statistics(frequency_Hz, probabilities):
    """Summarize each defined frequency cell for display without filling missing distributions."""
    medians = np.full(np.shape(probabilities)[:2], np.nan)
    sigma   = np.full_like(medians, np.nan)
    for row, column in np.ndindex(medians.shape):
        values   = frequency_Hz[row, column]
        mass     = probabilities[row, column]
        occupied = mass > 0
        if not np.all(np.isfinite(mass)) or not np.any(occupied) or np.any(occupied & ~np.isfinite(values)): continue
        medians[row, column] = distributions.distribution_median(values[occupied], mass[occupied])
        sigma[row, column]   = distributions.distribution_sigma(values[occupied], mass[occupied])
    return medians, sigma


def plot_frequency_matrices(frequency_Hz, F1, R1, C1, amplitude_edges_V, slope_edges_V_s):
    """Draw F1/R1 median-and-spread maps and the C1 mean rate on shared frequency scales."""
    summaries = {name: frequency_cell_statistics(frequency_Hz, mass) for name, mass in (("F1", F1), ("R1", R1))}
    finite    = np.concatenate([values[np.isfinite(values)] for values in (summaries["F1"][0], summaries["R1"][0], C1)])
    spreads   = np.concatenate([sigma[np.isfinite(sigma)] for _, sigma in summaries.values()])
    maximum   = max(matrix_format.FREQUENCY_LINEAR_HZ, float(finite.max())) if finite.size else matrix_format.FREQUENCY_LINEAR_HZ
    sigma_max = float(spreads.max()) if spreads.size else 0.0
    scale     = cm.ScalarMappable(norm=colors.SymLogNorm(linthresh=matrix_format.FREQUENCY_LINEAR_HZ, vmin=0, vmax=maximum, base=10), cmap=matrix_format.FREQUENCY_CMAP)
    figures   = {}
    for name, values, sigma in (("F1", *summaries["F1"]), ("R1", *summaries["R1"]), ("C1", np.asarray(C1), None)):
        defined = np.isfinite(values)
        shades  = scale.to_rgba(values)[..., :3]
        if sigma is not None:
            strength = matrix_format.MIN_COLOR_STRENGTH + (1 - matrix_format.MIN_COLOR_STRENGTH) * (sigma / sigma_max if sigma_max > 0 else np.zeros_like(sigma))
            shades   = 1 + strength[..., None] * (shades - 1)
        shades[~defined] = matrix_format.UNDEFINED_COLOR
        fig, ax         = matrix_format.subplots(values.shape, colorbars=1 if sigma is None else 2)
        ax.pcolormesh(np.arange(len(slope_edges_V_s)), np.arange(len(amplitude_edges_V)), shades, edgecolors=matrix_format.CELL_EDGE_COLOR, linewidth=matrix_format.CELL_EDGE_WIDTH)
        note    = "mean rate" if sigma is None else "crossing-conditioned median" if name == "F1" else "time-conditioned median"
        style_matrix_axes(ax, amplitude_edges_V, slope_edges_V_s, note)
        divider = axes_grid1.make_axes_locatable(ax)
        hue_ax  = divider.append_axes("right", size=matrix_format.COLORBAR_SIZE, pad=matrix_format.HUE_PAD)
        bar     = fig.colorbar(scale, cax=hue_ax)
        bar.ax.text(*matrix_format.BAR_LABEL_POSITION, "Mean rate (Hz)" if sigma is None else "Median frequency (Hz)", transform=bar.ax.transAxes, color=matrix_format.HUE_LABEL_COLOR, rotation=90, rotation_mode="anchor", ha="left", va="center", fontsize=matrix_format.BAR_LABEL_SIZE)
        if sigma is not None:
            reference    = np.asarray(matrix_format.FREQUENCY_CMAP(1.0)[:3])
            pale         = 1 + matrix_format.MIN_COLOR_STRENGTH * (reference - 1)
            intensity    = cm.ScalarMappable(norm=colors.Normalize(0, 100), cmap=colors.LinearSegmentedColormap.from_list("frequency_spread", [pale, reference]))
            intensity_ax = divider.append_axes("right", size=matrix_format.COLORBAR_SIZE, pad=matrix_format.INTENSITY_PAD)
            inside_colorbar(fig, intensity, intensity_ax, matrix_format.FREQUENCY_SPREAD_LABEL, label_color=matrix_format.STRENGTH_LABEL_COLOR, ticks=matrix_format.INTENSITY_TICKS)
        if name == "R1":
            dc_column = int(np.searchsorted(slope_edges_V_s, 0))  # Innermost cell right of V' = 0.
            rows_n    = values.shape[0]
            for row in (1, rows_n // 4, rows_n // 2, 3 * rows_n // 4, rows_n - 2):  # DC event rate: C1 (mean crossing rate) in the slowest positive-slope cell.
                ax.text(dc_column + 1, row + .5, f"← {C1[row, dc_column]:.0f} xps", ha="left", va="center", fontsize=1.5 * matrix_format.NOTE_SIZE, bbox={"facecolor": "white", "alpha": .5, "edgecolor": "none", "pad": 1})  # The arrow points at the cell's right edge.
        matrix_format.title(fig, name)
        figures[name] = (fig, ax)
    return figures


def plot_signal_matrix(D1, amplitude_edges_V, slope_edges_V_s):
    """Draw log-scaled probabilities from transparent white to opaque black at 1E-1."""
    fig, ax   = matrix_format.subplots(np.shape(D1), colorbars=1)
    occupancy = draw_signal_matrix(fig, ax, D1, amplitude_edges_V, slope_edges_V_s)
    matrix_format.title(fig, matrix_format.D1_TITLE.format(occupancy=100 * occupancy))
    return fig, ax


def plot_signal_matrices(matrices, amplitude_edges_V, slope_edges_V_s):
    """Draw signal-grid probability matrices side by side from {name: (matrix, note)}."""
    single, _ = matrix_format.subplots(np.shape(next(iter(matrices.values()))[0]), colorbars=1)
    width, height = single.get_size_inches()
    plt.close(single)
    fig, axes = plt.subplots(1, len(matrices), figsize=(width * len(matrices), height + .3), layout="none")
    fig.subplots_adjust(left=.07, right=.9, top=.85, wspace=.5)
    for ax, (name, (matrix, note)) in zip(np.atleast_1d(axes), matrices.items()):
        occupancy = draw_signal_matrix(fig, ax, matrix, amplitude_edges_V, slope_edges_V_s, note)
        ax.text(.5, 1.1, f"{name} (occupancy {100 * occupancy:.1f}%)", transform=ax.transAxes, ha="center", va="bottom")
    return fig, axes


def draw_signal_matrix(fig, ax, D1, amplitude_edges_V, slope_edges_V_s, note=matrix_format.D1_NOTE):
    """Draw one log-scaled probability matrix with its colorbar on an existing axis; return effective occupancy."""
    probability = np.asarray(D1)
    positive    = probability[probability > 0]
    entropy     = -np.sum(positive * np.log(positive))
    occupancy   = np.exp(entropy) / probability.size  # Effective occupied fraction includes empty cells in the grid size.
    cmap     = matrix_format.D1_CMAP.copy()
    cmap.set_bad((1, 1, 1, 0))
    mesh     = ax.pcolormesh(np.arange(len(slope_edges_V_s)), np.arange(len(amplitude_edges_V)), np.ma.masked_less_equal(probability, 0), cmap=cmap, norm=colors.LogNorm(*matrix_format.D1_LIMITS, clip=True), edgecolors=matrix_format.CELL_EDGE_COLOR, linewidth=matrix_format.CELL_EDGE_WIDTH)
    style_matrix_axes(ax, amplitude_edges_V, slope_edges_V_s, note)
    divider  = axes_grid1.make_axes_locatable(ax)
    bar_axis = divider.append_axes("right", size=matrix_format.COLORBAR_SIZE, pad=matrix_format.HUE_PAD)
    bar      = inside_colorbar(fig, mesh, bar_axis, matrix_format.D1_LABEL, label_color=matrix_format.STRENGTH_LABEL_COLOR, ticks=matrix_format.D1_TICKS)
    bar.formatter = ticker.FuncFormatter(lambda value, position: f"1E{int(round(np.log10(value)))}")
    bar.update_ticks()
    bar.ax.axhline(1 / probability.size, color=matrix_format.D1_REFERENCE_COLOR, linewidth=matrix_format.GUIDE_WIDTH, label="Uniform occupancy")
    bar.ax.set_ylim(*matrix_format.D1_LIMITS)
    return occupancy


def save_matrix(fig, filename):
    """Save a transparent matrix figure at its original canvas size for aligned overlays."""
    filename = pathlib.Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"savefig.bbox": None}):
        fig.savefig(filename, dpi=matrix_format.EXPORT_DPI, transparent=True, facecolor="none", edgecolor="none")
