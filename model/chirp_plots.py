"""Trace-independent presentation of chirp width cells and undefined-cell reasons."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import cm
from matplotlib import ticker
from matplotlib.ticker import PercentFormatter
from mpl_toolkits import axes_grid1


def bin_label(low, high):
    """Label a left-inclusive bin, including infinite overflow limits."""
    return f"[{low:g}, {high:g})"


def clamped_edges(edges):
    """Place infinite overflow edges one full bin beyond the finite ends."""
    edges  = np.asarray(edges, dtype=float)
    finite = edges[np.isfinite(edges)]
    return np.where(edges == -np.inf, finite[0] - (finite[1] - finite[0]), np.where(edges == np.inf, finite[-1] + (finite[-1] - finite[-2]), edges))


def slope_position(edges, value):
    """Fractional position of a slope value on the equal-width slope axis, log-interpolated inside its cell."""
    index = int(np.searchsorted(edges, value, side="right")) - 1
    if edges[index] == value: return float(index)
    low, high = abs(edges[index]), abs(edges[index + 1])
    if low <= 0 or high <= 0 or not np.isfinite(high) or high == low: return float(index)
    magnitude = abs(value)
    return index + (np.log10(magnitude) - np.log10(low)) / (np.log10(high) - np.log10(low))


def slope_ticks(slope_edges_V_s):
    """Label zero and decades of magnitude at least one on the equal-width slope axis."""
    edges   = np.asarray(slope_edges_V_s, dtype=float)
    finite  = edges[np.isfinite(edges)]
    lowest  = max(0, int(np.ceil(np.log10(finite[finite > 0].min()))))
    highest = int(np.floor(np.log10(finite.max())))
    zero_index = int(np.searchsorted(edges, 0, side="right")) - 1
    ticks      = [(zero_index + .5, "0")]
    for exponent in range(lowest, highest + 1):
        for value in (10.0**exponent, -(10.0**exponent)):
            index = int(np.searchsorted(edges, value, side="right")) - 1
            if edges[index] != value and edges[index] < 0 < edges[index + 1]: continue  # Decade falls inside the zero cell.
            ticks.append((slope_position(edges, value), f"{value:g}"))
    order     = np.argsort([position for position, _ in ticks])
    positions = np.asarray([position for position, _ in ticks])[order]
    labels    = [label for _, label in ticks]
    return positions, [labels[i] for i in order]


def slope_minor_ticks(slope_edges_V_s):
    """Place unlabeled logarithmic ticks within the finite positive and negative slope ranges."""
    edges     = np.asarray(slope_edges_V_s, dtype=float)
    positive  = edges[np.isfinite(edges) & (edges > 0)]
    positions = []
    for exponent in range(int(np.floor(np.log10(positive.min()))), int(np.floor(np.log10(positive.max()))) + 1):
        for multiple in range(1, 10):
            value = multiple * 10.0**exponent
            if value < positive.min() or value > positive.max() or (multiple == 1 and exponent >= 0): continue
            positions.extend([slope_position(edges, -value), slope_position(edges, value)])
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


RELATIVE_CMAP = colors.LinearSegmentedColormap.from_list("blue_green_red", ["blue", "green", "red"], N=257)  # Blue below, green at, red above the global median.


def color_scale(color_mode):
    """Return the shared cell/colorbar scale and its label."""
    if color_mode == "relative": return cm.ScalarMappable(norm=colors.Normalize(0, 200, clip=True), cmap=RELATIVE_CMAP), "Cell median (% of global median width)"
    if color_mode == "difference": return cm.ScalarMappable(norm=colors.Normalize(-200, 200, clip=True), cmap="RdYlGn"), "Cell median deviation (% of global median width)"
    if color_mode == "difference signed": return cm.ScalarMappable(norm=colors.Normalize(-200, 200, clip=True), cmap="RdYlGn"), "Direction-signed median deviation (% of global median width)"
    raise ValueError(f"Unknown color mode: {color_mode}")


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
    rgb      = 1.0 + strength[..., None] * (hue - 1.0)
    rgb[~valid] = .75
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
    """Connect known boundary points with straight lines across undefined cells."""
    known = {point for x, y in direction_interfaces(directions, amplitude_edges_V, interpolate=False) for point in zip(x, y)}
    lines = []
    for line in joined_interfaces(direction_interfaces(directions, amplitude_edges_V)):
        points = line.T
        keep   = [index for index, point in enumerate(points) if tuple(point) in known or index in (0, len(points) - 1)]
        lines.append(points[keep].T)
    return lines


def inside_colorbar(fig, scale, axis, label, label_color="white", ticks=None):
    """Draw a colorbar with visible right-hand ticks and a bottom-aligned label inside it."""
    bar = fig.colorbar(scale, cax=axis, format=PercentFormatter(), ticks=ticks)
    bar.ax.tick_params(axis="y", which="major", right=True, labelright=True, left=False, labelleft=False, colors="black")
    bar.ax.text(.5, .025, label, transform=bar.ax.transAxes, color=label_color, rotation=90, rotation_mode="anchor", ha="left", va="center", fontsize=8)
    return bar


def plot_width_matrices(WW, medians_V, sigma_V, baseline_width_V, directions, amplitude_edges_V, slope_edges_V_s, color_mode="difference"):
    """Draw WW with equal-width log-reading slope cells, gray undefined cells, black direction interfaces, and a mode colorbar."""
    defined             = np.asarray([[cell is not None for cell in row] for row in WW])
    sigma_max           = float(np.max(sigma_V[defined])) if np.any(defined) else 0.0
    shades              = cell_colors(WW, medians_V, sigma_V, baseline_width_V, sigma_max, color_mode)
    positions           = np.arange(len(slope_edges_V_s), dtype=float)   # Equal cell widths; the ticks carry the log slope values.
    fig, ax             = plt.subplots(figsize=(5, 5.2), layout="none")
    amplitude_positions = np.arange(len(amplitude_edges_V), dtype=float)
    amplitude_limits    = clamped_edges(amplitude_edges_V)
    fig.subplots_adjust(left=.13, right=.85, bottom=.14, top=.87)  # Reserve canvas space for the outer colorbar tick labels.
    ax.pcolormesh(positions, amplitude_positions, shades, edgecolors="gray", linewidth=.4)
    for x, y in division_lines(directions, amplitude_edges_V): ax.plot(x, y, color="black", linewidth=1.5, linestyle="--", dash_capstyle="butt", zorder=4)
    tick_positions, tick_labels = slope_ticks(slope_edges_V_s)
    ax.set_xticks(tick_positions, tick_labels)
    ax.set_xticks(slope_minor_ticks(slope_edges_V_s), minor=True)
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(axis="x", which="minor", length=2)
    voltage_ticks = ticker.MaxNLocator(nbins=7).tick_values(amplitude_limits[0], amplitude_limits[-1])
    voltage_ticks = voltage_ticks[(voltage_ticks >= amplitude_limits[0]) & (voltage_ticks <= amplitude_limits[-1])]
    ax.set_yticks(np.interp(voltage_ticks, amplitude_limits, amplitude_positions), [f"{value:g}" for value in voltage_ticks])
    zero_column = int(np.searchsorted(slope_edges_V_s, 0, side="right")) - 1
    ax.axvline(zero_column + .5, color="gray", linewidth=1.5)
    if amplitude_limits[0] <= .5 <= amplitude_limits[-1]: ax.axhline(np.interp(.5, amplitude_limits, amplitude_positions), color="gray", linewidth=1.5)
    ax.set_aspect("equal")                             # Every cell, including overflow rows, is square.
    ax.set_xlim(positions[0], positions[-1])
    ax.set_ylim(amplitude_positions[0], amplitude_positions[-1])
    ax.set_xlabel("Input slope (V/s)")
    ax.set_ylabel("Input voltage (V)")
    ax.set_title("WW — cell normalization")
    scale, _      = color_scale(color_mode)
    divider       = axes_grid1.make_axes_locatable(ax)
    hue_axis      = divider.append_axes("right", size="7%", pad=.12)
    strength_axis = divider.append_axes("right", size="7%", pad=.55)
    hue_label     = {"relative": "Relative median (%)", "difference": "Median difference (%)", "difference signed": "Signed median difference (%)"}[color_mode]
    inside_colorbar(fig, scale, hue_axis, hue_label)
    reference     = plt.get_cmap("RdYlGn")(0.0)[:3]        # Red at the bottom of the difference colormap.
    intensity_map = colors.LinearSegmentedColormap.from_list("white_to_red", ["white", reference])
    intensity     = cm.ScalarMappable(norm=colors.Normalize(0, 100), cmap=intensity_map)
    inside_colorbar(fig, intensity, strength_axis, "Intensity: 100 × σ / σ_max", label_color="black", ticks=np.arange(0, 101, 20))
    fig.suptitle(f"Median width: {baseline_width_V * 1e3:1.1f} mV")
    return fig, ax
