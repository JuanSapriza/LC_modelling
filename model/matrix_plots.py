"""Visualization only; characterization and scientific definitions live in matrices.py."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.cm import ScalarMappable

from figures.format import paper
from model.matrices import implicit_edges


WIDTH_CMAP = LinearSegmentedColormap.from_list("blue_purple_red", ["blue", "purple", "red"], N=257)
MISSING_COLOR = np.array([0.8, 0.8, 0.8])


def width_colors(bundle, deviation_reference_V=None, dispersion_reference_V=None):
    """Equal-weight valid cells define the reference; no dataset/event weighting."""
    if bundle.W is None:
        raise ValueError("Bundle contains no width matrix")
    valid = bundle.width_valid
    if not np.any(valid):
        raise ValueError("Bundle has no supported width cells to visualize")
    mean = np.sum(bundle.W * bundle.width_bins_V, axis=2)
    sigma = np.sqrt(np.maximum(0.0, np.sum(bundle.W * (bundle.width_bins_V - mean[:, :, None])**2, axis=2)))
    global_mean = float(np.mean(mean[valid]))
    deviation = mean - global_mean
    hue_reference = max(global_mean, float(np.max(np.abs(deviation[valid]))), 1e-15) if deviation_reference_V is None else float(deviation_reference_V)
    white_reference = max(global_mean, 1e-15) if dispersion_reference_V is None else float(dispersion_reference_V)
    if hue_reference <= 0 or white_reference <= 0:
        raise ValueError("Color reference scales must be positive")
    norm = Normalize(-hue_reference, hue_reference, clip=True)
    hue = WIDTH_CMAP(norm(np.nan_to_num(deviation)))[..., :3]
    whiteness = np.clip(np.nan_to_num(sigma / white_reference, nan=1.0), 0, 1)
    colors = hue * (1 - whiteness[..., None]) + whiteness[..., None]
    colors[~valid] = MISSING_COLOR
    return colors, {"mean_V": mean, "sigma_V": sigma, "global_mean_V": global_mean, "deviation_reference_V": hue_reference, "dispersion_reference_V": white_reference}


def plot_D1(dataset, ax=None, logarithmic=True):
    if ax is None:
        _, ax = paper.subplots()
    values = np.ma.masked_less_equal(dataset.D1.T, 0.0)
    positive = dataset.D1[dataset.D1 > 0]
    norm = None
    if logarithmic and len(positive):
        low, high = float(positive.min()), float(positive.max())
        norm = LogNorm(max(low, 1e-15), max(high, low * (1 + 1e-6)))
    image = ax.pcolormesh(implicit_edges(dataset.amplitude_bins_V), implicit_edges(dataset.derivative_bins_V_s), values, norm=norm, cmap=paper.HEATMAP_CMAP, shading="flat", edgecolors="none", linewidth=0, antialiased=False, rasterized=True)
    ax.figure.colorbar(image, ax=ax, label="Time probability mass")
    ax.set(xlabel="Input amplitude (V)", ylabel="Input derivative (V/s)", title=f"D1: dataset occupancy ({dataset.coverage:.1%} covered)")
    return ax.figure, ax


def plot_matrices(bundle, power_bundle=None, *, deviation_reference_V=None, dispersion_reference_V=None):
    """Plot only W1 and P1 in paper format, retaining W1's custom hue/whitening.

    Separate width/power bundles use their native grids. A combined bundle is also accepted.
    Returns (figure, axes); does not show or save the figure.
    """
    power_bundle = bundle if power_bundle is None else power_bundle
    if bundle.adc_name != power_bundle.adc_name:
        raise ValueError("Width and power bundles must describe the same ADC")
    fig, axes = paper.subplots(ncols=2, columns=2, height_in=4.0, constrained_layout=True)
    V, DV = bundle.amplitude_bins_V, bundle.derivative_bins_V_s
    xedges, yedges = implicit_edges(V), implicit_edges(DV)
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    if bundle.W is not None and np.any(bundle.width_valid):
        colors, stats = width_colors(bundle, deviation_reference_V, dispersion_reference_V)
        if np.allclose(np.diff(DV), DV[1] - DV[0]):
            axes[0].imshow(colors.transpose(1, 0, 2), origin="lower", aspect="auto", extent=extent, interpolation="nearest")
        else:
            axes[0].pcolormesh(xedges, yedges, colors.transpose(1, 0, 2), shading="flat", edgecolors="none", linewidth=0, antialiased=False, rasterized=True)
        href = stats["deviation_reference_V"]
        norm = Normalize(-href, href)
        fig.colorbar(ScalarMappable(norm=norm, cmap=WIDTH_CMAP), ax=axes[0], label="Mean width deviation (V)")
    else:
        axes[0].text(0.5, 0.5, "No supported width PMFs", ha="center", transform=axes[0].transAxes)
    axes[0].set(xlabel="Input amplitude (V)", ylabel="Input derivative (V/s)", title="W1: mean deviation / dispersion")
    axes[0].set_xlim(xedges[0], xedges[-1])
    axes[0].set_ylim(yedges[0], yedges[-1])
    finite = np.isfinite(bundle.cancellation_slope_V_s)
    if np.any(finite):
        axes[0].plot(V, bundle.cancellation_slope_V_s, color=paper.BLACK, linestyle="--", label="Local cancellation estimate")
        paper.style_legend(axes[0].legend())
    power_xedges = implicit_edges(power_bundle.power_axis_V)
    power_yedges = implicit_edges(power_bundle.derivative_bins_V_s)
    if power_bundle.P is not None:
        # Idle-only cells are measured power, not blank/missing cells. White denotes zero.
        power_cmap = paper.HEATMAP_CMAP.with_extremes(bad=paper.LIGHT_GRAY)
        image = axes[1].pcolormesh(power_xedges, power_yedges, np.ma.masked_invalid(power_bundle.P.T * 1e6), cmap=power_cmap, vmin=0.0, shading="flat", edgecolors="none", linewidth=0, antialiased=False, rasterized=True)
        fig.colorbar(image, ax=axes[1], label="Average supply power (µW)")
    axes[1].set(xlabel="Input amplitude (V)", ylabel="Input derivative (V/s)", title="P1: average power")
    axes[1].set_xlim(power_xedges[0], power_xedges[-1])
    axes[1].set_ylim(power_yedges[0], power_yedges[-1])
    fig.suptitle(bundle.adc_name)
    return fig, axes
