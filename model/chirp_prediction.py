"""Predictions using saved characterization matrices and input occupancy only."""

import numpy as np

from model import distributions


def remap_occupancy(D1, source_amplitude_edges, source_slope_edges, target_amplitude_edges, target_slope_edges):
    """Split each source cell's mass equally among overlapping target cells, including overflow bins."""
    transfers = []
    for source, target in ((source_amplitude_edges, target_amplitude_edges), (source_slope_edges, target_slope_edges)):
        source   = np.asarray(source)
        target   = np.asarray(target)
        overlaps = (target[:-1, None] < source[None, 1:]) & (target[1:, None] > source[None, :-1])
        totals   = overlaps.sum(axis=0)
        if np.any(totals == 0): raise ValueError("Target grid must cover every source bin")
        transfers.append(overlaps / totals)
    return transfers[0] @ np.asarray(D1) @ transfers[1].T


def weighted_metrics(values, weights, coverage=1.0):
    """Compute common weighted statistics without hiding unsupported probability mass."""
    values, weights = np.broadcast_arrays(np.asarray(values, dtype=float), np.asarray(weights, dtype=float))
    metrics         = dict.fromkeys(("mean", "median", "sigma", "three_sigma"), np.nan)
    occupied        = weights > 0
    if not np.isclose(coverage, 1, rtol=0, atol=1e-10) or np.any(occupied & ~np.isfinite(values)): return metrics
    mean            = distributions.distribution_mean(values[occupied], weights[occupied])
    sigma           = distributions.distribution_sigma(values[occupied], weights[occupied])
    metrics.update(mean=mean, median=distributions.distribution_median(values[occupied], weights[occupied]), sigma=sigma, three_sigma=3 * sigma)
    return metrics


def frequency_matrices(W1, baseline_width_V, deviation_centers, width_edges_V, slope_centers_V_s, undefined_reasons):
    """Transform width-bin masses into crossing frequencies, time probabilities and mean cell rates."""
    shape       = (len(W1), len(W1[0]), len(deviation_centers))
    frequencies = np.full(shape, np.nan)
    F1          = np.full(shape, np.nan)
    R1          = np.full(shape, np.nan)
    C1          = np.full(shape[:2], np.nan)
    widths      = baseline_width_V * (1 + np.asarray(deviation_centers, dtype=float))
    for row, cells in enumerate(W1):
        for column, mass in enumerate(cells):
            if mass is None:
                if undefined_reasons[row][column] == "no crossings":
                    C1[row, column]             = 0
                    frequencies[row, column, 0] = 0
                    R1[row, column]             = 0
                    R1[row, column, 0]          = 1
                continue
            cell_widths = widths.copy()
            # The zero-width representative uses the finite positive edge agreed for this bin.
            for index in np.flatnonzero(cell_widths == 0):
                edges              = np.asarray(width_edges_V[row][column][index:index + 2])
                edges              = edges * np.sign(edges[1] - edges[0])
                cell_widths[index] = np.max(edges[np.isfinite(edges)])
            with np.errstate(divide="ignore", invalid="ignore"):
                frequency = np.abs(slope_centers_V_s[column] / cell_widths)
            frequency[~np.isfinite(frequency)] = np.nan
            frequencies[row, column]          = frequency
            F1[row, column]                   = mass
            occupied                          = np.asarray(mass) > 0
            if np.any(occupied & (~np.isfinite(frequency) | (frequency <= 0))): continue
            duration_mass                     = np.divide(mass, frequency, out=np.zeros_like(frequency), where=occupied)
            R1[row, column]                   = duration_mass / duration_mass.sum()
            C1[row, column]                   = np.sum(frequency[occupied] * R1[row, column, occupied])
    return frequencies, F1, R1, C1


def matrix_samples(D1, values, probabilities=None, rates=None, excluded=None):
    """Flatten a matrix into values and weights; excluded cells carry no weight and coverage is over the rest."""
    occupancy = np.asarray(D1, dtype=float)
    excluded  = np.zeros(occupancy.shape, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)
    excluded_mass = float(occupancy[excluded].sum())
    occupancy = np.where(excluded, 0, occupancy)
    values    = np.asarray(values, dtype=float)
    if probabilities is None:
        probabilities = np.ones_like(values)
    probabilities = np.asarray(probabilities, dtype=float)
    supported     = np.isfinite(values) | (probabilities == 0)
    if values.ndim == 3:
        supported = np.all(supported & np.isfinite(probabilities), axis=-1)
    if rates is not None:
        supported = (supported | (rates == 0)) & np.isfinite(rates)
    supported = supported | excluded
    remaining = occupancy.sum()
    coverage  = float(occupancy[supported].sum() / remaining) if remaining > 0 else np.nan
    weights   = np.where(supported, occupancy, 0)
    if rates is not None: weights = weights * np.where(np.isfinite(rates), rates, 0)
    if values.ndim == 3: weights = weights[..., None] * np.nan_to_num(probabilities, nan=0)
    return {"values": values.ravel(), "weights": weights.ravel(), "coverage": coverage, "excluded_mass": excluded_mass}


def power_distribution(D1, P1):
    """Weight each cell-average power by D1 without redistributing unsupported time."""
    occupancy = np.asarray(D1, dtype=float)
    power     = np.asarray(P1, dtype=float)
    if power.ndim != 2 or occupancy.shape != power.shape: raise ValueError("Power D1 and P1 must share the same 2D input grid")
    if not np.all(np.isfinite(occupancy)) or np.any(occupancy < 0) or not np.isclose(occupancy.sum(), 1): raise ValueError("D1 must contain nonnegative finite probabilities summing to one")
    supported = np.isfinite(power)
    mass      = np.where(supported, occupancy, 0).ravel()
    coverage  = float(occupancy[supported].sum())
    return mass, coverage


def power_metrics(D1, P1):
    """Summarize the weighted cell-average powers directly, independently of plot bins."""
    mass, coverage = power_distribution(D1, P1)
    metrics        = weighted_metrics(np.asarray(P1).ravel(), mass, coverage)
    return metrics, mass, coverage
