"""Power predictions using saved characterization matrices and input occupancy only."""

import numpy as np

from model import distributions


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
    metrics        = dict.fromkeys(("mean", "median", "sigma", "three_sigma"), np.nan)
    if not np.isclose(coverage, 1, rtol=0, atol=1e-10): return metrics, mass, coverage
    occupied       = mass > 0
    values         = np.asarray(P1).ravel()[occupied]
    weights        = mass[occupied]
    mean           = distributions.distribution_mean(values, weights)
    sigma          = distributions.distribution_sigma(values, weights)
    metrics.update(mean=mean, median=distributions.distribution_median(values, weights), sigma=sigma, three_sigma=3 * sigma)
    return metrics, mass, coverage
