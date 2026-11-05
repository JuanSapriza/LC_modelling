"""Small distribution calculations shared by matrix and simulation measurements."""

from dataclasses import dataclass
import numpy as np


@dataclass
class PowerDistribution:
    power_W: np.ndarray
    time_mass: np.ndarray


def inverse_frequency_distribution(F1, frequency_bins_Hz):
    """R1 = (F1/fₓ)/Σ(F1/fₓ), over ALL finite entries, not independently per cell.

    Unsupported entries remain NaN; zero mass at nonpositive fₓ stays zero.
    """
    mass, frequency = np.broadcast_arrays(np.asarray(F1, dtype=float), np.asarray(frequency_bins_Hz, dtype=float))
    known = np.isfinite(mass)
    positive_frequency = np.isfinite(frequency) & (frequency > 0)
    if np.any(np.isinf(mass)) or np.any(mass[known] < 0) or np.any(known & (mass > 0) & ~positive_frequency):
        raise ValueError("Inverse-frequency weighting requires nonnegative masses and positive finite occupied frequencies")
    weighted = np.where(known, 0.0, np.nan)
    np.divide(mass, frequency, out=weighted, where=known & positive_frequency)
    total = np.nansum(weighted)
    return weighted / total if total > 0 else weighted


def distribution_mean(values, mass):
    values, mass = np.asarray(values), np.asarray(mass)
    total = mass.sum()
    return float(np.sum(values * mass) / total) if total > 0 else np.nan


def distribution_sigma(values, mass):
    mean = distribution_mean(values, mass)
    return float(np.sqrt(np.sum(mass * (np.asarray(values) - mean)**2) / np.sum(mass))) if np.sum(mass) > 0 else np.nan


def distribution_median(values, mass):
    """Weighted median; an exact half-mass boundary uses the adjacent-value midpoint.

    Equal weights therefore agree with np.median, including even sample counts.
    """
    values, mass = np.broadcast_arrays(values, mass)
    valid = np.isfinite(values) & np.isfinite(mass) & (mass > 0)
    if not np.any(valid):
        return np.nan
    order = np.argsort(values[valid])
    x, p = values[valid][order], mass[valid][order]
    cumulative, half = np.cumsum(p), .5 * p.sum()
    boundary = np.flatnonzero(np.isclose(cumulative, half, rtol=1e-12, atol=0))
    if len(boundary) and boundary[0] + 1 < len(x):
        return float(.5 * (x[boundary[0]] + x[boundary[0] + 1]))
    index = min(int(np.searchsorted(cumulative, half, side="left")), len(x) - 1)
    return float(x[index])


def directional_means(widths_V, directions, mass):
    """Normalize each directional half independently, preserving a missing half as NaN."""
    widths, directions, mass = np.broadcast_arrays(widths_V, directions, mass)
    return tuple(distribution_mean(widths[directions == sign], mass[directions == sign]) for sign in (1, -1))


def directional_medians(widths_V, directions, mass):
    widths, directions, mass = np.broadcast_arrays(widths_V, directions, mass)
    return tuple(distribution_median(widths[directions == sign], mass[directions == sign]) for sign in (1, -1))


def normalized_error(model_value, measured_value, reference):
    """Signed error as a fraction of an explicit reference; zero/unknown gives N/A."""
    return float((model_value - measured_value) / reference) if np.isfinite(reference) and reference > 0 else np.nan


def three_sigma_reference(mean, sigma):
    """Conventional μ+3σ reference, not an observed or guaranteed maximum."""
    return float(mean + 3 * sigma)


def width_asymmetry(positive_width_V, negative_width_V):
    return float(positive_width_V - negative_width_V)


def normalized_width_asymmetry(asymmetry_V, mean_width_V):
    """Fraction of the corresponding overall mean width; multiply by 100 for percent."""
    return float(asymmetry_V / mean_width_V) if mean_width_V > 0 else np.nan


def crossing_drift(positive_rate_Hz, negative_rate_Hz):
    """Signed directional event-probability difference, in nominal levels per event."""
    total = positive_rate_Hz + negative_rate_Hz
    return float((positive_rate_Hz - negative_rate_Hz) / total) if total > 0 else np.nan


def drift_per_second(drift_per_crossing, crossing_rate_Hz):
    """Nominal levels/s. No events means zero drift rate, but undefined drift/event."""
    if not np.isfinite(crossing_rate_Hz):
        return np.nan
    return float(drift_per_crossing * crossing_rate_Hz) if crossing_rate_Hz > 0 else 0.0


def drift_voltage(drift_levels, reconstruction_step_V):
    return float(drift_levels * reconstruction_step_V)


def power_histogram(time_s, power_W, power_bins_W=None):
    """Time PMF of a native left-held power trace, optionally on characterization bins.

    Without a bin axis, use exact distinct simulated levels, avoiding binning bias.
    Explicit bins never silently discard power outside their support.
    """
    time, power = np.asarray(time_s, dtype=float), np.asarray(power_W, dtype=float)
    if time.ndim != 1 or len(time) < 2 or power.shape != time.shape or np.any(np.diff(time) <= 0) or not np.all(np.isfinite(time)) or not np.all(np.isfinite(power)) or np.any(power < 0):
        raise ValueError("Power requires matching finite nonnegative values and increasing timestamps")
    dt = np.diff(time)
    if power_bins_W is None:
        bins, inverse = np.unique(power[:-1], return_inverse=True)
        mass = np.bincount(inverse, weights=dt, minlength=len(bins))
    else:
        from model.matrices import implicit_edges, uniform_axis
        bins = uniform_axis(power_bins_W, "Power")
        mass = np.histogram(power[:-1], bins=implicit_edges(bins), weights=dt)[0]
        if not np.isclose(mass.sum(), dt.sum(), rtol=1e-10, atol=1e-14):
            raise ValueError("Power bins do not cover the simulation trace")
    return PowerDistribution(bins, mass / dt.sum())


def extract_power_metrics(distribution):
    """Mean and population sigma of a full instantaneous-power distribution.

    Missing time invalidates ALL full-record moments, not only the variance.
    """
    power, mass = np.asarray(distribution.power_W), np.asarray(distribution.time_mass)
    valid = np.isfinite(power) & np.isfinite(mass)
    if not np.all(np.isfinite(mass)) or not np.isclose(mass[valid].sum(), 1.0, rtol=0, atol=1e-8):
        return np.nan, np.nan
    mean = float(np.sum(power[valid] * mass[valid]))
    return mean, float(np.sqrt(np.sum(mass[valid] * (power[valid] - mean)**2)))


def extract_power_median(distribution):
    power, mass = np.asarray(distribution.power_W), np.asarray(distribution.time_mass)
    valid = np.isfinite(power) & np.isfinite(mass)
    if not np.all(np.isfinite(mass)) or not np.isclose(mass[valid].sum(), 1, rtol=0, atol=1e-8):
        return np.nan
    return distribution_median(power[valid], mass[valid])
