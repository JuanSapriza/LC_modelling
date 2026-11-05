"""Matrix-only conditioning: count weights D1*C1, then F1/fₓ for time-weighted R1."""

from dataclasses import dataclass
import numpy as np
from model.matrices import DatasetPMF
from model.distributions import PowerDistribution, extract_power_metrics, distribution_mean, distribution_sigma, distribution_median, directional_means, directional_medians


@dataclass
class WeightedWidths:
    width_bins_V: np.ndarray
    derivative_bins_V_s: np.ndarray
    crossing_rate_mass_Hz: np.ndarray  # (slope, width); Σ_V D1 * C1 * W1.
    C1_Hz: np.ndarray                 # (amplitude, slope); D1 * C1, not raw C1 or μ(fₓ).
    supported_time: float


@dataclass
class WeightedFrequencies:
    frequency_bins_Hz: np.ndarray
    crossing_rate_mass_Hz: np.ndarray  # (slope, fₓ); Σ_V D1 * C1 * F1.
    supported_time: float


@dataclass
class WeightedRates:
    frequency_bins_Hz: np.ndarray
    time_mass_by_slope: np.ndarray  # (slope, fₓ); globally normalized Σ_V D1 * C1 * R1.
    supported_time: float


WeightedPower = PowerDistribution


def uniform_D1(amplitude_bins_V, derivative_bins_V_s):
    shape = (len(amplitude_bins_V), len(derivative_bins_V_s))
    return DatasetPMF(np.asarray(amplitude_bins_V), np.asarray(derivative_bins_V_s), np.full(shape, 1.0 / np.prod(shape)), 1.0, 1.0)


def weighted_widths(D1, C1, W1, width_bins_V, derivative_bins_V_s):
    """One C1 value weights a whole cell; no additional per-width frequency bias."""
    valid_rate = np.isfinite(C1)
    valid_width = np.all(np.isfinite(W1), axis=2)
    cell_rates = D1 * np.where(valid_rate, C1, 0.0)
    joint = cell_rates[:, :, None] * np.where(valid_width[:, :, None], W1, 0.0)
    return WeightedWidths(width_bins_V, derivative_bins_V_s, joint.sum(axis=0), cell_rates, float(np.sum(D1 * valid_width * valid_rate)))


def weighted_frequencies(D1, C1, F1, frequency_bins_Hz):
    valid = np.isfinite(C1) & np.all(np.isfinite(F1), axis=2)
    cell_rates = D1 * np.where(np.isfinite(C1), C1, 0.0)
    joint = cell_rates[:, :, None] * np.where(valid[:, :, None], F1, 0.0)
    return WeightedFrequencies(frequency_bins_Hz, joint.sum(axis=0), float(np.sum(D1 * valid)))


def weighted_rates(D1, C1, R1, frequency_bins_Hz):
    """R1C = normalize(Σ_V D1*C1*R1), equivalent to normalize(F1C/fₓ).

    R1's single global normalization cancels; never normalize it cell by cell.
    """
    valid = np.isfinite(C1) & np.all(np.isfinite(R1), axis=2)
    cell_rates = D1 * np.where(np.isfinite(C1), C1, 0.0)
    mass = np.sum(cell_rates[:, :, None] * np.where(valid[:, :, None], R1, 0.0), axis=0)
    total = mass.sum()
    return WeightedRates(frequency_bins_Hz, mass / total if total > 0 else mass, float(np.sum(D1 * valid)))


def weighted_power(D1, P1, power_bins_W):
    valid = np.all(np.isfinite(P1), axis=2)
    mass = np.sum(D1[:, :, None] * np.where(valid[:, :, None], P1, 0.0), axis=(0, 1))
    return PowerDistribution(power_bins_W, mass)


def get_weighted_characterization(D1, W1, P1, *, variant="x"):
    """Return W1C, P1C, F1C, R1C from native matrices only. x is the primary variant."""
    for name, bundle in [("width", W1), ("power", P1)]:
        if not np.array_equal(D1[name].amplitude_bins_V, bundle.amplitude_bins_V) or not np.array_equal(D1[name].derivative_bins_V_s, bundle.derivative_bins_V_s):
            raise ValueError(f"{name} D1 and characterization must use the same grid")
    if W1.settings.get("sampling_kind") == "fixed_rate":
        raise ValueError("LC crossing conditioning is not a fixed-rate conversion model")
    if P1.power_histogram is None or P1.power_bins_W is None:
        raise ValueError("Power metrics require instantaneous-power histograms; recharacterize")
    if variant not in ("x", "xs"):
        raise ValueError("Width variant must be x or xs")
    W, C, F, R = (W1.W1x, W1.C1, W1.F1, W1.R1) if variant == "x" else (W1.W1xs, W1.C1xs, W1.F1xs, W1.R1xs)
    if W is None or C is None or F is None or R is None:
        raise ValueError("W1, F1, globally normalized R1 and count-rate C1 are required; recharacterize")
    if C.shape != W.shape[:2] or R.shape != F.shape:
        raise ValueError("C1 must be 2D and R1 must share the F1 frequency axis; recharacterize")
    W1C = weighted_widths(D1["width"].D1, C, W, W1.width_bins_V, W1.derivative_bins_V_s)
    F1C = weighted_frequencies(D1["width"].D1, C, F, W1.frequency_bins_Hz)
    R1C = weighted_rates(D1["width"].D1, C, R, W1.frequency_bins_Hz)
    P1C = weighted_power(D1["power"].D1, P1.power_histogram, P1.power_bins_W)
    return W1C, P1C, F1C, R1C


def extract_width_metrics(W1C):
    mass = W1C.crossing_rate_mass_Hz.sum(axis=0)
    return distribution_mean(W1C.width_bins_V, mass), distribution_sigma(W1C.width_bins_V, mass)


def extract_width_median(W1C):
    return distribution_median(W1C.width_bins_V, W1C.crossing_rate_mass_Hz.sum(axis=0))


def extract_directional_widths(W1C):
    return directional_means(W1C.width_bins_V[None, :], np.sign(W1C.derivative_bins_V_s)[:, None], W1C.crossing_rate_mass_Hz)


def extract_directional_width_medians(W1C):
    return directional_medians(W1C.width_bins_V[None, :], np.sign(W1C.derivative_bins_V_s)[:, None], W1C.crossing_rate_mass_Hz)


def extract_frequency_mean(F1C):
    return distribution_mean(F1C.frequency_bins_Hz, F1C.crossing_rate_mass_Hz.sum(axis=0))


def extract_frequency_median(F1C):
    return distribution_median(F1C.frequency_bins_Hz, F1C.crossing_rate_mass_Hz.sum(axis=0))


def extract_frequency_sigma(F1C):
    return distribution_sigma(F1C.frequency_bins_Hz, F1C.crossing_rate_mass_Hz.sum(axis=0))


def extract_rate_mean(R1C):
    return distribution_mean(R1C.frequency_bins_Hz, R1C.time_mass_by_slope.sum(axis=0))


def extract_rate_median(R1C):
    return distribution_median(R1C.frequency_bins_Hz, R1C.time_mass_by_slope.sum(axis=0))


def extract_rate_sigma(R1C):
    return distribution_sigma(R1C.frequency_bins_Hz, R1C.time_mass_by_slope.sum(axis=0))


def extract_directional_rates(W1C):
    rates = W1C.C1_Hz.sum(axis=0)
    if np.any(rates[W1C.derivative_bins_V_s == 0] > 0):
        return np.nan, np.nan  # Input-slope sign cannot assign directions to DC-driven events.
    return float(rates[W1C.derivative_bins_V_s > 0].sum()), float(rates[W1C.derivative_bins_V_s < 0].sum())


def extract_crossing_rate(W1C):
    """Expected counts/second Σ D1*C1; raw intervals avoid histogram quantization."""
    return float(W1C.C1_Hz.sum())


def extract_slope_asymmetry(D1):
    return float(D1.D1[:, D1.derivative_bins_V_s > 0].sum() - D1.D1[:, D1.derivative_bins_V_s < 0].sum())


def extract_signed_mean_slope(D1):
    return float(np.sum(D1.D1 * D1.derivative_bins_V_s[None, :]))
