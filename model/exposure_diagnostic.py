"""Experimental dwell-normalized characterization, separate from production C1.

Characterization consumes its own recorded sweeps. Prediction consumes only the
resulting intensity matrices and an input PMF. Complete intervals and all events
have separate intensities; actual event directions are retained.
"""

from dataclasses import dataclass
import numpy as np
from model.matrices import amplitude_cell_indices, implicit_edges


@dataclass
class ExposureCharacterization:
    amplitude_bins_V: np.ndarray
    derivative_bins_V_s: np.ndarray
    width_bins_V: np.ndarray
    frequency_bins_Hz: np.ndarray
    width_intensity_Hz: np.ndarray  # (amplitude, slope, output direction, width)
    frequency_intensity_Hz: np.ndarray  # (amplitude, slope, frequency)
    event_intensity_Hz: np.ndarray  # (amplitude, slope, output direction); all events
    measured_cells: np.ndarray


def characterize_exposure(bundle, recordings):
    """Estimate intensities using physical input dwell, solely during characterization."""
    V, DV = bundle.amplitude_bins_V, bundle.derivative_bins_V_s
    edges = implicit_edges(V)
    dwell = np.zeros((len(V), len(DV)))
    widths = np.zeros((*dwell.shape, 2, len(bundle.width_bins_V)))
    frequencies = np.zeros((*dwell.shape, len(bundle.frequency_bins_Hz)))
    events = np.zeros((*dwell.shape, 2))
    for record in recordings:
        slope = record["slope_V_s"]
        if slope == 0:
            continue  # This diagnostic characterizes moving ramps only.
        j = np.searchsorted(DV, slope)
        duration = record["end_s"] - record["settling_time_s"]
        low, high = sorted((record["start_V"], record["start_V"] + slope * duration))
        dwell[:, j] += np.maximum(0, np.minimum(edges[1:], high) - np.maximum(edges[:-1], low)) / abs(slope)
        time = record["events_s"]
        amplitude = np.interp(time, record["input_time_s"], record["input_values_V"])
        i = amplitude_cell_indices(amplitude, V)
        d = (record["directions"] < 0).astype(int)  # index 0: UP; index 1: DOWN
        inside = (i >= 0) & (i < len(V))
        np.add.at(events[:, j], (i[inside], d[inside]), 1)
        w, f = abs(np.diff(amplitude)), 1 / np.diff(time)
        k = np.searchsorted(implicit_edges(bundle.width_bins_V), w, side="right") - 1
        l = np.searchsorted(implicit_edges(bundle.frequency_bins_Hz), f, side="right") - 1
        selected = inside[1:]
        if np.any(selected & ((k < 0) | (k >= len(bundle.width_bins_V)) | (l < 0) | (l >= len(bundle.frequency_bins_Hz)))):
            raise ValueError("Diagnostic histogram axes must cover every selected interval")
        np.add.at(widths[:, j], (i[1:][selected], d[1:][selected], k[selected]), 1)
        np.add.at(frequencies[:, j], (i[1:][selected], l[selected]), 1)
    known = dwell > 0
    widths = np.divide(widths, dwell[:, :, None, None], out=np.full_like(widths, np.nan), where=known[:, :, None, None])
    frequencies = np.divide(frequencies, dwell[:, :, None], out=np.full_like(frequencies, np.nan), where=known[:, :, None])
    events = np.divide(events, dwell[:, :, None], out=np.full_like(events, np.nan), where=known[:, :, None])
    return ExposureCharacterization(V.copy(), DV.copy(), bundle.width_bins_V.copy(), bundle.frequency_bins_Hz.copy(), widths, frequencies, events, known)


def predict_exposure(characterization, D1):
    """Matrix-only prediction; no waveform, observations, or measured target counts."""
    if not np.array_equal(D1.amplitude_bins_V, characterization.amplitude_bins_V) or not np.array_equal(D1.derivative_bins_V_s, characterization.derivative_bins_V_s):
        raise ValueError("Prediction PMF and exposure characterization must share their grids")
    p = D1.D1
    return {
        "width_mass_Hz": np.sum(p[:, :, None, None] * np.nan_to_num(characterization.width_intensity_Hz, nan=0), axis=(0, 1)),
        "frequency_mass_Hz": np.sum(p[:, :, None] * np.nan_to_num(characterization.frequency_intensity_Hz, nan=0), axis=(0, 1)),
        "directional_event_rates_Hz": np.sum(p[:, :, None] * np.nan_to_num(characterization.event_intensity_Hz, nan=0), axis=(0, 1)),
        "supported_time": float(np.sum(p * characterization.measured_cells)),
    }
