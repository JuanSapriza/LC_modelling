"""DC-artifact/PMF-only predictions; no ADC or simulation observations."""

import numpy as np
from model.matrices import implicit_edges


def interpolate_supported(x, axis, values):
    """Linear interpolation without extrapolation or bridging missing values."""
    return np.interp(x, axis, values, left=np.nan, right=np.nan)


def cancellation_curve(characterization, amplitude_V):
    """Local post-refresh cancellation estimate, in V/s, not a no-event guarantee."""
    return interpolate_supported(amplitude_V, characterization.initial_level_V, characterization.velocity_V_s)


def predict_dc(characterization, amplitude_V):
    """Interpolate measured DC rates/widths; preserve unavailable directions."""
    return {"velocity_V_s": cancellation_curve(characterization, amplitude_V), "width_mean_V": np.stack([interpolate_supported(amplitude_V, characterization.amplitude_V, characterization.width_mean_V[:, d]) for d in range(2)], axis=-1), "event_rate_Hz": np.stack([interpolate_supported(amplitude_V, characterization.amplitude_V, characterization.event_rate_Hz[:, d]) for d in range(2)], axis=-1)}


def predict_local_level_metrics(characterization, D1):
    """Testable local approximation: relative slew = input slew - decay velocity.

    Rate in each cell is abs(relative slew)/mean effective width, using only
    the direction actually characterized by DC. This approximation assumes
    DC width transfers to moving inputs; validation must test that assumption.
    """
    velocity = cancellation_curve(characterization, D1.amplitude_bins_V)
    relative = D1.derivative_bins_V_s[None, :] - velocity[:, None]
    widths = predict_dc(characterization, D1.amplitude_bins_V)["width_mean_V"]
    result = {"directional_rate_Hz": [], "directional_supported_time": [], "directional_width_mean_V": []}
    for d, sign in enumerate((1, -1)):
        selected = relative * sign > 1e-10
        valid = selected & np.isfinite(widths[:, d, None]) & (widths[:, d, None] > 0)
        mass = np.where(valid, D1.D1, 0)
        intensity = np.divide(abs(relative), widths[:, d, None], out=np.zeros_like(relative), where=valid)
        rate_mass = mass * intensity
        result["directional_rate_Hz"].append(float(np.sum(rate_mass)))
        result["directional_supported_time"].append(float(np.sum(mass)))
        result["directional_width_mean_V"].append(float(np.nansum(rate_mass * widths[:, d, None]) / np.sum(rate_mass)) if np.sum(rate_mass) > 0 else None)
    result["unsupported_time"] = float(np.sum(D1.D1) - sum(result["directional_supported_time"]))
    result["definition"] = "DC-width transfer with local post-refresh velocity; rates cover supported cells only"
    return result


def predict_up_rate(characterization, slope_V_s, amplitude_V=None):
    """Model UP rate per amplitude: max(slope - v, 0)/w; NaN where uncharacterized."""
    x = characterization.amplitude_V if amplitude_V is None else np.atleast_1d(np.asarray(amplitude_V, dtype=float))
    velocity = cancellation_curve(characterization, x)
    width = interpolate_supported(x, characterization.amplitude_V, characterization.width_mean_V[:, 0])
    relative = slope_V_s - velocity
    rate = np.full(x.shape, np.nan)
    positive = np.isfinite(relative) & np.isfinite(width) & (width > 0) & (relative > 0)
    rate[positive] = relative[positive] / width[positive]
    rate[np.isfinite(relative) & np.isfinite(width) & (width > 0) & (relative <= 0)] = 0.
    return rate


def predict_probe_duration(characterization, slope_V_s, *, target_events, max_duration_s):
    """Frozen sweep plan: duration collecting about target_events UP events.

    Uses only the characterization artifact; cells without an identified width
    contribute no predicted events. A zero predicted rate keeps the maximum
    duration so the (possibly never-satisfied) condition is reported honestly.
    """
    if slope_V_s == 0 or target_events <= 0 or max_duration_s <= 0:
        raise ValueError("Probe needs a nonzero slope and positive target/duration limits")
    V = np.atleast_1d(np.asarray(characterization.amplitude_V, dtype=float))
    if len(V) < 2:
        raise ValueError("Probe planning needs at least two amplitude cells")
    edges = implicit_edges(V)
    dwell = np.clip(np.minimum(edges[1:], edges[-1]) - np.maximum(edges[:-1], edges[0]), 0, None) / abs(slope_V_s)
    rate = predict_up_rate(characterization, slope_V_s, V)
    finite = np.isfinite(rate)
    per_sweep = float(np.sum(rate[finite] * dwell[finite]))
    sweep_time_s = float((edges[-1] - edges[0]) / abs(slope_V_s))
    duration_s = min(max_duration_s, target_events * sweep_time_s / per_sweep) if per_sweep > 0 else max_duration_s
    return {"slope_V_s": float(slope_V_s), "duration_s": float(duration_s), "predicted_events_per_sweep": per_sweep, "sweep_time_s": sweep_time_s, "target_reached": bool(per_sweep > 0 and duration_s * per_sweep / sweep_time_s >= target_events)}
