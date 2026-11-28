"""Presentation for the black-box level width/decay experiment."""

import numpy as np
import matplotlib.pyplot as plt
from model.level_prediction import cancellation_curve


def plot_level_experiment(blackbox, report, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), constrained_layout=True)
    reference_slope = blackbox.settings["slope_V_s"]
    slopes = [0., reference_slope] + [row["slope_V_s"] for row in report["linearity"]]
    fit_slopes = np.linspace(0., max(slopes), 100)
    for i, cell in enumerate(report["cells"]):
        observed = [cell["dc_up_rate_Hz"], cell["reference_rate_Hz"]] + [row["observed_rate_Hz"][i] for row in report["linearity"]]
        axes[0, 0].plot(slopes, observed, "o", color=f"C{i}", label=f"{cell['voltage_V']:.3f} V")
        if cell["width_V"] is not None:
            predicted = cell["dc_up_rate_Hz"] + fit_slopes / cell["width_V"]
            axes[0, 0].plot(fit_slopes, predicted, "-", color=f"C{i}", alpha=.5)
    axes[0, 0].set(xlabel="Input slope (V/s)", ylabel="UP event rate (Hz)", title="Frozen two-point solve vs faster-slope observations")
    axes[0, 0].legend(fontsize=6, ncol=2)
    amplitude = np.linspace(blackbox.amplitude_V[0], blackbox.amplitude_V[-1], 200)
    width = np.interp(amplitude, blackbox.amplitude_V, blackbox.width_mean_V[:, 0])
    axes[0, 1].plot(amplitude, width * 1000, label="Black-box w")
    known = report["internal"]
    axes[0, 1].plot(known["voltage_V"], np.array([w if w is not None else np.nan for w in known["effective_width_up_V"]]) * 1000, "ks", label="Internal (mock truth)")
    axes[0, 1].plot(blackbox.amplitude_V, blackbox.width_mean_V[:, 0] * 1000, "o")
    axes[0, 1].set(xlabel="Amplitude (V)", ylabel="Effective width (mV)", title="Black-box width vs internal ground truth")
    axes[0, 1].legend(fontsize=8)
    velocity = cancellation_curve(blackbox, amplitude)
    axes[1, 0].plot(amplitude, velocity, label="Black-box v (cancellation curve)")
    axes[1, 0].plot(known["voltage_V"], known["decay_velocity_V_s"], "ks", label="Internal (mock truth)")
    axes[1, 0].axhline(0, color="gray", linewidth=.5)
    for probe in report["probes"]:
        axes[1, 0].plot(.5, probe["slope_V_s"], "rv")
    axes[1, 0].set(xlabel="Amplitude (V)", ylabel="Decay velocity (V/s)", title="Red: probe slopes; input slope = v cancels locally")
    axes[1, 0].legend(fontsize=8)
    factors = [probe["factor"] for probe in report["probes"]]
    up = [probe["up_events"] for probe in report["probes"]]
    down = [probe["down_events"] for probe in report["probes"]]
    predicted = [probe["predicted_events_per_sweep"] * probe["duration_s"] / probe["sweep_time_s"] for probe in report["probes"]]
    axes[1, 1].bar(np.arange(len(factors)) - .18, predicted, width=.36, label="Predicted UP (frozen)")
    axes[1, 1].bar(np.arange(len(factors)) + .18, up, width=.36, label="Observed UP")
    axes[1, 1].plot(np.arange(len(factors)) + .18, down, "kx", label="Observed DOWN")
    axes[1, 1].set_xticks(np.arange(len(factors)))
    axes[1, 1].set_xticklabels([f"{factor:g}v" for factor in factors])
    axes[1, 1].set(xlabel="Cancellation factor", ylabel="Events", title="Near-cancellation probes (capped duration)")
    axes[1, 1].legend(fontsize=8)
    fig.savefig(path, dpi=160)
    plt.close(fig)
