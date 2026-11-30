"""Configured time-domain trace figures for empirical ADC runs."""

import numpy as np
import matplotlib.pyplot as plt
from tools import timeseries


def resolve_signal(adc, signal):
    """Read a dotted attribute path relative to the simulated ADC."""
    value = adc
    for name in signal.removeprefix("self.").split("."):
        value = getattr(value, name)
    return value


def signal_time(adc, signal):
    """Select the recorded time axis belonging to a trace."""
    path = signal.removeprefix("self.")
    if path.startswith("input_signal."): return adc.input_signal.time
    if path.startswith("power_trace."): return adc.power_trace.time_s
    if path in ("eb_txs_s", "eb_dirs", "eb_lvls_V"): return adc.eb_txs_s
    parent_path, _, _ = path.rpartition(".")
    if parent_path:
        parent = resolve_signal(adc, parent_path)
        if isinstance(parent, timeseries.Timeseries): return parent.time
    if adc.sampling_kind == "fixed_rate": return adc.sample_times_s
    return adc.sim_input_signal.time


def validate_subplots(adc, subplots, completed=False):
    """Keep available traces, checking recorded array lengths after simulation."""
    rows = []
    for subplot in subplots:
        signals = []
        for signal in subplot:
            try:
                values = resolve_signal(adc, signal)
            except AttributeError:
                print(f"{signal} not found.")
                continue
            if completed:
                values = np.asarray(values)
                time   = np.asarray(signal_time(adc, signal))
                if values.ndim != 1 or time.ndim != 1 or len(values) != len(time):
                    print(f"{signal} does not match its recorded time axis.")
                    continue
            signals.append(signal)
        rows.append(signals)
    return rows


def plot_run(adc, subplots):
    """Draw one shared-time figure using left-held traces and small sample markers."""
    rows = validate_subplots(adc, subplots, completed=True)
    if not rows: return None
    fig, axes = plt.subplots(len(rows), 1, sharex=True, squeeze=False, figsize=(10, 2.5 * len(rows)))
    for ax, signals in zip(axes[:, 0], rows):
        for signal in signals:
            ax.plot(signal_time(adc, signal), resolve_signal(adc, signal), drawstyle="steps-post", marker=".", markersize=2, linewidth=1, label=signal.removeprefix("self."))
        if signals: ax.legend(loc="upper right")
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle(f"{adc.name}: {adc.input_signal.name}")
    fig.tight_layout()
    return fig, axes[:, 0]
