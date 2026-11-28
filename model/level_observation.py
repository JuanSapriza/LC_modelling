"""Time-domain probes and measurements for DC level characterization.

One ProbeResult holds everything one ADC run produced: the input it saw, the
internal level trace (only mock ADCs expose this), and the output events.
Internal traces are characterization/validation references only; they must
never be supplied to the statistical predictor for the evaluated signal.
"""

from copy import deepcopy
from dataclasses import dataclass
import numpy as np
from adc.adc import RES_GEN_TYPE, Source_V


@dataclass
class ProbeResult:
    time_s: np.ndarray
    input_V: np.ndarray
    level_V: np.ndarray
    refresh: np.ndarray
    events_s: np.ndarray
    directions: np.ndarray
    power_time_s: np.ndarray = None   # native power trace, only with power=True
    power_W: np.ndarray = None


def run_level_probe(adc, signal, fs_Hz=50_000., seed=0, *, feedback=True, power=False):
    """Native circuit updates on a unique endpoint-inclusive grid.

    feedback=False is an explicitly open-loop retention experiment: initialize
    the held level, then inhibit comparator-driven refresh to see its decay.
    The closed-loop mode uses normal comparator and feedback behavior.
    power=True keeps the behavioral power model enabled and returns the native
    power trace; it needs feedback, which drives the power bookkeeping.
    """
    if not np.isfinite(fs_Hz) or fs_Hz <= 0 or signal.time[0] != 0 or np.any(np.diff(signal.time) <= 0):
        raise ValueError("Probe needs positive fs and increasing time starting at zero")
    model = deepcopy(adc)
    if model.sampling_kind != "level_crossing":
        raise ValueError("Level probes require a level-crossing ADC")
    model.verbose = False
    if not power:
        model.power_parameters = None  # width/rate work must not depend on power settings
    elif model.power_parameters is None:
        raise ValueError("This ADC has no behavioral power model to enable")
    model.reset()
    model.comps.noise.seed = int(seed)
    model.comps.noise.reset()
    if power:
        model._power_step_s = 1.0 / fs_Hz
    model.load_input_signal(signal)
    start = float(signal.data[0])
    if model.dp.res_gen_type == RES_GEN_TYPE.RETURN_TO_VM:
        model.comps.snh.out_V = model.comps.e_l.v0_V = model.lvl_V = start
    model.comps.Vin = Source_V(signal.time, signal.data)
    stop = float(signal.time[-1])
    regular = np.arange(int(np.ceil(stop * fs_Hz)), dtype=float) / fs_Hz
    time = np.concatenate((regular[regular < stop], [stop]))
    levels, refresh = np.empty(len(time)), np.zeros(len(time), dtype=bool)
    up = dn = 0
    for index, t in enumerate(time):
        previous_refresh = model.comps.e_l.t0_s
        previous_events = len(model.eb_txs_s)
        residue = model.residue_generation(float(t), up, dn)
        levels[index] = model.lvl_V
        if model.dp.res_gen_type == RES_GEN_TYPE.RETURN_TO_VM:
            refresh[index] = model.comps.e_l.t0_s != previous_refresh
        elif model.dp.res_gen_type == RES_GEN_TYPE.OFFSET_INJ:
            refresh[index] = len(model.eb_txs_s) != previous_events
        elif index:
            refresh[index] = levels[index] != levels[index - 1]
        if feedback:
            up, dn = model.comparison(float(t), residue)
    power_time_s = np.asarray(model.power_trace.time_s, dtype=float) if power else np.array([])
    power_W = np.asarray(model.power_trace.power_W, dtype=float) if power else np.array([])
    return ProbeResult(time, np.interp(time, signal.time, signal.data), levels, refresh, np.asarray(model.eb_txs_s, dtype=float), model.get_eb_dirs(), power_time_s, power_W)


def measure_level_intervals(observation, settling_s=.02):
    """Effective width = abs(Δinput - integral of continuous level drift).

    Reset jumps are excluded. Drift on reset timesteps is interpolated from
    adjacent non-reset timesteps; its time fraction is reported. Widths describe
    complete same-direction event pairs, not reversal intervals or first events.
    """
    o = observation
    dt = np.diff(o.time_s)
    middle = (o.time_s[:-1] + o.time_s[1:]) / 2
    velocity = np.diff(o.level_V) / dt
    valid = ~o.refresh[1:]
    if not np.any(valid):
        raise ValueError("No uninterrupted level samples available")
    velocity = np.interp(middle, middle[valid], velocity[valid])
    drift = np.concatenate(([0.], np.cumsum(velocity * dt)))
    keep = o.events_s > settling_s
    events, directions = o.events_s[keep], o.directions[keep]
    relative = np.interp(events, o.time_s, o.input_V) - np.interp(events, o.time_s, drift)
    same = directions[1:] == directions[:-1]
    selected_time = middle > settling_s
    return {"width_V": abs(np.diff(relative))[same], "signed_width_V": np.diff(relative)[same], "directions": directions[1:][same], "duration_s": np.diff(events)[same], "events_s": events, "event_directions": directions, "reversal_intervals": int(np.sum(~same)), "drift_interpolated_time_fraction": float(np.sum(dt[selected_time & ~valid]) / np.sum(dt[selected_time]))}
