"""One time-domain run of one ADC on one input signal; the comparison runs, executed one after another."""

from time import perf_counter
import numpy as np

from model import storage
from tools import timeseries


def run_signal(root, adc_name, signal_name, signal, noise_seed, empirical, power_window_s, progress=False):
    """Build the ADC from its definition, simulate one signal with one seed, and return crossings, windowed power, and native-trace checks."""
    adc, _, _            = storage.load_adc_definition(root, adc_name)
    adc.verbose          = False
    adc.comps.noise.seed = noise_seed
    adc.reset()
    adc.load_input_signal(signal)
    start_s = perf_counter()
    adc.run(fs_Hz=empirical.sampling_frequency_Hz, adaptive_sampling=empirical.adaptive_sampling, power_window_s=power_window_s, progress=progress)
    simulation_s                   = perf_counter() - start_s
    crossings                      = timeseries.Timeseries(f"{signal_name} test crossings", time=adc.get_eb_tx_s(), data=adc.get_eb_dirs(), f_Hz=None, time_dtype=np.float64)
    crossings.params["noise_seed"] = noise_seed
    return {"crossings": crossings, "power": adc.power, "native": adc.power_trace.summary(), "simulation_s": simulation_s}  # Native power is summarized while simulating, never stored.
