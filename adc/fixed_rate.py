from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np

from adc.adc import DAC, Noise_V
from adc.characterizable import CharacterizableADC
from adc.power import PowerTrace
from tools.timeseries import Timeseries
from tools.ts_params import TSP_F_HZ


@dataclass(frozen=True)
class FRDesignParameters:
    Vss_V: float = 0.0
    Vdd_V: float = 1.0
    lsb_range_b: int = 6
    sampling_frequency_Hz: float = 1000.0
    dac_max_dnl: float = 0.0
    dac_dnl_seed: int = 0
    max_noise_V: float = 0.0
    noise_thermal_tau_s: float = 1e-6
    noise_seed: int = 0
    conversion_time_s: float = 20e-6  # Behavioral conversion-active interval; not calibrated.

    @property
    def lsb_n(self):
        return 2**self.lsb_range_b

    @property
    def lsb_V(self):
        # Match the repository's endpoint-spanning reconstruction-level convention.
        return (self.Vdd_V - self.Vss_V) / (self.lsb_n - 1)


class FR_ADC(CharacterizableADC):
    """Clocked nearest-level quantizer. Numerical fs and conversion fs are distinct."""

    sampling_kind = "fixed_rate"

    def __init__(self, name="fr_unnamed", design_parameters=None, verbose=False, power_parameters=None):
        self.name = name
        self.dp = FRDesignParameters() if design_parameters is None else design_parameters
        self.verbose = verbose
        self.power_parameters = power_parameters
        if self.dp.sampling_frequency_Hz <= 0 or self.dp.lsb_range_b < 1 or self.dp.Vdd_V <= self.dp.Vss_V:
            raise ValueError("Invalid fixed-rate ADC range, resolution, or sampling frequency")
        if not 0 < self.dp.conversion_time_s <= 1.0 / self.dp.sampling_frequency_Hz:
            raise ValueError("Conversion time must be positive and no longer than the clock period")
        dac = DAC(self.dp.Vss_V, self.dp.Vdd_V, self.dp.lsb_range_b)
        dac.generate_dac_nonlinearity(self.dp.dac_max_dnl, self.dp.dac_dnl_seed)
        self.comps = SimpleNamespace(dac=dac, noise=Noise_V(self.dp.max_noise_V, self.dp.noise_thermal_tau_s, self.dp.noise_seed))
        self.transition_voltages_V = 0.5 * (dac.out_vals_V[:-1] + dac.out_vals_V[1:])
        if not np.all(np.diff(self.transition_voltages_V) > 0):
            raise ValueError("Fixed-rate quantizer transitions must be strictly increasing")
        self.input_signal = None
        self.reset()

    def reset(self):
        self.comps.noise.reset()
        self.sample_times_s = []
        self.sample_codes = []
        self.sample_values_V = []
        self.power_trace = PowerTrace()

    def load_input_signal(self, signal):
        self.input_signal = signal

    def sample(self, t_s, input_V):
        noisy = self.comps.noise.run(t_s, input_V)
        code = int(np.searchsorted(self.transition_voltages_V, noisy, side="right"))
        self.sample_times_s.append(t_s)
        self.sample_codes.append(code)
        self.sample_values_V.append(self.comps.dac.out_vals_V[code])
        self.record_power(t_s, input_V, conversion=True)
        return code

    def record_power(self, t_s, input_V, conversion=False):
        if self.power_parameters is not None:
            self.power_trace.record(t_s, self.power_parameters.idle(input_V), self.power_parameters.conversion_energy_J, self.dp.conversion_time_s, int(conversion))

    def run(self, tf_s=None, fs_Hz=None, progress=False):
        """Run the conversion clock; progress accepts a bool or a (completed_steps, total_steps) callback."""
        if self.input_signal is None:
            raise ValueError("Load an input signal before running")
        if fs_Hz is not None and fs_Hz < self.dp.sampling_frequency_Hz:
            raise ValueError("Numerical simulation frequency must resolve the conversion clock")
        stop = float(self.input_signal.time[-1]) if tf_s is None else min(float(tf_s), float(self.input_signal.time[-1]))
        start = float(self.input_signal.time[0])
        times = start + np.arange(int(np.floor((stop - start) * self.dp.sampling_frequency_Hz)) + 1) / self.dp.sampling_frequency_Hz
        numerical_fs = self.input_signal.params.get(TSP_F_HZ, self.dp.sampling_frequency_Hz) if fs_Hz is None else fs_Hz
        numerical_times = np.linspace(start, stop, max(2, int(np.ceil((stop - start) * numerical_fs)) + 1))
        updates = np.unique(np.concatenate((times, numerical_times)))
        clock = set(times)
        progress_step = max(1, len(updates) // 100)
        if callable(progress):
            progress(0, len(updates))
        for completed, t_s in enumerate(updates, start=1):
            voltage = float(np.interp(t_s, self.input_signal.time, self.input_signal.data))
            if t_s in clock:
                self.sample(t_s, voltage)
            else:
                self.record_power(t_s, voltage)
            if callable(progress):
                if completed % progress_step == 0 or completed == len(updates):
                    progress(completed, len(updates))
            elif progress:
                print(f"\r{100 * completed / len(updates):1.2f} %", end="", flush=True)
        if progress and not callable(progress):
            print("")
        self.clean_up()

    def clean_up(self):
        self.sample_times_s = np.asarray(self.sample_times_s)
        self.sample_codes = np.asarray(self.sample_codes, dtype=int)
        self.sample_values_V = np.asarray(self.sample_values_V)

    def reconstruction(self):
        return Timeseries(self.name, time=self.sample_times_s, data=self.sample_values_V, f_Hz=self.dp.sampling_frequency_Hz)
