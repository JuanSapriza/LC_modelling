from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc.power import PowerParameters


def make_adc():
    # Ideal-fast timing for the mock study; retain DAC mismatch and bounded input noise.
    design = DesignParameters(res_gen_type=RES_GEN_TYPE.DAC_BASED_RES, lsb_range_b=8, cmp_tau_s=0.0, loop_delay_s=0.0, lvl_discharge_V_s=0.0, dac_max_dnl=0.2, max_noise_V=0.5e-3, noise_thermal_tau_s=50e-6)
    power = PowerParameters(idle_amplitudes_V=(.1, .9), idle_power_W=(1.55e-6, 1.25e-6), crossing_energy_J=100e-12, extrapolate_idle=True, description="Linear idle power through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW); 100 pJ per crossing")
    return LC_ADC("mock_dac_adc", design, verbose=False, power_parameters=power)
