from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc.power import PowerParameters


def make_adc():
    design = DesignParameters(res_gen_type=RES_GEN_TYPE.OFFSET_INJ, lsb_range_b=5, cmp_tau_s=100e-6, loop_delay_s=100e-6, lvl_discharge_V_s=1.0, max_noise_V=0.5e-3, noise_thermal_tau_s=50e-6)
    power = PowerParameters(idle_amplitudes_V=(.1, .9), idle_power_W=(1.55e-6, 1.25e-6), crossing_energy_J=100e-12, extrapolate_idle=True, description="Linear idle power through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW); 100 pJ per crossing")
    return LC_ADC("mock_offinj_adc", design, verbose=False, power_parameters=power)
