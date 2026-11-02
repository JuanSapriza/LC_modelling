from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc.power import PowerParameters


def make_adc():
    design = DesignParameters(res_gen_type=RES_GEN_TYPE.DAC_BASED_RES, lsb_range_b=8, cmp_tau_s=40e-6, loop_delay_s=20e-6, lvl_discharge_V_s=0.0, dac_max_dnl=0.2, max_noise_V=0.5e-3, noise_thermal_tau_s=50e-6)
    power = PowerParameters(idle_power_W=(1e-6, 2e-6), crossing_energy_J=0.5e-9, description="Illustrative DAC LC power; not fitted to Table II")
    return LC_ADC("mock_dac_adc", design, verbose=False, power_parameters=power)
