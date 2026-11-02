from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc.power import PowerParameters


def make_adc():
    design = DesignParameters(res_gen_type=RES_GEN_TYPE.RETURN_TO_VM, lsb_range_b=5, cmp_tau_s=100e-6, loop_delay_s=100e-6, lvl_discharge_V_s=0.0, e_l_discharge_tau_s=0.1, max_noise_V=0.5e-3, noise_thermal_tau_s=50e-6)
    power = PowerParameters(idle_power_W=(0.8e-6, 1.2e-6), crossing_energy_J=0.6e-9, description="Illustrative S/H LC power; not fitted to Table II")
    return LC_ADC("mock_sh_adc", design, verbose=False, power_parameters=power)
