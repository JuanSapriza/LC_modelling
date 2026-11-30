# adc/definitions/offinj_adc.py
from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc import power as power_model


def make_adc():
    name = "offinj_adc"
    design = DesignParameters(
        res_gen_type=RES_GEN_TYPE.OFFSET_INJ,
        Vdd_V=1.0,
        Vss_V=0.0,
        Vm_V=0.5,
        lsb_range_b=7,
        lvl_distance_lsbs=1,
        lvl_offset_V=-5e-6,
        cmp_offset_V=1e-6,
        cmp_tau_s=5e-6,
        cmp_hyst_V=0.0,
        inj_pulse_dt_s=100e-9,
        inj_scaling=10 / 1e6,
        loop_delay_s=200e-6,
        lvl_discharge_V_s=0,
        e_l_discharge_tau_s=2,
        dac_max_dnl=0.5,
        dac_dnl_seed=0,
        max_noise_V=1e-3,
        noise_seed=0,
        noise_thermal_tau_s=5e-6
    )
    power = power_model.PowerParameters(idle_amplitudes_V=(.1, .9), idle_power_W=(1.55e-6, 1.25e-6), crossing_energy_J=100e-12, extrapolate_idle=True, description="Linear idle power through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW); 100 pJ per crossing")
    return LC_ADC(name, design_parameters=design, verbose=False, power_parameters=power)
