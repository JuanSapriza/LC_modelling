from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc import power as power_model


def make_adc():
    design = DesignParameters(
        res_gen_type        = RES_GEN_TYPE.OFFSET_INJ, # Update the held level by one LSB after each crossing.
        Vdd_V               = 1.0,                     # Upper supply voltage and full-scale range endpoint.
        Vss_V               = 0.0,                     # Lower supply voltage and full-scale range endpoint.
        Vm_V                = 0.5,                     # Midscale voltage used by the comparators and residue.
        lsb_range_b         = 7,                       # Number of bits defining the LSB and counter range.
        lvl_distance_lsbs   = 1,                       # Crossing-threshold separation from midscale, in LSBs.
        lvl_offset_V        = -5e-6,                   # Additional offset of the upward crossing threshold.
        cmp_offset_V        = 1e-6,                    # Input offset voltage of both comparators.
        cmp_tau_s           = 5e-6,                    # Comparator response time constant.
        cmp_hyst_V          = 0.0,                     # Comparator hysteresis; zero disables hysteresis.
        loop_delay_s        = 100e-6,                  # Delay between a crossing decision and its level update.
        lvl_discharge_V_s   = 0,                       # Linear held-level discharge rate; zero disables discharge.
        e_l_discharge_tau_s = 2,                       # Exponential held-level decay time constant in seconds; matches mock/snh.
        max_noise_V         = 1e-3,                    # Input-referred noise amplitude.
        noise_seed          = 0,                       # Seed for reproducible input-referred noise.
        noise_thermal_tau_s = 5e-6                     # Correlation time of the thermal-noise component.
    )
    power  = power_model.PowerParameters(
        idle_amplitudes_V   = (.1, .9),                                                        # Input amplitudes defining the idle-power interpolation points.
        idle_power_W        = (1.55e-6, 1.25e-6),                                              # Idle power corresponding to each interpolation amplitude.
        crossing_energy_J   = 100e-12,                                                         # Energy consumed for each level crossing.
        extrapolate_idle    = True,                                                            # Extend the linear idle-power law beyond the interpolation amplitudes.
        description         = "Linear idle power through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW); 100 pJ per crossing" # Summary of the behavioral power model.
    )
    return LC_ADC("offinj", design, verbose=False, power_parameters=power)
