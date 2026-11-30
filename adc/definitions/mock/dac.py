from adc.adc import DesignParameters, LC_ADC, RES_GEN_TYPE
from adc import power as power_model


def make_adc():
    design = DesignParameters(
        res_gen_type        = RES_GEN_TYPE.DAC_BASED_RES, # Generate the held level with the counter-driven DAC.
        Vdd_V               = 1.0,                        # Upper supply and DAC reference voltage.
        Vss_V               = 0.0,                        # Lower supply and DAC reference voltage.
        Vm_V                = 0.5,                        # Midscale voltage used by the comparators and residue.
        lsb_range_b         = 8,                          # Number of bits in the counter and DAC.
        lvl_distance_lsbs   = 1,                          # Crossing-threshold separation from midscale, in LSBs.
        lvl_offset_V        = 0.0,                        # Additional offset of the upward crossing threshold.
        cmp_offset_V        = 0.0,                        # Input offset voltage of both comparators.
        cmp_tau_s           = 0.0,                        # Comparator response time constant; zero gives an ideal response.
        cmp_hyst_V          = 0.0,                        # Comparator hysteresis; zero disables hysteresis.
        loop_delay_s        = 0.0,                        # Delay between comparator decisions and DAC updates.
        dac_max_dnl         = 0.2,                        # Maximum random DAC differential nonlinearity, in LSBs.
        dac_dnl_seed        = 0,                          # Seed for the reproducible DAC mismatch pattern.
        max_noise_V         = 0.5e-3,                     # Input-referred noise amplitude.
        noise_seed          = 0,                          # Seed for reproducible input-referred noise.
        noise_thermal_tau_s = 50e-6                       # Correlation time of the thermal-noise component.
    )
    power  = power_model.PowerParameters(
        idle_amplitudes_V   = (.1, .9),                                                        # Input amplitudes defining the idle-power interpolation points.
        idle_power_W        = (1.55e-6, 1.25e-6),                                              # Idle power corresponding to each interpolation amplitude.
        crossing_energy_J   = 100e-12,                                                         # Energy consumed for each level crossing.
        extrapolate_idle    = True,                                                            # Extend the linear idle-power law beyond the interpolation amplitudes.
        description         = "Linear idle power through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW); 100 pJ per crossing" # Summary of the behavioral power model.
    )
    return LC_ADC("dac", design, verbose=False, power_parameters=power)
