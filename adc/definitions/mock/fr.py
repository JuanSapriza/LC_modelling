from adc.fixed_rate import FR_ADC, FRDesignParameters
from adc import power as power_model


def make_adc():
    design = FRDesignParameters(
        Vdd_V                 = 1.0,     # Upper supply and DAC reference voltage.
        Vss_V                 = 0.0,     # Lower supply and DAC reference voltage.
        lsb_range_b           = 8,       # Number of bits in the fixed-rate quantizer.
        sampling_frequency_Hz = 1000.0,  # Rate at which input samples are converted.
        dac_max_dnl           = 0.4,     # Maximum random DAC differential nonlinearity, in LSBs.
        dac_dnl_seed          = 0,       # Seed for the reproducible DAC mismatch pattern.
        max_noise_V           = 0.0,     # Input-referred noise amplitude; zero disables noise.
        noise_thermal_tau_s   = 1e-6,    # Correlation time of the thermal-noise component.
        noise_seed            = 0,       # Seed for reproducible input-referred noise.
        conversion_time_s     = 20e-6    # Duration of the conversion-energy pulse in the power trace.
    )
    power  = power_model.PowerParameters(
        idle_amplitudes_V   = (.1, .9),               # Input amplitudes defining the constant idle-power interpolation points.
        idle_power_W        = (2e-6, 2e-6),           # Constant idle power at both interpolation amplitudes.
        crossing_energy_J   = 0,                      # Unused by the fixed-rate ADC; level crossings do not occur.
        conversion_energy_J = 0,                      # Energy per conversion; zero keeps total power constant.
        extrapolate_idle    = True,                   # Extend the constant power outside the interpolation amplitudes.
        description         = "Constant fixed-rate power: 2 µW" # Summary of the behavioral power model.
    )
    return FR_ADC("fr", design, power_parameters=power)
