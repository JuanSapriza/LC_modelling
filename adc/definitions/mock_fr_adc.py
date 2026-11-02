from adc.fixed_rate import FR_ADC, FRDesignParameters
from adc.power import PowerParameters


def make_adc():
    # Midpoint thresholds average adjacent DAC steps: this gives ~0.2 LSB peak quantizer DNL.
    design = FRDesignParameters(lsb_range_b=8, sampling_frequency_Hz=1000.0, dac_max_dnl=0.4, dac_dnl_seed=0)
    power = PowerParameters(idle_power_W=(1e-6, 2e-6), conversion_energy_J=0.5e-9, description="Illustrative fixed-rate background/conversion power; not fitted to Table II")
    return FR_ADC("mock_fr_adc", design, power_parameters=power)
