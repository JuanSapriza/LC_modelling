class CharacterizableADC:
    """Small shared interface; simulation and characterization remain separate."""

    def characterize(self, amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=None, **kwargs):
        from model.matrices import characterize_adc
        return characterize_adc(self, amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=dc_values_V, **kwargs)

    def characterize_widths(self, amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=None, **kwargs):
        return self.characterize(amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V, include_widths=True, include_power=False, **kwargs)

    def characterize_power(self, amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V=None, **kwargs):
        return self.characterize(amplitude_bins_V, derivative_bins_V_s, simulation_frequency_Hz, runs_n, full_scale_V, dc_values_V, include_widths=False, include_power=True, **kwargs)
