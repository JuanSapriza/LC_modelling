import unittest

import numpy as np

from adc import adc as adc_model
from adc.definitions.mock import offinj, snh
from model import level_observation
from signals import generator
from tools import timeseries


class OffsetInjectionDecayTests(unittest.TestCase):
    def test_mock_free_decay_matches_snh_time_constant(self):
        signal = generator.generate_hold(.5, .2)
        runs   = [level_observation.run_level_probe(factory.make_adc(), signal, fs_Hz=1000, feedback=False) for factory in (offinj, snh)]
        for run in runs:
            np.testing.assert_allclose(run.level_V / run.level_V[0], np.exp(-run.time_s), atol=2e-14, rtol=0)
        np.testing.assert_allclose(offinj.make_adc().local_level_velocity_V_s([.2, .5, .8]), snh.make_adc().local_level_velocity_V_s([.2, .5, .8]))

    def test_decay_and_linear_discharge_follow_analytic_solution_on_irregular_grid(self):
        for tau_s in (.1, np.inf):
            for discharge_V_s in (0.0, .2):
                with self.subTest(tau_s=tau_s, discharge_V_s=discharge_V_s):
                    design = adc_model.DesignParameters(res_gen_type=adc_model.RES_GEN_TYPE.OFFSET_INJ, e_l_discharge_tau_s=tau_s, lvl_discharge_V_s=discharge_V_s)
                    adc    = adc_model.LC_ADC(design_parameters=design, verbose=False)
                    time   = np.array([10., 10.0001, 10.003, 10.04, 10.2])
                    signal = timeseries.Timeseries("hold", time=time, data=np.full_like(time, .5), f_Hz=None, time_dtype=np.float64)
                    adc.load_input_signal(signal)
                    initial_V = adc.lvl_V
                    elapsed_s = time - time[0]
                    for t_s in time:
                        adc.residue_generation(t_s, 0, 0)
                    expected = initial_V - discharge_V_s * elapsed_s if np.isinf(tau_s) else (initial_V + discharge_V_s * tau_s) * np.exp(-elapsed_s / tau_s) - discharge_V_s * tau_s
                    np.testing.assert_allclose(adc.lvls_V, expected, atol=2e-15, rtol=0)
                    np.testing.assert_allclose(adc.local_level_velocity_V_s([initial_V]), [-initial_V / tau_s - discharge_V_s])

    def test_injections_are_added_after_decay_and_persist_into_later_steps(self):
        for direction in (-1, 1):
            for delay_s in (0.0, .02):
                with self.subTest(direction=direction, delay_s=delay_s):
                    design = adc_model.DesignParameters(res_gen_type=adc_model.RES_GEN_TYPE.OFFSET_INJ, e_l_discharge_tau_s=.1, lvl_discharge_V_s=0, loop_delay_s=delay_s)
                    adc    = adc_model.LC_ADC(design_parameters=design, verbose=False)
                    adc.load_input_signal(generator.generate_hold(.5, .2))
                    initial_V = adc.lvl_V
                    adc.residue_generation(0., 0, 0)
                    adc.residue_generation(.03, direction > 0, direction < 0)
                    event_s = .03 + delay_s
                    if delay_s:
                        adc.residue_generation(event_s, 0, 0)
                    event_V = initial_V * np.exp(-event_s / .1) + direction * design.lsb_V
                    self.assertAlmostEqual(adc.lvl_V, event_V, places=14)
                    np.testing.assert_allclose(adc.eb_lvls_V, [event_V], atol=2e-15)
                    np.testing.assert_allclose(adc.eb_txs_s, [event_s])
                    np.testing.assert_array_equal(adc.get_eb_dirs(), [direction])
                    adc.residue_generation(.1, 0, 0)
                    self.assertAlmostEqual(adc.lvl_V, event_V * np.exp(-(.1 - event_s) / .1), places=14)

    def test_invalid_retention_time_is_rejected(self):
        for tau_s in (0, -1, np.nan):
            with self.subTest(tau_s=tau_s), self.assertRaisesRegex(ValueError, "retention time"):
                design = adc_model.DesignParameters(res_gen_type=adc_model.RES_GEN_TYPE.OFFSET_INJ, e_l_discharge_tau_s=tau_s)
                adc_model.LC_ADC(design_parameters=design, verbose=False)
