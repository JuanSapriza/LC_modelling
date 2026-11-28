## Empirical model
1. Build an empirical ADC model.
e.g.
```python
from adc.definitions import *
adc_dut = test_adc.make_adc()
```


## DC characterization
1. Define DC amplitude values that will be characterized. These will take some time, so don't pick too many.
2. Select a slope-delta that will be applied to the DC to have a pseudo-DC simulation from which to compute the level width at DC.
e.g.
```python
CHARAC_DC_V_VALUES_V        = [0.1, 0.25, 0.5, 0.75, 1.0]
CHARAC_DC_SLOPE_DELTA_V_S   = 0.1
```
3. For each DC value:
   1. Generate a long DC Timeseries (e.g. 1 second long)
   2.