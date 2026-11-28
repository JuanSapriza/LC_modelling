# Black-box level width and decay characterization

## Strategy

Only the input waveform and event timings/directions are used. Two rate measurements at each amplitude cell solve the shared effective width w and decay velocity v: rate_DC = -v/w and rate_ramp = (slope - v)/w give w = slope/(rate_ramp - rate_DC) and v = -w*rate_DC. The assumption is that the effective width is the same at 0 V/s (DC) and the slow reference slope; the faster-slope validations test exactly that assumption. Amplitude dependence is captured per cell and interpolated in between; full-range ramps cover the entire input span.

Near cancellation the predicted UP rate approaches zero, so few events accumulate; probe durations are planned from the frozen artifact to collect a target number of events, capped at a maximum duration. Cells where the DC is quiet, or where the ramp does not raise the rate, stay unidentifiable instead of being filled.

## Frozen validation protocol

Seven DC levels from 0.15 to 0.85 V, 1 s, 3 repetitions, 0.05 s discarded settling, 50000 Hz. Reference ramp 1 V/s across the full domain. Validation ramps at 2, 4 V/s, a 2 Hz triangle, and cancellation probes at 0.8, 1, and 1.2 times the inferred decay velocity at mid-range. All predictions, probe slopes, and probe durations were frozen before the validation simulations.

Internal level traces appear only as mock ground truth for the black-box estimates; they are never inputs to the artifact or its predictions.

## Findings

Rate errors are relative. Width/velocity comparisons with the internal mock truth are expressed in units of the Poisson uncertainty propagated from the two measured rates. Per-cell scatter is dominated by event-count noise, not estimator bias.

| ADC | Identifiable cells | 2/4 V/s rate error (median, max) | Width vs internal (median, max, sigma units) | Velocity vs internal (median, max, sigma units) |
| --- | --- | --- | --- | --- |
| mock_dac_adc | 0/7 | n/a | n/a | n/a |
| mock_offinj_adc | 7/7 | median 14.5%, max 43.1% | median 44.5%, max 83.1% | median 50.0%, max 107.2% |
| mock_sh_adc | 7/7 | median 4.2%, max 26.1% | median 9.4%, max 20.5% | median 6.1%, max 40.9% |

## Per-ADC detail

## mock_dac_adc

### Two-measurement solve per cell

| Amplitude V | DC UP rate Hz (events) | Reference rate Hz (events) | Width mV | Decay V/s | Notes |
| --- | --- | --- | --- | --- | --- |
| 0.1500 | 0.00 (0) | 257.14 (90) | unidentifiable | unidentifiable | quiet DC, low support |
| 0.2667 | 0.00 (0) | 251.43 (88) | unidentifiable | unidentifiable | quiet DC, low support |
| 0.3833 | 0.00 (0) | 254.29 (89) | unidentifiable | unidentifiable | quiet DC, low support |
| 0.5000 | 0.00 (0) | 257.14 (90) | unidentifiable | unidentifiable | quiet DC, low support |
| 0.6167 | 0.00 (0) | 257.14 (90) | unidentifiable | unidentifiable | quiet DC, low support |
| 0.7333 | 0.00 (0) | 257.14 (90) | unidentifiable | unidentifiable | quiet DC, low support |
| 0.8500 | 0.00 (0) | 248.57 (87) | unidentifiable | unidentifiable | quiet DC, low support |

### Rate linearity validation (frozen w, v)

| Slope V/s | Rate error median/max | Per-cell predicted vs observed UP rate Hz |
| --- | --- | --- |
| 2 | n/a |  |
| 4 | n/a |  |

### 2 Hz triangle (1.00 s)

Predicted UP 0.00 Hz over supported cells (0.0% of time; unsupported 100.0%); observed UP 415.00 Hz (415 events). Predicted DOWN 0.00 Hz; observed DOWN 414.00 Hz (414 events). A missing DOWN width is uncharacterized, not zero.

### Cancellation probes (frozen slopes and durations)

The planned duration is total simulated time, executed as repeated domain-sized sweeps with independent noise. Predicted UP counts the frozen expectation over all planned sweeps.

| Factor | Slope V/s | Planned/actual duration s | Sweeps | Predicted UP events | Observed UP/DOWN | Direction agreement |
| --- | --- | --- | --- | --- | --- | --- |

### Mock ground truth (internal traces; comparison only)

| Amplitude V | Black-box / internal decay V/s | Black-box / internal UP width mV |
| --- | --- | --- |
| 0.1500 | n/a / -0.0000 | n/a / n/a |
| 0.2667 | n/a / -0.0000 | n/a / n/a |
| 0.3833 | n/a / -0.0000 | n/a / n/a |
| 0.5000 | n/a / -0.0000 | n/a / n/a |
| 0.6167 | n/a / -0.0000 | n/a / n/a |
| 0.7333 | n/a / 0.0000 | n/a / n/a |
| 0.8500 | n/a / -0.0000 | n/a / n/a |

### Numerical ablation at 0.5 V (DC + reference solve)

| Noise | Numerical Hz | DC rate Hz | Reference rate Hz | Width mV | Decay V/s |
| --- | --- | --- | --- | --- | --- |
| True | 50000 | 0.000 | 256.000 | n/a | n/a |
| True | 100000 | 0.000 | 256.000 | n/a | n/a |
| False | 50000 | 0.000 | 256.000 | n/a | n/a |
| False | 100000 | 0.000 | 256.000 | n/a | n/a |

## mock_offinj_adc

### Two-measurement solve per cell

| Amplitude V | DC UP rate Hz (events) | Reference rate Hz (events) | Width mV | Decay V/s | Notes |
| --- | --- | --- | --- | --- | --- |
| 0.1500 | 30.18 (86) | 68.57 (24) | 26.0444 ± 9.748 | -0.7859 ± 0.3061 | ok |
| 0.2667 | 31.23 (89) | 51.43 (18) | 49.5037 ± 30.794 | -1.5459 ± 0.9755 | ok |
| 0.3833 | 29.82 (85) | 65.71 (23) | 27.8631 ± 10.930 | -0.8310 ± 0.3382 | ok |
| 0.5000 | 30.18 (86) | 62.86 (22) | 30.5982 ± 12.911 | -0.9233 ± 0.4021 | ok |
| 0.6167 | 30.88 (88) | 54.29 (19) | 42.7195 ± 23.508 | -1.3191 ± 0.7394 | ok |
| 0.7333 | 29.82 (85) | 71.43 (25) | 24.0361 ± 8.462 | -0.7169 ± 0.2641 | ok |
| 0.8500 | 31.93 (91) | 57.14 (20) | 39.6620 ± 20.778 | -1.2664 ± 0.6766 | ok |

### Rate linearity validation (frozen w, v)

| Slope V/s | Rate error median/max | Per-cell predicted vs observed UP rate Hz |
| --- | --- | --- |
| 2 | 7.1% / 19.9% | 107.0/102.9, 71.6/68.6, 101.6/102.9, 95.5/102.9, 77.7/68.6, 113.0/102.9, 82.4/102.9 |
| 4 | 18.3% / 43.1% | 183.8/137.1, 112.0/137.1, 173.4/205.7, 160.9/137.1, 124.5/137.1, 196.2/137.1, 132.8/205.7 |

### 2 Hz triangle (1.00 s)

Predicted UP 54.77 Hz over supported cells (42.8% of time; unsupported 57.2%); observed UP 64.00 Hz (64 events). Predicted DOWN 0.00 Hz; observed DOWN 34.00 Hz (34 events). A missing DOWN width is uncharacterized, not zero.

### Cancellation probes (frozen slopes and durations)

The planned duration is total simulated time, executed as repeated domain-sized sweeps with independent noise. Predicted UP counts the frozen expectation over all planned sweeps.

| Factor | Slope V/s | Planned/actual duration s | Sweeps | Predicted UP events | Observed UP/DOWN | Direction agreement |
| --- | --- | --- | --- | --- | --- | --- |
| 0.8 | -0.7387 | 9.01 / 9.95 | 9 | 70.0 | 118 / 36 | 76.6% |
| 1 | -0.9233 | 15.00 / 15.04 | 17 | 65.3 | 61 / 26 | 70.1% |
| 1.2 | -1.1080 | 15.00 / 15.48 | 21 | 38.1 | 52 / 96 | 64.9% |

### Mock ground truth (internal traces; comparison only)

| Amplitude V | Black-box / internal decay V/s | Black-box / internal UP width mV |
| --- | --- | --- |
| 0.1500 | -0.7859 / -1.0000 | 26.0444 / 31.0696 |
| 0.2667 | -1.5459 / -1.0000 | 49.5037 / 31.1503 |
| 0.3833 | -0.8310 / -1.0000 | 27.8631 / 31.1114 |
| 0.5000 | -0.9233 / -1.0000 | 30.5982 / 31.1221 |
| 0.6167 | -1.3191 / -1.0000 | 42.7195 / 32.2593 |
| 0.7333 | -0.7169 / -1.0000 | 24.0361 / 31.0711 |
| 0.8500 | -1.2664 / -1.0000 | 39.6620 / 31.1476 |

### Numerical ablation at 0.5 V (DC + reference solve)

| Noise | Numerical Hz | DC rate Hz | Reference rate Hz | Width mV | Decay V/s |
| --- | --- | --- | --- | --- | --- |
| True | 50000 | 30.526 | 56.000 | 39.2562 | -1.1983 |
| True | 100000 | 30.526 | 60.000 | 33.9286 | -1.0357 |
| False | 50000 | 29.474 | 56.000 | 37.6984 | -1.1111 |
| False | 100000 | 29.474 | 56.000 | 37.6984 | -1.1111 |

## mock_sh_adc

### Two-measurement solve per cell

| Amplitude V | DC UP rate Hz (events) | Reference rate Hz (events) | Width mV | Decay V/s | Notes |
| --- | --- | --- | --- | --- | --- |
| 0.1500 | 41.40 (118) | 74.29 (26) | 30.4116 ± 13.928 | -1.2591 ± 0.5882 | ok |
| 0.2667 | 79.30 (226) | 105.71 (37) | 37.8558 ± 26.028 | -3.0019 ± 2.0736 | ok |
| 0.3833 | 109.82 (313) | 137.14 (48) | 36.6055 ± 27.798 | -4.0202 ± 3.0614 | ok |
| 0.5000 | 142.46 (406) | 171.43 (60) | 34.5156 ± 27.678 | -4.9170 ± 3.9505 | ok |
| 0.6167 | 175.79 (501) | 205.71 (72) | 33.4171 ± 28.458 | -5.8744 ± 5.0095 | ok |
| 0.7333 | 207.37 (591) | 231.43 (81) | 41.5625 ± 46.800 | -8.6188 ± 9.7113 | ok |
| 0.8500 | 238.95 (681) | 265.71 (93) | 37.3596 ± 40.525 | -8.9270 ± 9.6894 | ok |

### Rate linearity validation (frozen w, v)

| Slope V/s | Rate error median/max | Per-cell predicted vs observed UP rate Hz |
| --- | --- | --- |
| 2 | 3.7% / 25.0% | 107.2/85.7, 132.1/137.1, 164.5/171.4, 200.4/188.6, 235.6/240.0, 255.5/257.1, 292.5/291.4 |
| 4 | 6.5% / 26.1% | 172.9/137.1, 185.0/205.7, 219.1/205.7, 258.3/240.0, 295.5/308.6, 303.6/308.6, 346.0/342.9 |

### 2 Hz triangle (1.00 s)

Predicted UP 124.08 Hz over supported cells (76.3% of time; unsupported 23.7%); observed UP 143.00 Hz (143 events). Predicted DOWN 0.00 Hz; observed DOWN 3.00 Hz (3 events). A missing DOWN width is uncharacterized, not zero.

### Cancellation probes (frozen slopes and durations)

The planned duration is total simulated time, executed as repeated domain-sized sweeps with independent noise. Predicted UP counts the frozen expectation over all planned sweeps.

| Factor | Slope V/s | Planned/actual duration s | Sweeps | Predicted UP events | Observed UP/DOWN | Direction agreement |
| --- | --- | --- | --- | --- | --- | --- |
| 0.8 | -3.9336 | 1.46 / 1.66 | 8 | 70.0 | 72 / 18 | 100.0% |
| 1 | -4.9170 | 2.18 / 2.33 | 14 | 70.0 | 60 / 50 | 100.0% |
| 1.2 | -5.9003 | 3.35 / 3.46 | 25 | 70.0 | 53 / 129 | 100.0% |

### Mock ground truth (internal traces; comparison only)

| Amplitude V | Black-box / internal decay V/s | Black-box / internal UP width mV |
| --- | --- | --- |
| 0.1500 | -1.2591 / -1.5000 | 30.4116 / 31.7182 |
| 0.2667 | -3.0019 / -2.6667 | 37.8558 / 32.5096 |
| 0.3833 | -4.0202 / -3.8333 | 36.6055 / 33.4211 |
| 0.5000 | -4.9170 / -5.0000 | 34.5156 / 33.7986 |
| 0.6167 | -5.8744 / -6.1667 | 33.4171 / 34.2042 |
| 0.7333 | -8.6188 / -7.3333 | 41.5625 / 34.5704 |
| 0.8500 | -8.9270 / -8.5000 | 37.3596 / 34.9298 |

### Numerical ablation at 0.5 V (DC + reference solve)

| Noise | Numerical Hz | DC rate Hz | Reference rate Hz | Width mV | Decay V/s |
| --- | --- | --- | --- | --- | --- |
| True | 50000 | 142.105 | 168.000 | 38.6179 | -5.4878 |
| True | 100000 | 143.158 | 168.000 | 40.2542 | -5.7627 |
| False | 50000 | 142.105 | 172.000 | 33.4507 | -4.7535 |
| False | 100000 | 143.158 | 168.000 | 40.2542 | -5.7627 |

## Scope

The black-box solve identifies one width per direction only where both measurements excite it; a direction absent from DC and the reference ramp stays uncharacterized. The shared-width assumption across 0 and 1 V/s is validated by the faster-slope linearity checks, not assumed for all slopes. Near-cancellation mixed-direction activity is reported as observed counts; the frozen curve is a tendency estimate, not a hard direction divider. Production W1/C1 definitions are unchanged.

Reproduce with `MPLBACKEND=Agg python run_dc_characterization.py`; focused checks: `MPLBACKEND=Agg python -m unittest discover -s tests -p test_level_characterization.py -v`. Full numbers: `results.json`; artifact and inputs: `{adc}.pkl`.
