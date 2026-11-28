# Exact-characterization-recording investigation

## Conclusion

The mismatch is reproducible using the very observations used to build W1. There is a structural inconsistency between endpoint-conditioned interval durations and input time occupancy, a loss of output-direction information, substantial histogram quantization in the baseline configuration, and separate numerical differences between the two simulator entry points.

Conditional width/frequency histogram construction and same-bin power aggregation passed the exact-recording checks. The large width discrepancies appear when mixing conditional distributions with D1*C1. They do not require a new signal, different random seeds, or a different simulator.

This investigation adds observation capture, diagnostics, and a separately named experimental exposure-normalized characterization. The existing experiment drivers still use their original C1/model definitions.

## Reproduction and artifacts

Run from the repository root:

```sh
MPLBACKEND=Agg python run_characterization_audit.py
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

`run_characterization_audit.py` is import-safe and has interactive cells. Its functions can be run independently:

- `run_audit()`: capture fresh characterization observations and compare the matrices with those exact observations; test rebinning without resimulation.
- `analyze_recordings(bundle, recordings)`: repeat only the analysis on a saved capture.
- `run_path_checks()`: compare characterization and ordinary LC simulation, matching source input and seed, with initialization/noise/timestep controls.
- `run_ablation_checks()`: noiseless, ideal, and leakage/timing-disabled controls using temporary ADC instances.
- `run_history_checks()`: compare three identical input cycles with retained analog state and noise disabled.
- `run_independent_checks()`: freeze candidate predictions, then simulate validation ramps with fresh noise seeds.

Artifacts here:

- `audit.json`: per-slope and pooled raw, equally binned, and predicted statistics; coverage, directional metrics, and cell-weight discrepancies.
- `simulation_paths.json`: simulator entry-point comparison.
- `ablations.json`: controlled non-ideality results.
- `history.json`: repeated-cycle results.
- `independent_candidate.json`: fresh-seed validation of the candidate correction.
- `*_recordings.pkl`: the characterization bundle and actual recorded inputs/events/directions/power used to construct it. These diagnostic pickles are generated locally and are not production caches.

## Experimental scope

The primary experiment uses all three mock LC ADCs, signed slopes ±0.5, ±5, and ±50 V/s, three independent repetitions per slope, 50 kHz numerical sampling, a 1 ms initial hold, and ramps spanning 0.10–0.90 V. Width uses 64 amplitude cells, power uses 8, both covering exactly the ramp range. This is 54 moving-ramp recordings in total, plus the characterization DC holds. Width/frequency histogram resolutions initially remain 127/1025 centers.

These are focused fresh characterizations, not the full 500 kHz, 32-slope, 20-repetition baseline. They establish exact-replay inconsistencies without claiming converged quantitative errors for the full baseline.

For each sweep, the observer captures the output of the same `_simulate` call that feeds matrix construction. Repetitions remain separate: no interval connects the end of one recording to the beginning of another. Predictions receive only characterization matrices and analytical occupancy of the prescribed ramps. Captured event counts are used exclusively as validation data and for explicitly labeled histogram-reassembly diagnostics.

The analytical input PMF agrees with the numerically computed PMF to a maximum cell-mass difference of 2.82e-6 in the primary grid. Raw input-excursion widths agree with abs(slope)*Δt to below 2e-16 V.

## 1. Main problem: C1 and D1 use incompatible notions of cell exposure

`model/matrices.py::rate_matrix` calculates C1 = number of complete intervals / summed durations of intervals assigned to a cell. An entire interval is assigned by its ending amplitude, even if it passes through many other cells.

`model/weighting.py::weighted_widths` and `weighted_frequencies` multiply that C1 by D1, which measures time physically spent inside the amplitude/slope cell.

For a finite record, these two durations can differ greatly. D1*C1 therefore need not reconstruct the original relative interval counts, even when the signal and observations are exactly those used to build the matrices.

### Direct example from the captured offset-injection data

For the −5 V/s ramp, the amplitude cell centered at 0.85625 V contains three short intervals across three repetitions:

- Summed endpoint-assigned interval duration: 0.0003 s.
- Actual input dwell time in the cell: 0.0075 s.
- Stored C1: 10,000 Hz.
- Relative count contribution inflation from substituting input dwell: 25×.

This strongly favors short intervals and short-interval frequency bursts over long quiet intervals assigned elsewhere.

### Exact-replay results

Pooled mean widths, in mV:

| ADC | Raw observations | Observations on W1 bins | D1*C1*W1 prediction |
| --- | ---: | ---: | ---: |
| DAC | 3.9233 | 3.9266 | 3.9248 |
| Offset injection | 23.0154 | 23.0190 | 3.2999 |
| S/H | 8.5897 | 8.3093 | 5.1234 |

The conditional histograms can be recombined exactly using their original cell counts, confirming that the interval samples themselves were not lost. Replacing D1 with observation-derived interval-duration occupancy would also reconstruct those counts, but would violate the model's input-only prediction boundary. The audit does not make that substitution in prediction.

The analytical two-cell counterexample in `tests/test_characterization_audit.py` reproduces the same failure without any ADC simulation or noise.

## 2. Missing cells amplify the problem, but are not its sole cause

Native 64-cell width coverage is 100% for DAC, 55.71% for offset injection, and 92.04% for S/H. A long interval votes only at its endpoint; cells traversed without endpoints remain undefined.

Rebinning the same offset-injection observations to 8 amplitude cells yields 100% coverage, but predicted mean width is still 10.9112 mV versus the equally binned reference 23.0190 mV. Thus full coverage alone does not repair the weighting inconsistency.

For S/H, 8 cells improve the prediction to 7.8980 mV versus 8.3093 mV on the same width bins. Finer amplitude grids are not automatically more accurate under the current conditioning.

Repeating the analysis on the baseline's narrower 0.15–0.85 V center grid, with matched endpoint-domain measurements and input occupancy, still produces substantial errors. S/H mean width is 8.5567 mV on the bins versus 5.0406 mV predicted. Guard-band mismatch is therefore not the primary explanation.

## 3. Actual output direction cannot be inferred from input slope

`characterize_adc` receives event directions but does not encode them in W1/F1/C1. Directional weighting subsequently uses input-slope sign.

Captured results:

- S/H at −0.5 V/s: 100% of complete intervals end with an UP event.
- Offset injection at −0.5 V/s: 96% end with an event opposing the negative input slope.
- Across the primary pooled S/H data, 38.95% of complete intervals have output direction opposite to input slope.

Time-domain measurements use actual event directions. Consequently, their directional widths and drift are not the same observable as the model's slope-conditioned quantities. This is missing model information, not a plotting sign error.

Leakage-disabled, noiseless controls eliminate opposite-direction events. Single open ramps are used to inspect directional activity, not to interpret normal input tracking as reconstruction-error drift.

## 4. Histogram quantization is separately measurable and significant

The current saved 500 kHz S/H characterization has:

- Width-center spacing: approximately 3.3864 mV.
- Frequency-center spacing: approximately 243.8925 Hz.
- Lowest positive frequency center: approximately 132.3328 Hz.
- Highest frequency center: approximately 249,878.3 Hz.

Rare short intervals expand the global frequency range. Low-frequency statistics are then represented by very coarse centers. Inverse-frequency weighting further changes R1 when raw Δt weights are replaced by reciprocal bin centers.

The primary S/H raw mean width is 8.5897 mV; quantizing the observations alone changes it to 8.3093 mV. Refining width resolution to 1025 centers gives 8.5873 mV, while the model still predicts only 5.4149 mV. Thus quantization contributes, but does not explain the large aggregation discrepancy.

For the offset-injection pooled event-rate mean, raw-duration weighting gives 58.55 Hz. Applying reciprocal frequency-bin centers to the same observations gives 65.07 Hz at the native frequency resolution. Refining to 16,385 centers brings that diagnostic to 59.13 Hz, while prediction remains about 279.88 Hz because the operating-point weights are still wrong.

Raw versus equally binned comparisons are reported separately rather than treating all differences as model error.

## 5. Power passes exact-recording consistency

For each signed slope and the pooled ensemble, the independently histogrammed native power traces match the D1-weighted conditional power histogram to numerical tolerance. Mean, median, and population sigma are reported using the same power bins; raw native moments are also retained.

This agreement uses matching input-domain windows, elapsed-time weights, and the same pulse traces. It does not establish accuracy for arbitrary history-dependent inputs, but it shows that the current power aggregation can reconstruct its own characterization ensemble.

## 6. The simulator entry points are numerically different

### Ordinary simulation truncates the source and changes the timestep grid

In `adc/adc.py::LC_ADC.run`, `tf_n = int(tf_s * fs)` followed by slicing `[:tf_n]` drops the final source sample in the controlled replay. The numerical grid uses `ceil(T*fs)` points rather than the characterization engine's endpoint-inclusive grid.

At 50 kHz, for a ±5 V/s ramp:

- Characterization uses 8051 input points; ordinary simulation uses 8050.
- The ordinary input endpoint is wrong by approximately 0.1 mV, consistent with one 20 µs sample at 5 V/s.
- The endpoint error halves when frequency doubles.
- Even with noise disabled, the falling DAC example produces 203 versus 204 events.

### S/H initialization differs

Characterization explicitly initializes the held voltage and leakage state to the starting input. The ordinary path starts from reset and relies on the initial hold.

With matched seed and the noisy falling S/H ramp, the two paths produce 8 versus 10 events. Explicitly matching the initial held state restores 8 versus 8; timestep/input differences remain. With noise disabled, matching the state reduces the largest paired falling-ramp timestamp difference from approximately 1.526 ms to 0.114 ms at 50 kHz.

### Characterization can execute the endpoint twice

For T = 0.017 s and fs = 50,000 Hz, floating-point multiplication falls slightly above 850. Taking the ceiling and then clamping each loop time to T causes two circuit updates at exactly 0.017 s. All three repetitions of each ±50 V/s ramp have this duplicate final input timestamp.

The diagnostic records these duplicates. Only zero-duration duplicate input points are collapsed when calculating input occupancy; captured event observations and their metric samples are not filtered or altered.

These are independently reproducible implementation issues. They cannot account for the exact-recording aggregation failure, which bypasses differences between the two simulator entry points entirely.

## 7. Controlled non-ideality and history checks

Noiseless ablations, using narrower 0.4–0.6 V ramps and two repetitions, show:

- Ideal DAC: raw mean width 3.92081 mV, predicted 3.92078 mV.
- Offset injection without noise: raw 17.9578 mV, predicted 0.7005 mV.
- Offset injection without noise or leakage: raw 25.8580 mV, predicted 0.5506 mV. The inconsistency therefore does not require noise or leakage; the existing delayed-loop behavior can produce short/long interval mixtures too.
- S/H without noise: raw 4.6923 mV, predicted 3.6886 mV.
- S/H without noise or leakage: raw 33.0767 mV, predicted 33.0606 mV.

Three identical noiseless chirp cycles have D1 differences below 6e-16. Nevertheless, the offset-injection ADC produces 36, 36, and 42 events across those cycles. This confirms history sensitivity beyond input occupancy, although the ordinary simulator's numerical-grid differences are still a confounder for quantifying its precise size. The same-recording failures above do not depend on this history experiment.

## Recommended correction order

1. Unify endpoint/timestep and held-state conventions between characterization and ordinary simulation, with explicit regression tests and cache invalidation for affected numerical results.
2. Integrate the separately tested exposure-normalized intensity after explicitly selecting its scientific definition. Distinguish complete-interval intensity from all-event count rate, and retain measured zero-count exposure separately from unavailable measurements.
3. Preserve actual event-direction information in characterization, including its joint association with widths, to support directional predictions. The candidate below already retains this information.
4. Repeat exact-recording closure with common bins and domains before evaluating independent seeds, continuous chirps, and biological inputs.
5. Refine histogram resolution and assess remaining history dependence only after those consistency checks pass.

## 8. Candidate correction: exact closure and fresh-seed validation

`model/exposure_diagnostic.py` implements an experimental characterization artifact with explicit physical-dwell denominators:

- Joint output-direction/width intensity: complete interval counts in each cell and width bin, divided by physical input dwell in the cell.
- Frequency intensity: complete interval counts in each cell and frequency bin, divided by the same physical dwell.
- Directional event intensity: all actual UP/DOWN events divided by physical dwell, separately from complete intervals.
- Measured zero-count cells retain zero intensity; cells with no measured exposure remain marked unavailable.

`predict_exposure(artifact, D1)` receives only these characterization matrices and the input PMF. It has no waveform, ADC, simulation observation, or measured validation count input. C1 retains its original definition and the production weighting path is unchanged.

### Same-recording closure

For all three ADCs, D1 weighting now reproduces the entire equally binned width and frequency histograms and actual directional event rates to numerical precision. Therefore their mean, median, and population sigma also agree. R1 formed by reciprocal frequency-center weighting agrees with its equally binned counterpart; raw-duration versus reciprocal-bin-center quantization remains separately visible.

| ADC | Equally binned mean width, mV | Original model, mV | Exposure candidate, mV |
| --- | ---: | ---: | ---: |
| DAC | 3.926645 | 3.924770 | 3.926645 |
| Offset injection | 23.019044 | 3.299888 | 23.019044 |
| S/H | 8.309338 | 5.123415 | 8.309338 |

For S/H, the candidate's pooled all-event rates are UP = 146.208709 Hz and DOWN = 5.349099 Hz, exactly matching the source observations. Directional counts are no longer inferred from the ramp sign.

### Leave-one-repetition-out

Each fold characterizes intensity using two repetitions and evaluates the third. Histogram axes are fixed from the original pooled bundle; this is a diagnostic cross-check rather than fully independent axis selection. Width means remain close for all ADCs. S/H frequency means vary substantially among repetitions: approximately 317, 399, and 230 Hz on the common bins. This exposes variation from rare short intervals that averaging only three repetitions does not resolve.

### Fresh independent seeds

Candidate artifacts and all predictions were frozen before running six new signed-ramp simulations per ADC, using seeds 900000, 900001, 900002, 900004, 900005, and 900006. Axes were not adjusted using validation results. No validation interval fell outside the existing width/frequency axes.

| ADC | Fresh equally binned mean width, mV | Candidate, mV | Fresh equally binned mean frequency, Hz | Candidate, Hz |
| --- | ---: | ---: | ---: | ---: |
| DAC | 3.927712 | 3.926645 | 4814.26 | 4822.19 |
| Offset injection | 22.366385 | 23.019044 | 5056.63 | 5000.02 |
| S/H | 8.273938 | 8.309338 | 397.19 | 315.74 |

The large same-recording width bias is removed. Independent observations still show sampling variation: the S/H frequency mean differs by about 20.5% relative to this fresh observation; offset-injection medians also move substantially between ensembles. This candidate is not a claim of complete convergence or history-independent predictive accuracy.

The next implementation step is production integration of explicitly named exposure and direction artifacts, followed by full-baseline numerical/repetition convergence. Numerical simulator-path issues and bin-resolution limits remain independently actionable.

## Verification

The repository test suite includes observation-capture invariance, the analytical weighting counterexample, exact candidate histogram reconstruction, and prediction independence from the captured recordings. Passing these tests validates the diagnostics and candidate closure; it does not imply that the original production statistical model is scientifically self-consistent.
