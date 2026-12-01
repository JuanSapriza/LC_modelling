# LC model

## Setup and execution

Use Python 3.10+ and run from the repository root:

```sh
python -m pip install -r requirements.txt
python run_experiment.py
```

Edit the configuration, signal definitions, `EXPERIMENTS`, and execution controls in `run_experiment.py` before running. It currently selects `offinj_adc` with 10 Hz and 60 Hz sine signals and runs empirical simulations only, with plotting enabled. `example_experiment.py` demonstrates the full characterization → empirical/statistical → comparison pipeline. Both scripts execute at import time; do not import them just to access settings.

## Structure

```text
run_experiment.py
example_experiment.py
run_characterization.py
adc/
  adc.py
  definitions/
model/
  characterization.py
  empirical.py
  statistical.py
  simulation.py
  comparison.py
  storage.py
signals/
  generator.py
  loader.py
  data/
tools/
runs/
```

## Signals

Stored signals live only in `signals/data/*.pkl`.

```python
from signals.loader import load_signal

ecg = load_signal(
    "ecg",
    start_s=0,
    end_s=5,
    sampling_frequency_Hz=50_000,
    amplitude_Vpp=0.8,
    offset_V=0.5,
    output_name="ecg_5s",
)
```

`load_signal()` accepts either a directly pickled `Timeseries` or the portable pickle representation used by the bundled ECG, and always returns a new local `Timeseries`.

Synthetic signals are generated on demand:

```python
from signals.generator import generate_sine, generate_sinc

sine = generate_sine(frequency_Hz=10, sampling_frequency_Hz=50_000, duration_s=5, amplitude_V=0.35, offset_V=0.5)
sinc = generate_sinc(sampling_frequency_Hz=50_000, duration_s=5, width_s=0.1, amplitude_V=0.35, offset_V=0.5)
```

`signals/loader.py` also provides `save_signal()` and `list_signals()`.

## Experiments

ADCs are still selected by definition filename in `adc/definitions/`. Signals are actual `Timeseries` objects:

```python
EXPERIMENTS = [
    ("test_adc", ecg),
    ("test_adc", sine),
]
```

Execution controls select stages independently:

- `CHARACTERIZE_ADC`: generate/cache ADC characterization. Required before statistical runs with the same characterization settings; not required for empirical-only runs.
- `RUN_EMPIRICAL` / `RUN_STATISTICAL`: run the selected stages or reuse their cached results.
- `RUN_COMPARISON`: compare existing empirical and statistical results; it does not generate missing prerequisites.
- `FORCE_RECOMPUTE`: bypass caches for enabled stages. Use after changing model implementation code, which is not included in cache keys, or metric settings affecting cached empirical results.
- `PLOT_RESULTS`: plot saved results when `SIMULATION.runtime.plot_intermediate` is also enabled.

For a fresh full-pipeline run, enable characterization, empirical, statistical, and comparison stages. Histories are saved under `runs/`, one pickle per ADC definition/realization.

The run cache identifies signals from their returned data/time/parameters and loader/generator provenance. Repeating the same signal transformation reuses the cached result; changing crop, sampling rate, amplitude, offset, generator settings, or source pickle creates a new signal entry.

## Model order and verbosity

Configure these fields in `SIMULATION` near the top of `run_experiment.py` (example values, not necessarily the current defaults):

```python
statistical=StatisticalSimulationParameters(
    model_order="D2",   # "W", "D0", "D1", or "D2"
    ...
)

runtime=RuntimeParameters(
    verbosity=1,        # 0=compact, 1=normal, 2=verbose
    ...
)
```

The selected order is the deepest model evaluated. Lower-order models are also reported when possible:

- `W`: ADC characterization only.
- `D0`: amplitude occupancy `D0(V)`.
- `D1`: amplitude/derivative occupancy `D1(V,V')`, constant derivative between crossings.
- `D2`: full second-order model `D2(V,V',V'')`.

Selecting a lower order avoids computing higher-order signal histograms and transition propagation.

`model_order` controls statistical calculations only; setting it does not enable `RUN_STATISTICAL`. The working driver's current `"W"` setting therefore does not calculate W-only metrics while statistical execution is disabled.

W-only drift uses the global characterized mean width as reconstruction step and averages
`sign(V') * (w_global_mean - w_state_mean)` over characterized `(V,V')` states. It therefore
reports drift per crossing, but not drift per second because W alone contains no signal event rate.

## Signal reconstruction grid

```sh
python run_reconstruction.py
```

`run_reconstruction.py` is an import-safe, editable `#In[]:` experiment. It runs the four mock ADCs as **rows**, and stored ECG, stored GSR, and a generated sine as **columns**. Every panel overlays the same conditioned raw ADC input (black) and the reconstructed digital output (red, zero-order hold). It requires no characterization caches. Edit the signal crop/duration, input peak-to-peak amplitude/offset, numerical frequency, and ADC factories in this file; ADC design parameters still come from their existing definitions.

- All `signals/data/*.pkl` files load directly as `tools.timeseries.Timeseries` with `pickle.load`. `gsr.pkl` uses the original first array with timestamps at the **user-assumed 200 Hz source rate**; this assumption is recorded in its metadata. The second, untimed array is preserved exactly in `signal.params["Additional source arrays"][1]`. `eeg_ann.pkl` contains spike timestamps with an empty data array, so it is an annotation record rather than an amplitude waveform. The empty `sinc.pkl` was removed.
- Biological extracts are independently scaled to the configured voltage range (default 0.15–0.85 V). “Raw ADC input” means this conditioned input, not the unscaled recording. No additional smoothing/filtering is performed; numerical upsampling uses linear interpolation. The same input is used for every ADC.
- LC reconstruction accumulates emitted UP/DOWN events using nominal LSB steps, including direction reversals; S/H uses its nominal comparator level distance. FR reconstructs nominal voltages from sampled codes. The script does not plot internal analog held levels, infer crossing voltages from the raw signal, fit gain/offset, or compensate latency. A short initial DC hold settles reset transients; the LC decoder is initialized once to the quantized first input. Drift, leakage, missed events, and overload remain visible, including excursions outside the input voltage range.
- `PLOT_AFTER_EACH_ADC=True` previews the completed rows before starting the next ADC. Close the graphical plot to continue or interrupt to stop; inline/headless backends cannot provide a blocking graphical pause. Set `PLOT_AFTER_EACH_ADC=False` for only the final grid, or `PLOT_RESULTS=False` for headless execution.
- `PROGRESS=True` updates one terminal line during each simulation: ADC/signal names, overall and per-ADC percentages, active-signal percentage, completed/total steps, and simulated time (including the initial hold). Updates are throttled to roughly 1% of the active simulation. Each ADC ends with one summary line, before plotting. `PROGRESS=False` keeps only those summaries. Overall progress weights signals by simulated duration within each ADC.
- The grid is saved to `figures/figs/adc_signal_reconstructions.pdf`; with intermediate previews, each completed row updates the PDF before displaying it. `run_reconstructions()` returns the inputs and lightweight reconstructed `Timeseries` objects, not large ADC circuit histories. Long extracts are bounded by `MAX_SAMPLES_PER_RUN`.

## Signal-conditioned matrix comparison

### DC decay and effective level width

Run `MPLBACKEND=Agg python characterization_and_evaluation.py` for the black-box level experiment. Part 1 runs DC holds at 7 `CHARAC_WIDTH_DC_BINS_V` levels and up/down ramps over 0–1 V at the magnitudes in `CHARAC_WIDTH_SLOPE_BINS_V`. The width matrix has 64 `CHARAC_WIDTH_AMPLITUDE_BINS_V` cells and separate signed-slope columns. Each consecutive-event interval contributes w = |input slope| × Δt × dir, using the ending event's measured direction (UP = +1, DOWN = −1). The interval's midpoint selects its amplitude cell; the input slope selects its column, independently of event direction. No event-direction filter is applied. Signed samples and both direction counts are saved; mean, median, and standard deviation use |w|. The power matrix uses coarser `CHARAC_POWER_AMPLITUDE_BINS_V` and `CHARAC_POWER_SLOPE_BINS_V` cells with pooled energy/dwell time. The separate rate-solve diagnostics do not determine the sign of W.

Part 2 loads `outputs/dc_characterization/characterization.pkl`. In `characterization_matrices.png`, width hue is (cell median |w| − global median) / global median, and whiteness represents std(|w|). A black line marks equal positive/negative interval counts between cells with opposite majority signs; missing cells are masked, and mixed-sign cells retain both counts. This is a measured sign summary, not a modeled cancellation or no-event boundary. Power uses absolute values with green = 0 and red = maximum. Evaluation prints rate comparisons, triangle and near-cancellation checks, and mock internal-trace comparisons.

For exact-recording consistency diagnostics, run `MPLBACKEND=Agg python run_characterization_audit.py`. This import-safe experiment captures the very ramps used to construct the matrices, compares raw/equally binned/predicted metrics, and runs resolution, simulation-path, non-ideality, repeated-cycle, and fresh-seed checks. Results and captured observations live in `outputs/characterization_audit/`; see `outputs/characterization_audit/REPORT.md` for the findings and limitations. Diagnostic logic lives in `model/characterization_audit.py`; `characterize_adc(..., observation_callback=...)` exposes raw sweep observations without changing matrix definitions. `model/exposure_diagnostic.py` contains a separate experimental physical-dwell/directional-intensity characterization and matrix-only predictor; the production comparison still uses its original definitions.

```sh
python run_conditioned_comparison.py
```

This flat, interactive `#In[]:` experiment studies **one manually selected LC ADC**. It executes at top level (including on import), by design. ADC selection is explicit in cell 2 (currently `adc = sh_adc.make_adc()`; DAC and offset-injection factories are also imported), and settings/inputs are visible in `run_conditioned_comparison.py`. There is no all-in-one runner.

`USE_CHARACTERIZATION_SIGNAL=True` (default) selects a single **continuous ramp chirp**; `False` selects the existing ECG/GSR/sine inputs. Cell 2 calls `signals.generator.generate_chirp(...)` and assigns `signals = {"Chirp": chirp}`. All waveform construction and generator provenance live in `signals/generator.py`. The chirp visits every positive characterization slope in ascending order, with one up/down triangle per slope (`periods_n=1` by default). It spans the overlap of the width and power amplitude-center ranges (currently 0.15–0.85 V). Characterization's outer guard bands are excluded to keep the entire input inside both matrix domains. It has no DC holds and retains ADC state through reversals: it is a controlled same-slope test, not an exact replay of the separately reset characterization sweeps.

The generator prescribes piecewise-linear knots at both amplitude grids' bin edges, preserving the exact slopes and enabling duration-weighted D1 integration without numerical slope rounding. The chirp uses the same prediction, simulation, initial hold, and export pipeline as any other signal. Existing matching W1/P1 caches are reused. Current settings give about 17.75 s and 8.88 million numerical samples, accommodated by `MAX_SAMPLES_PER_RUN=10_000_000`.

Its cells explicitly perform these steps:

Each cell resets a monotonic wall-clock timer and prints its elapsed time on successful completion, for example `Cell 3 — characterization: 12.4 min`. Times use one decimal place in minutes. The export/plot cell includes time spent waiting for a blocking plot window to close. Each ADC/signal simulation also shows elapsed minutes alongside live progress and prints a final duration (including on interruption/failure). Cache hits report **cache-load time**, not the original simulation duration. Characterization also reports elapsed time separately per ADC. These timers do not change cache identities, numerical parameters or metrics.

The driver validates **all inputs before characterization or any signal simulation**, printing sample counts including the initial hold. Its explicit `MAX_SAMPLES_PER_RUN = 10_000_000` is a time-domain execution guard, forwarded through `get_time_domain_simulation(..., max_samples=...)`; it is independent of characterization sweep limits. For example, 2 s at 500 kHz plus a 2 ms hold needs 1,001,001 samples, exceeding the lower-level default of 1,000,000. Raising this guard does not alter cache identity. If a later signal fails, completed observations have already been saved separately: keep `FORCE_SIMULATION=False` and rerun the simulation cell to reuse them rather than repeating characterization or completed simulations.

Characterization has its **own explicit** `MAX_CHARACTERIZATION_SAMPLES_PER_RUN = 1_000_000`, settling and DC-hold controls. Its longest sweep is checked before any expensive work; for the current 0.5 V/s minimum slew, 0.10–0.90 V ramp and 500 kHz simulation, 800,501 samples are required. The old hidden 250,000-sample cap skipped slow ramps and produced partial matrices. `get_characterizations` now rejects insufficient budgets before starting and refuses to save fresh caches with failed runs. Low-level characterization still returns diagnostics/partial matrices for deliberately bounded diagnostic experiments. Guard-band ramps start outside the measured amplitude bins so initialization transients do not become a model of behavior at sine extrema.

1. Select the ADC, signals, characterization grids and simulation parameters.
2. Generate the characterization-slope chirp, or load ECG/GSR and generate the sine; compute each selected signal's D1 matrices immediately.
3. `get_characterizations(...)` obtains W1x/W1xs, F1/F1xs, R1/R1xs, C1/C1xs and power from **one shared set of characterization simulations**; post-processing grids remain independent.
4. `W1C, P1C, F1C, R1C = get_weighted_characterization(D1, W1, P1, variant="x")` applies `D1*C1*W1`, `D1*P1`, `D1*C1*F1` and globally normalized `D1*C1*R1`. Repeat with uniform occupancy for 𝒰. `WIDTH_VARIANT="xs"` selects the other amplitude assignment without another simulation.
5. Calculate every matrix metric **before obtaining simulations**, using only weighted distributions, D1 and the nominal decoder step. No waveform lookup or measured count enters prediction.
6. `get_time_domain_simulation(...)` obtains observations including native instantaneous-power traces.
7. Measure power histograms, width intervals and directional rates with separate small functions; assemble already-calculated values in `ConditionedComparison`.
8. Print, export and plot.

Characterization cache loading lives in `model/matrix_io.py`; simulation/reconstruction in `model/reconstruction.py`; simulation caching/export in `model/conditioned_io.py`; matrix-only weighting in `model/weighting.py`; individual distribution/asymmetry/drift functions in `model/distributions.py`; small time-domain measurements and the comparison container in `model/conditioned.py`; presentation in `model/conditioned_plots.py`. There is no combined metric orchestrator. Local distortion is intentionally excluded.

### Inputs, conditioning and definitions

- `get_characterizations(...)` loads one joint W1/P1 characterization cache for the explicit settings. On a cache miss, it calls `adc.characterize(...)` once: every slope/repetition and DC hold generates both crossing events and instantaneous power, followed by two post-processings. It never calls separate width/power simulation wrappers. Set `CHARACTERIZE=True` to generate a missing shared characterization. This call does not simulate ECG/GSR/sine inputs.
- D1 is computed when loading the input signals: once on W1's amplitude grid and once on P1's independent amplitude grid. `D1` passed to weighting is a dictionary with `"width"` and `"power"` `DatasetPMF` objects. No W/P interpolation or signal-derived characterization grid is introduced. The numerical simulator linearly interpolates those same loaded signals; its initial DC hold is excluded from measurement.
- The ECG is scaled to **0.50 Vpp centered at 0.5 V**, i.e. 0.25–0.75 V; GSR and sine retain the existing 0.70 Vpp range. Both matrix drivers use 16 logarithmically spaced slopes from 1 to 200 V/s in each direction, plus an explicit DC point, for 33 derivative centers. Midpoint edges are derived correctly for nonuniform slopes. Amplitude and width centers remain uniform. This changes only the paper-matrix workflow; legacy `CharacterizationParameters` retains its linear-grid requirement.
- For LC, W1x/W1xs are **interval-count PMFs normalized independently inside each V,V′ cell**. Each complete interval contributes one vote to one endpoint-amplitude bin, never duration weighting or overlap splitting. W1x reconstructs amplitude from the known ramp start, the first crossing's absolute-time anchor, and accumulated signed widths. W1xs reads the actual aligned applied input. The first crossing starts the sequence but contributes no invented width.
- F1/F1xs histogram `fₓ=1/Δt` from those same intervals, with one vote per interval and per-cell normalization. **R1/R1xs have the same 3D shape as F1/F1xs**: divide each probability by its positive fₓ bin center and normalize **globally across all finite amplitude/slope/frequency entries**, not cell by cell. Unsupported entries remain NaN. R1 thus describes duration-weighted rather than event-weighted activity; its within-cell sums are not generally one.
- The previous 2D reciprocal-mean-interval matrices are now named **C1/C1xs**: interval count divided by accumulated raw interval duration, i.e. `1/μ(Δt)` or `abs(V′)/μ(w)` before histogram quantization. Computing C1 from raw intervals prevents histogram resolution changing the count-rate estimate. C1 is not μ(fₓ), nor is it the new R1 distribution.
- Signal crossing contributions remain **`D1*C1*W1` and `D1*C1*F1`**. One C1 value multiplies the entire conditional cell. Do not additionally multiply individual width bins by `abs(V′)/w`. Marginalize operating points, then normalize for width/frequency statistics. `W1C.C1_Hz` contains `D1*C1` (weighted contributions, not raw C1); its sum supplies the whole-record count-rate model and the existing drift calculations.
- Event-rate contributions are `D1*C1*R1`, marginalized over amplitude and globally normalized once. Because R1's original normalization is a single scalar, this is exactly **`R1C = normalize(F1C/fₓ)`**, including across cells with different interval rates. Per-cell normalization would change these operating-point weights and is deliberately not used. Frequency and rate have their own μ, η, population σ in the table; all activity values display in kHz.
- Report **crossing-conditioned widths only**: μ(w), η(w), population σ(w), directional mean/median pairs, Δw in µV, and `100*Δw/μ(w)` in percent. Each directional half is normalized independently. Weighted medians use cumulative mass, taking the adjacent-value midpoint at an exact half-mass boundary; equal-weight samples agree with `np.median`.
- In the t-domain, consecutive timestamps define `Δtᵢ=tᵢ₊₁−tᵢ` and `fᵢ=1/Δtᵢ`. F1 metrics give every complete interval equal weight. R1 metrics use the same fᵢ values with normalized weights `pᵢ=Δtᵢ/ΣΔt`. Compute μ(r)=Σpᵢfᵢ, η(r) as the duration-weighted median, and σ(r)=√Σpᵢ(fᵢ−μ(r))². No waveform, direction filter or recording-time window is needed for these measurements. Fewer than two events gives undefined interval statistics, not a fabricated zero-rate distribution.
- For N events, **μ(r)=(N−1)/(t_last−t_first)**. Incomplete intervals before the first event or after the last are not invented. Count rate N/T is retained internally only for the established drift calculation, not displayed as an extra comparison row. For alternating 1 ms/2 ms intervals, μ(fₓ)=750 Hz, η(fₓ)=750 Hz, σ(fₓ)=250 Hz; duration weighting gives μ(r)=666.7 Hz, η(r)=500 Hz, σ(r)=235.7 Hz. Model R1 uses binned fₓ, so its moments can also differ from raw-duration C1 through frequency-bin quantization and unsupported-state coverage.
- σ measures population spread, **not a lower/upper bound and not an assumed Gaussian shape**. A positive skewed distribution can have σ greater than μ without any negative samples: probabilities 0.9/0.1 at 1/49 kHz give μ=5.8 kHz and σ=14.4 kHz. Conversely, a large model/t-domain mismatch is not explained away by this property; initialization bursts, overload, missing sweeps and binning must be checked separately.
- D1 slope asymmetry is rising-time probability minus falling-time probability, fully marginalized over amplitude and slope magnitude; display in percentage points in each signal's grouped header, not in the ADC metric rows. Zero-bin/outside time is not renormalized away. This scalar summarizes D1; the full D1 remains necessary for prediction.
- **Crossing drift** is `(R_positive - R_negative)/(R_positive + R_negative)`, displayed in percent: nominal levels per crossing. Drift per second is this fraction times total rate, in levels/s; multiply by nominal decoder step for V/s. Matrix rates come only from matrix crossing contributions. Simulation uses all actual directional event counts divided by analyzed duration, including reversal events. No events means undefined drift/crossing and zero drift/second.
- Crossing drift represents reconstruction-error drift for a **closed input**. Nonzero input displacement is not subtracted silently: signal headers show endpoint mismatch, and raw reports retain the binned D1 mean signed slope. A closed waveform need not remain exactly closed after slope binning or missing width support. The previous endpoint-error and width-error drift estimators are no longer the table's drift definition. Presentation changes do not change drift calculations or normalization.
- Simulation widths use input differences between **all consecutive conversion events**, one vote per interval, with the second event's output direction. No direction-change intervals or events are filtered. **Zero input excursion is retained with width zero**: an S/H or other leaky/noisy converter can emit events while the applied input stays flat. Equal endpoint input values alone do not prove an invalid output-level recrossing. These intervals count in the measured mean/median/sigma, while their actual event timestamps/directions remain available for frequency, rate, drift and power. Step 7 reports their count; it does not add an epsilon or require resimulation. Positive ramp-characterized LC width at DC remains undefined, so this does not invent missing W1 support. Native ideal-DAC tests separately verify that opposite recrossings of the last output level emit no event. Out-of-range timestamps are rejected rather than silently clamped by interpolation.
- Every scalar has a small function: `width_asymmetry`, `normalized_width_asymmetry`, `extract_slope_asymmetry`, `crossing_drift`, `drift_per_second`, `drift_voltage`. Matrix weighting currently targets LC; it explicitly rejects applying LC crossing conditioning to FR. Native power output and power characterization support **all four ADCs**.

### Power and coverage

`extract_power_metrics(P1C)` returns mean and **population sigma** of the full instantaneous-power distribution; `extract_power_median(P1C)` supplies η(P). P1C mixes conditional power histograms using D1, including within-state variation. **Missing power mass invalidates all three full-record statistics**, including the mean: neither treating unknown states as zero power nor renormalizing them away gives the requested full-record prediction. The comparison driver checks power coverage before signal simulations and stops with an explicit error if it is incomplete. Power remains time-weighted; removing time-conditioned width statistics does not change its definition. Short crossing-energy pulses can legitimately give power sigma larger than mean power.

Each simulator emits `power_trace.time_s` and `power_trace.power_W` **during execution**. Native power is left-held between updates; scheduled pulse endings are inserted at their exact modeled times. LC events start rectangular pulses of energy `crossing_energy_J` over `max(loop_delay_s, numerical_step_s)`; FR conversions use explicit `FRDesignParameters.conversion_time_s` (default 20 µs, illustrative) and `conversion_energy_J`. Overlapping pulse contributions add. No comparator pulse duration is measured afterward. Idle power is evaluated at numerical input samples, so ramp integration has ordinary timestep error. Power parameters remain behavioral, not calibrated supply-current waveforms.

The simulation histogram uses elapsed-time weights across the analyzed native trace, excluding the initial hold. Pulses crossing recording boundaries contribute only their in-record energy, including carry-in from the hold. Matrix and simulation power metrics use the same characterization power centers. `POWER_BINS_N` controls finite histogram-center quantization; `bundle.P` separately preserves the unbinned native mean for checking that error. There is **one power sigma**, no 100 ms/window sigma and no waveform-based predicted power trajectory. Default sine settings are 10 Hz for 0.3 s: three nominal periods, noted in the output.

Unknown C1 cells add no predicted count-rate mass, with coverage reported rather than time renormalized. Width/frequency/rate distributions normalize over their supported contributions. Width is undefined at DC; F1/R1 can still contain measured DC activity. A finite hold with no events supplies a zero C1 estimate, not proof of physically zero activity or a zero-frequency R1 sample. Directional drift is unavailable for nonzero DC activity because input-slope sign cannot assign its directions. The zero-slope bin extends halfway to its neighboring slope centers, so it includes slow motion as well as flat input (±0.25 V/s for the current 0.5 V/s minimum slew). Coarse slope-bin bias remains a separate approximation.

The **𝒰** column constructs its own uniformly weighted characterization; **Model** uses signal D1. Uniform time per operating-point cell does not mean uniform crossing probability or uniform density per V/s on a log grid. Reference drift describes that artificial occupancy, not a particular recording.

Coverage is **ΣD1 over operating-point cells with an available characterization**, not a confidence score, accuracy percentage, or fraction of the waveform simulated. Width coverage is shown both as a fraction of the whole record and of time assigned to nonzero-slope bins; flat/near-flat bins do not supply positive LC widths. Power coverage uses the entire recording. Coverage and missing power support are checked/reported before expensive signal simulations. A fine endpoint grid can still have genuinely unsupported width cells; it must not be filled by filtering events or changing the width PMF definition. Finite ramp history, reversals, binning and unobserved long quiet intervals remain limitations even with full measured-cell support.

### Results and reuse

- Each ADC has one comparison PDF plus numeric exports. Column order is **𝒰, Sine, ECG, GSR**; each signal has **t-domain, Model (red), Error (% TD ref), 𝒰 Error (% TD ref)**. Section headings explicitly identify the reference: **% of TD σ(P)** for power, **% of TD σ(fₓ)** for F1, **% of TD σ(r)** for R1, and **% of TD μ(w)** for widths; drift retains its width-based references and dimensional units. The uniform value is shown once, but its errors use each signal's own t-domain reference. Crossing frequencies and count rates display in **kHz** (internal arrays/JSON remain Hz). Mean μ, median η and sigma σ are reported; directional pairs share cells. Δw uses **µV and two significant figures**; other metric values use three. Errors use **signed percentages with exactly one decimal place**, e.g. `+1.2%`, `-1.2%`; rounded zeros display simply `0.0`. No scientific notation is used for errors. Numeric export precision and existing drift values are retained.
- Signed model/uniform error is `100*(value-t-domain)/reference`. **All three moments within a power/activity distribution use its t-domain population sigma**: μ(P), η(P), σ(P) divide by σ(P)_TD; F1 moments divide by σ(fₓ)_TD; R1 moments divide by σ(r)_TD. The reference does not use the mean or μ+3σ. This measures discrepancy relative to distribution spread, not statistical uncertainty/standard error. Width and directional-width moments plus Δw retain overall t-domain μ(w) as their physical scale. Drift/s errors retain **%w/s**, drift/crossing errors **%w/crossing**, with nominal-level quantities converted using the decoder step. Zero, missing or nonfinite references give **N/A**, without a mean-based fallback. CSV rows include the actual `reference`, explicit `reference_label` and `reference_error_unit`, model `reference_error` and `uniform_reference_error`; errors are stored as fractions before display scaling. The separate legacy `relative_difference` remains ordinary relative difference for compatibility, not the displayed normalized error. These changes need only metric export/plot regeneration, not new characterizations or ADC simulations.
- CSV remains a machine-readable numeric export with individual scalar fields/rows; JSON uses SI/fractions and `null` for unavailable values, with signal metadata stored separately. Existing generated outputs, including old per-signal PDFs, are not automatically refreshed or deleted by source changes.
- Observations remain version 2 with native power traces: circuit equations have not changed for this metric update, so existing observations can be reused. Characterization **format version 4** distinguishes globally normalized 3D R1/R1xs from 2D C1/C1xs, selecting new caches without deleting old files. Metric changes alone never force signal simulation.
- Each comparison retains D1, C1, F1, R1, both width variants, weighted W1C/P1C/F1C/R1C and independent uniform counterparts. Matrix calculations receive no waveform, simulation observation or measured simulation count.
- `model.reconstruction.reconstruct_adc(..., return_observation=True)` retains the numerical input, event timing/directions or conversion codes, reconstruction, and native instantaneous-power trace without storing an entire circuit history.

## Chirp workflow storage and reuse

`step_by_step.py` separates reusable empirical results from the compact matrices:

- `runs/characterizations/<adc>_chirp_crossings.pkl`: the input, crossing events, power traces, and timestamp cell assignments.
- `outputs/characterizations/<adc>_chirp_widths.pkl`: C1, W1, P, bin coordinates, width statistics, normalization, and power totals/parameters.
- `signals/data/`: input Timeseries files, including the saved chirp and the selected D1 input.

The settings select which stages run:

- Both `FORCE_RUN=False` and `BUILD_MATRICES=False` (default): load the compact matrices, plot them, and compute the input's D1. No empirical files are read or written.
- `FORCE_RUN=False`, `BUILD_MATRICES=True`: rebuild matrices using the retained empirical file, without running the ADC or overwriting its saved results.
- `FORCE_RUN=True`: simulate, retain the empirical results, and rebuild the matrices. The optional last-run trace plot uses this fresh simulation.

In a fresh interactive session, run Imports and Settings, then start at **Load the compact matrices** to execute only the independent plotting/evaluation cells. Once the matrices are saved, empirical files may be deleted manually; matrix plots and D1 still work using `outputs/` and the selected input in `signals/data/`. Raw traces and rebuilding matrices require retained runs or a new simulation. No automatic deletion is performed.

## Matrix characterization (D1, W1x/W1xs, F1, R1, C1, P1)

```sh
python run_characterization.py
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

`run_characterization.py` has editable `#In[]:` cells for amplitude centers, logarithmic signed slope centers, full-scale endpoints, DC amplitudes, numerical frequency, repetitions, and plotting. It creates four **mock** converters: DAC LC, offset-injection LC, S/H LC, and a fixed-rate reference. Their parameters are illustrative, not matched/calibrated Table II results. The driver plots W1 and P1 only; D1 is not computed or plotted.

The driver performs **one shared characterization** per ADC: each stimulus/repetition is simulated once, then its crossing intervals form W1 and its native power trace forms P1/power histograms. Set amplitude centers independently with `AMPLITUDE_BINS_V` and `POWER_AMPLITUDE_BINS_V`; these control post-processing, not separate simulations. Both use the same `DERIVATIVE_BINS_V_S` slopes. Defaults give W1 a 32×33 amplitude/slope grid and P1 a 10×33 grid. Neither matrix is downsampled from the other. `run_characterizations()` returns native-grid views as `results[adc_name]["width"]` and `results[adc_name]["power"]`, sharing the same simulated realizations/noise seeds.

With `PLOT_RESULTS=True`, each ADC is saved and plotted before the next ADC starts. On an interactive graphical Matplotlib backend, the driver pauses at `plt.show(block=True)`: close the figure to continue, or interrupt the run to stop and edit settings. Completed caches remain available. Inline notebook and headless backends do not provide this blocking graphical pause. Set `ADC_FACTORIES=[make_dac]` to iterate on just the DAC ADC.

The DAC mock now uses **ideal-fast comparator/loop timing** (`cmp_tau_s=0`, `loop_delay_s=0`), while retaining its 8-bit levels, 0.2 LSB DAC mismatch and bounded 0.5 mV input noise. The previous arbitrary 40 µs comparator/20 µs loop combination failed the ±200 V/s ramps and generated short event bursts for some noisy slow-ramp starts. This is a mock-study parameter correction, not an event filter or fitted statistical correction. Numerical timestep and noise bandwidth still need convergence checks. Changing ADC parameters invalidates old characterization/observation metadata; old results must not be mixed with the faster mock. The FR mock has about 0.2 LSB peak static quantizer DNL, comparable to the DAC's 0.2 LSB peak step DNL; these are different interval definitions, not identical transfer functions.

Ramps cover 0.03–0.97 V while plotted amplitude centers cover 0.15–0.85 V. These guard bands reduce first/last-incomplete-interval gaps without extrapolating widths. Genuine no-complete-interval states near S/H leakage cancellation remain unsupported; `bundle.report` records them.

Each converter supports:

```python
import numpy as np
from adc.definitions.mock_offinj_adc import make_adc

adc = make_adc()
bundle = adc.characterize(
    amplitude_bins_V=np.linspace(0.15, 0.85, 8),
    derivative_bins_V_s=np.linspace(-80, 80, 9),
    simulation_frequency_Hz=50_000,
    runs_n=2,
    full_scale_V=[0.1, 0.9],
    dc_values_V=np.linspace(0.1, 0.9, 5),  # None: use amplitude centers
    dc_max_duration_s=0.08,
)
```

- Both drivers call `adc.characterize(..., power_amplitude_bins_V=...)` once for both matrices. `separate_characterization_matrices(bundle)` returns two native-grid views without simulation, interpolation or rebinning. Width/power-only wrappers remain available for intentionally requesting only one observable; the normal workflow never calls them separately.
- Stored axes contain bin centers, with at least two centers per axis; amplitude/width centers are uniform, while derivative centers may be nonuniform. Edges are neighboring-center midpoints, derived rather than persisted. Explicit `width_bins_V` or automatic `width_bins_n` controls width resolution. DC stimulus amplitudes and idle-power interpolation knots need not be uniformly spaced. Nonuniform slopes are plotted as a mesh, not stretched as a uniform image.
- `bundle.W1x` and `bundle.W1xs` have shape `(V,V′,w)` and are **interval-count PMFs** for LC; `bundle.W` aliases W1x for plotting. `bundle.F1`/`F1xs` and globally normalized `bundle.R1`/`R1xs` have shape `(V,V′,fₓ)` on `frequency_bins_Hz`; `bundle.C1`/`C1xs` are 2D reciprocal-mean-interval matrices in Hz. `frequency_bins_n`/`FREQUENCY_BINS_N` controls frequency resolution. Histogram moments have finite center-quantization error; C1 uses raw durations. Repeated runs have independent noise seeds with unchanged DAC mismatch. Fine V bins can legitimately contain no crossing endpoints; do not fill them by overlap weighting.
- `bundle.P` remains 2D native **mean power**. Separate `power_histogram` has shape `(V, V', power)` and stores time PMFs on uniform `power_bins_W` centers. The numerical power trace is split at amplitude-bin boundaries before histogramming. `power_bins_n` or explicit `power_bins_W` controls resolution. FR now retains actual conversion-clock phase instead of replacing pulses by a clock-phase average; check sufficiently long dwell times for convergence. These are behavioral estimates, not measured supply currents.
- Shared DC holds always use full `dc_max_duration_s` to avoid activity-dependent stopping bias. Their voltages are the union of requested DC and target power amplitudes, with no repeated hold at the same voltage. DC power histograms are measured directly, not interpolated. Include a zero derivative center to retain DC power/activity.
- LC width is undefined at DC because the input excursion is zero, even if leakage/noise generates events. Undefined/unmeasured width cells are `NaN`; consult `bundle.width_valid`, `bundle.power_valid`, and the explanatory `bundle.report` list. Finite observation without events is not proof of zero crossing rate.
- `bundle.cancellation_slope_V_s` is a **local circuit-law estimate**, interpolated from DC amplitude points: zero for DAC LC, `-lvl_discharge_V_s` for offset injection, and `-V/tau` just after a held-level refresh for S/H. It is not an empirically established global no-event boundary: noise and retained analog history can move or blur it. FR cancellation is not applicable (`NaN`).
- FR sampling frequency is separate from numerical simulation frequency. Its W describes static quantizer intervals, not input movement between clock ticks. The endpoint-spanning reconstruction convention matches the LC DAC: `LSB=(Vdd-Vss)/(2**bits-1)`, with half-width outer quantizer cells. Additive input noise affects sampled codes, not the static transfer-width definition.
- `max_samples_per_run` caps numerical work; unsupported sweeps are reported rather than silently shortened. Reduce slope range/full scale or increase the cap deliberately for very slow ramps. Check frequency convergence before interpreting fine structure.

One combined bundle is saved under `outputs/characterizations/` as `<adc>_characterization_<signature>.pkl`. It contains both grids and both matrices from the same simulation set. Cache keys include both post-processing grids/resolutions and physical simulation settings. Changing bins currently recomputes one shared simulation set; raw sweep histories are not persisted for arbitrary later rebinning. Old separate caches are left untouched and are not mixed into the new workflow. These bundles remain separate from legacy `model.simulation` caches because conditioning and missing-cell semantics differ. Use `FORCE_RECOMPUTE=True` after implementation changes.

**Leakage correction:** offset-injection `lvl_discharge_V_s` now means volts per second (`rate * elapsed_time`), not volts per simulation step. Recompute affected legacy histories with `force=True`; old cached results do not acquire the corrected physics automatically.

### Inspecting the matrices

```python
from model.matrix_plots import plot_matrices

# For the driver's two native-grid views of the shared characterization:
fig, axes = plot_matrices(results[adc.name]["width"], results[adc.name]["power"], deviation_reference_V=0.2 * adc.dp.lsb_V, dispersion_reference_V=adc.dp.lsb_V)
# plot_matrices(bundle) also accepts an existing combined bundle.
```

The figure contains only W1 and mean P1, with no lower-row panels or click inspector. It uses `figures/format/paper.py`, including the paper heatmap for P1; W1 keeps its custom colors. P1 uses a zero-based power scale, so measured idle-only cells between discrete crossings are not rendered as blank white; missing measurements are gray. Narrow amplitude bins can contain no crossing events even when the ramp fully traverses them: those bands are real phase-dependent event counts, not unmeasured states. No power smoothing or change to crossing-energy accounting is applied. Power cells are rendered without edges and rasterized on vector export to avoid artificial hairline gaps.

W1 colors use the equally weighted mean of supported cell means: **blue = narrower, purple = no mean-width deviation, red = wider**. Increased dispersion blends the color toward white; undefined cells are gray. Purple does not mean zero total distortion. The driver shares ±0.2 LSB hue and 1 LSB dispersion scales across all four converters, making DNL visible without changing any measured PMFs. The dashed line shows the local cancellation estimate. Plotting configuration stays separate from analysis. `compute_D1` remains available separately for future dataset analysis; it pools recording durations, uses interval-midpoint amplitude and `ΔV/Δt`, and reports out-of-domain occupancy without renormalizing it away.
