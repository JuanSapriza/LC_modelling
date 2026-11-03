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

- `gsr.pkl` contains two sample arrays without timing metadata. The script selects the first array and uses an **assumed 200 Hz source rate**, supplied by the user; edit `GSR_SOURCE_FREQUENCY_HZ` if corrected provenance becomes available. `load_signal(..., source_sampling_frequency_Hz=..., source_array_index=...)` supports this legacy format without modifying the stored data or guessing timestamps.
- Biological extracts are independently scaled to the configured voltage range (default 0.15–0.85 V). “Raw ADC input” means this conditioned input, not the unscaled recording. No additional smoothing/filtering is performed; numerical upsampling uses linear interpolation. The same input is used for every ADC.
- LC reconstruction accumulates emitted UP/DOWN events using nominal LSB steps, including direction reversals; S/H uses its nominal comparator level distance. FR reconstructs nominal voltages from sampled codes. The script does not plot internal analog held levels, infer crossing voltages from the raw signal, fit gain/offset, or compensate latency. A short initial DC hold settles reset transients; the LC decoder is initialized once to the quantized first input. Drift, leakage, missed events, and overload remain visible, including excursions outside the input voltage range.
- `PLOT_AFTER_EACH_ADC=True` previews the completed rows before starting the next ADC. Close the graphical plot to continue or interrupt to stop; inline/headless backends cannot provide a blocking graphical pause. Set `PLOT_AFTER_EACH_ADC=False` for only the final grid, or `PLOT_RESULTS=False` for headless execution.
- `PROGRESS=True` updates one terminal line during each simulation: ADC/signal names, overall and per-ADC percentages, active-signal percentage, completed/total steps, and simulated time (including the initial hold). Updates are throttled to roughly 1% of the active simulation. Each ADC ends with one summary line, before plotting. `PROGRESS=False` keeps only those summaries. Overall progress weights signals by simulated duration within each ADC.
- The grid is saved to `figures/figs/adc_signal_reconstructions.pdf`; with intermediate previews, each completed row updates the PDF before displaying it. `run_reconstructions()` returns the inputs and lightweight reconstructed `Timeseries` objects, not large ADC circuit histories. Long extracts are bounded by `MAX_SAMPLES_PER_RUN`.

## Matrix characterization (D1, W1, P1)

```sh
python run_characterization.py
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

`run_characterization.py` has editable `#In[]:` cells for uniform amplitude/derivative centers, full-scale endpoints, DC amplitudes, numerical frequency, repetitions, and plotting. It creates four **mock** converters: DAC LC, offset-injection LC, S/H LC, and a fixed-rate reference. Their parameters are illustrative, not matched/calibrated Table II results. The driver plots W1 and P1 only; D1 is not computed or plotted.

The driver runs width and power characterization separately. Set their amplitude centers independently with `AMPLITUDE_BINS_V` and `POWER_AMPLITUDE_BINS_V`; neither is derived from the other's length or range. Both use the same `DERIVATIVE_BINS_V_S` ramp slopes. The current defaults give W1 a 128×128 amplitude/derivative grid (plus 127 width-histogram bins), and P1 a 13×128 grid. Power is measured directly on its own amplitude grid, not downsampled from W1 or interpolated for plotting. Both amplitude arrays must contain at least two uniformly spaced centers. `run_characterizations()` returns `results[adc_name]["width"]` and `results[adc_name]["power"]`, each a separate `CharacterizationBundle`.

With `PLOT_RESULTS=True`, each ADC is saved and plotted before the next ADC starts. On an interactive graphical Matplotlib backend, the driver pauses at `plt.show(block=True)`: close the figure to continue, or interrupt the run to stop and edit settings. Completed caches remain available. Inline notebook and headless backends do not provide this blocking graphical pause. Set `ADC_FACTORIES=[make_dac]` to iterate on just the DAC ADC.

The DAC mock uses a 40 µs comparator time constant and 20 µs loop delay to track signed ramps through ±200 V/s. The 250 kHz numerical frequency resolves the shortest delay with five timesteps. The FR mock has about 0.2 LSB peak static quantizer DNL, comparable to the DAC's 0.2 LSB peak step DNL; its DAC mismatch setting is 0.4 LSB because midpoint thresholds average adjacent DAC steps. These are different interval definitions, not identical transfer functions.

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

- `adc.characterize_widths(...)` and `adc.characterize_power(...)` run only the requested characterization. `adc.characterize(...)` shares sweeps for both matrices.
- Stored axes are uniform bin centers, with at least two centers per axis; edges are derived, never persisted. Explicit `width_bins_V` or automatic `width_bins_n` controls width resolution. DC stimulus amplitudes and idle-power interpolation knots need not be uniformly spaced.
- `bundle.W` has shape `(V, V', w)` and is **interval-duration weighted**, not an event-count histogram. Intervals contribute to amplitude bins by their overlap. Repeated runs use independent, reproducible noise seeds without changing the physical DAC mismatch realization.
- `bundle.P` has shape `(V, V')`: **average power only**, with `P_idle(V)` plus energy per actual crossing (LC), and `Ed=0`. FR uses the clock-phase average `E_conversion * f_sample` so a short cell dwell does not invent a slope dependency from clock phase. Set `PowerParameters.idle_amplitudes_V`, `idle_power_W`, and the crossing/conversion energies; the mock factories demonstrate this. These are behavioral power estimates, not measured supply currents.
- Each DC hold attempts at least two post-initialization events, subject to `dc_max_duration_s`. A non-leaking LC model can time out without any crossings. DC power is still measured and linearly interpolated onto amplitude centers; no extrapolation or interpolation across failed measurements is performed. Include a zero derivative center to retain DC power in P1. No separate decay dataset is stored.
- LC width is undefined at DC because the input excursion is zero, even if leakage/noise generates events. Undefined/unmeasured width cells are `NaN`; consult `bundle.width_valid`, `bundle.power_valid`, and the explanatory `bundle.report` list. Finite observation without events is not proof of zero crossing rate.
- `bundle.cancellation_slope_V_s` is a **local circuit-law estimate**, interpolated from DC amplitude points: zero for DAC LC, `-lvl_discharge_V_s` for offset injection, and `-V/tau` just after a held-level refresh for S/H. It is not an empirically established global no-event boundary: noise and retained analog history can move or blur it. FR cancellation is not applicable (`NaN`).
- FR sampling frequency is separate from numerical simulation frequency. Its W describes static quantizer intervals, not input movement between clock ticks. The endpoint-spanning reconstruction convention matches the LC DAC: `LSB=(Vdd-Vss)/(2**bits-1)`, with half-width outer quantizer cells. Additive input noise affects sampled codes, not the static transfer-width definition.
- `max_samples_per_run` caps numerical work; unsupported sweeps are reported rather than silently shortened. Reduce slope range/full scale or increase the cap deliberately for very slow ramps. Check frequency convergence before interpreting fine structure.

Bundles are saved under `runs/characterizations/` as `<adc>_width_<signature>.pkl` and `<adc>_power_<signature>.pkl`, and loaded with `model.matrices.CharacterizationBundle.load(path)`. Width and power caches are independent: changing width-histogram resolution does not invalidate power, and power parameters do not invalidate width. Old combined bundles are left untouched. These versioned bundles deliberately remain separate from the legacy `model.simulation` caches: their W conditioning and missing-cell semantics differ. Use `FORCE_RECOMPUTE=True` in the driver after implementation changes; settings changes select a different cache file.

**Leakage correction:** offset-injection `lvl_discharge_V_s` now means volts per second (`rate * elapsed_time`), not volts per simulation step. Recompute affected legacy histories with `force=True`; old cached results do not acquire the corrected physics automatically.

### Inspecting the matrices

```python
from model.matrix_plots import plot_matrices

# For the driver's separate bundles:
fig, axes = plot_matrices(results[adc.name]["width"], results[adc.name]["power"], deviation_reference_V=0.2 * adc.dp.lsb_V, dispersion_reference_V=adc.dp.lsb_V)
# plot_matrices(bundle) also accepts an existing combined bundle.
```

The figure contains only W1 and mean P1, with no lower-row panels or click inspector. It uses `figures/format/paper.py`, including the paper heatmap for P1; W1 keeps its custom colors. P1 uses a zero-based power scale, so measured idle-only cells between discrete crossings are not rendered as blank white; missing measurements are gray. Narrow amplitude bins can contain no crossing events even when the ramp fully traverses them: those bands are real phase-dependent event counts, not unmeasured states. No power smoothing or change to crossing-energy accounting is applied. Power cells are rendered without edges and rasterized on vector export to avoid artificial hairline gaps.

W1 colors use the equally weighted mean of supported cell means: **blue = narrower, purple = no mean-width deviation, red = wider**. Increased dispersion blends the color toward white; undefined cells are gray. Purple does not mean zero total distortion. The driver shares ±0.2 LSB hue and 1 LSB dispersion scales across all four converters, making DNL visible without changing any measured PMFs. The dashed line shows the local cancellation estimate. Plotting configuration stays separate from analysis. `compute_D1` remains available separately for future dataset analysis; it pools recording durations, uses interval-midpoint amplitude and `ΔV/Δt`, and reports out-of-domain occupancy without renormalizing it away.
