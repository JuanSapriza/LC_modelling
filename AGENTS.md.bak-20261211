# Repository instructions

## Project objective

Build and evaluate a statistical model for comparing level-crossing (LC) ADCs with one another and with fixed-rate ADCs. The goal is to predict converter metrics from an ADC characterization and the probability mass function (PMF) of its input signal, then assess those predictions against independent time-domain simulations.

The workflow is:

1. Build empirical, time-domain ADC models that represent the converters' physical behavior and non-idealities, such as mismatch, noise, leakage, and finite response times.
2. Characterize each ADC by running controlled, signal-independent stimuli through its empirical model. These simulations build the characterization matrix W and, where required, companion activity and power matrices. This characterization is the reusable ADC description consumed by the statistical model.
3. Compute the input signal's PMF directly from the input data, using amplitude and the derivatives required by the selected model order. Biological recordings are the target inputs; synthetic signals provide controlled checks.
4. Predict metrics by weighting the characterized matrices with that input PMF, marginalizing, and applying the metric's defined normalization. Preserve the distinction between time occupancy and crossing-conditioned statistics; for example, the conditioned LC width workflow uses D1*C1*W1, not just D1*W1.
5. Independently run the same biological or synthetic input through the empirical ADC in the time domain and measure the resulting behavior.
6. Compare the independently obtained statistical predictions and time-domain measurements to evaluate the model and compare ADC designs.

## Statistical/empirical separation

This separation is a scientific requirement and the reason for keeping ADC behavior, statistical prediction, and validation in distinct folders/modules.

- Characterization is the permitted bridge from the empirical ADC model to statistical prediction: it produces a fixed, signal-independent matrix artifact. The fact that characterization uses the empirical simulator does not permit prediction to inspect that simulator afterward.
- Statistical metrics must depend only on the characterization matrices, input-signal PMFs, and explicitly declared nominal parameters required by their definitions (for example, a nominal decoder step).
- Never use empirical ADC internal state or the evaluated signal's simulation results to obtain, fit, correct, or fill in statistical metrics. This includes measured event counts/rates, timestamps, directions, reconstructed waveforms, power traces, or simulation-derived correction factors. Missing characterization support must remain explicit rather than being supplied by validation data.
- Input data may be used to construct the signal PMF; they must not become a waveform-based shortcut around PMF/matrix prediction. Characterization stimuli and grids must remain independent of the validation simulation.
- Keep prediction functions separate from simulation and measurement functions. Statistical metrics must be computable without running or loading the input signal's empirical simulation; calculate them before obtaining validation observations where practical.
- Comparison and presentation code may consume both completed sets of results to report discrepancies, but must never feed measured results back into the predictions.

## Folder and module map

- `adc/`: empirical converter implementations, physical design parameters, non-ideal behavior, native power modeling, and the characterization interface. `adc/definitions/` contains named ADC configurations/factories; `adc/definitions/mock/` contains the `dac.py`, `snh.py`, `offinj.py`, and `fr.py` configurations.
- `model/`: characterization, statistical prediction, simulation adapters, and comparison infrastructure. These responsibilities currently occupy separate modules within this folder:
  - `characterization.py` and `matrices.py`: characterize ADC behavior and represent characterization data; `matrices.py` also constructs input D1 PMFs. `matrix_io.py` loads/caches matrix characterizations.
  - `statistical.py`: legacy PMF-based statistical calculations across model orders. `weighting.py` and `distributions.py`: matrix-only conditioning and distribution metrics for the conditioned workflow.
  - `empirical.py` and `reconstruction.py`: time-domain execution and reconstruction. `conditioned.py`: time-domain measurements and the conditioned comparison container.
  - `simulation.py`: legacy orchestration and numerical settings. `comparison.py`: legacy result comparison. `storage.py` and `conditioned_io.py`: persistence, simulation caching, and exports.
  - `matrix_plots.py` and `conditioned_plots.py`: matrix/comparison presentation.
- `signals/`: loading, conditioning, and generating input `Timeseries` objects. `signals/data/` contains source recordings, including biological signals; these are input data, not disposable caches.
  - `signals/generator.py` owns all synthetic waveform construction, including chirps: sample/segment construction, timing, validation, precision handling, and generator provenance belong here. `signals/loader.py` owns loading and conditioning stored inputs.
  - Experiment scripts select parameters and call generators/loaders. An input-mode branch should simply call the appropriate generator and assign the `signals` dictionary; do not inline waveform construction or add signal-specific handling to later analysis, simulation, or export stages.
- `tools/`: shared time-series containers, numerical utilities, parameter helpers, logging, and process utilities.
- `tests/`: automated checks of characterization, matrix weighting and metrics, time-domain behavior/reconstruction, and comparison formatting.
- `figures/`: paper/analysis figure scripts. `figures/format/` holds shared plotting style, `figures/outputs/` holds figure-specific caches, and `figures/figs/` holds generated figures/PDFs.
- `runs/`: empirical results and reusable simulation caches. Top-level histories belong to the legacy experiment workflow; `runs/characterizations/` stores chirp input/crossing/power records and cell assignments, `runs/reconstruction_observations/` stores time-domain observations, and `runs/conditioned_comparisons/` stores conditioned comparison results.
- `outputs/`: compact characterization matrices under `outputs/characterizations/`, generated comparison reports, numeric exports, PDFs, and some analysis caches; these are derived artifacts rather than source recordings. Keep matrix artifacts when clearing empirical runs.
- Root scripts configure experiments: `run_characterization.py` builds matrix bundles, `run_conditioned_comparison.py` evaluates PMF-weighted predictions against time-domain measurements, `run_reconstruction.py` visualizes reconstructed signals, and `run_experiment.py` / `example_experiment.py` drive the legacy workflow.
- `.git/` is version-control metadata; `__pycache__/` directories contain generated Python bytecode.

## Coding conventions

- Preserve existing code unless a change is necessary for the requested task.
- Do not wrap long Python lines.
- Use #In[]: cells for experiment scripts intended for interactive execution.
- Keep plotting configuration separate from analysis logic.
- Run relevant tests or experiments after modifying code.
- Do not silently change scientific definitions or metrics.
- Prefer simple, explicit implementations over unnecessary abstraction.
- Before large architectural changes, inspect the existing implementation.
- Do not use LaTeX or math markup (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`) in replies or generated reports; the terminal interface displays them as raw source. Write math in plain text with Unicode symbols instead (e.g. `Eb/N0`, `x²`, `√`, `±`, `Σ`, `Δ`, subscripts as `eb_txs` or Unicode where clear).

## Experiment-script style (required)

These rules come from the project owner and apply to every new or refactored script and module.

- Scripts read top to bottom like the pipeline they run. Each `#In[]:` cell is one conceptual step (settings, build signals, run ADC, reduce, solve, save, load, evaluate). No orchestrator mega-function and no `main()`; the top level is the experiment.
- Characterization and evaluation are separate sections. The evaluation section starts by loading the characterization file from disk, so it can only use what the characterization contains, never values still in memory from the characterization section.
- Keep flows scalable: signals, slopes, and levels live in plain lists at the top (`LEVELS_V`, `SLOPES_V_s`); loops over them stay visible at the top level; adding one more slope, level, or signal must not require changes anywhere else.
- Count and store both event directions explicitly (column 0 = UP, column 1 = DOWN) even when only one direction is used yet.
- Plain words everywhere: code names, comments, and printouts. No invented jargon ("frozen", "ablation"). If a concept needs a paragraph to explain, rename it (e.g. one ADC simulated on one signal is a "run", not an "observation").
- Assignments inside a block align their `=`; add a short comment after a variable when the name alone is not enough.
- Import whole modules (`from signals import generator as signal_generator`), not name-by-name lists, so adding a function never touches imports.
- Small functions with a one-line docstring. A function that needs a long docstring is doing too much. No defensive wrappers (`json_safe` and the like): if it crashes, we read the crash.
- Long loops print in-place progress via `utils.timed_progress(stage, total)` with elapsed and remaining time; the stage label says what the loop is doing.
- Scripts print their own numbers. Reports, summary tables, and plots are produced only when the owner asks for them.

## Execution and verification

- Run commands from the repository root; this is a source-tree project, not an installable package. Dependencies: `python -m pip install -r requirements.txt`; source syntax requires Python 3.10+.
- `run_experiment.py` is the working driver; `example_experiment.py` is the full-pipeline example. Running or importing either executes simulations and plotting at top level; reduce resolutions/duration and disable plotting for focused checks instead of running the full baseline by default.
- Focused characterization tests: `MPLBACKEND=Agg python -m unittest discover -s tests -v`. `adc/definitions/test_adc.py` is an ADC factory, not a test suite; no lint/typecheck configuration is present.
- Core syntax check: `python -m compileall -q adc model signals tools run_characterization.py run_experiment.py example_experiment.py tests`. Whole-repo compilation fails on IPython `%` magics in `figures/slope_range.py` and `figures/use_cases.py`; execute those as interactive cells.
- Fast headless ADC smoke check (no saved artifacts; not a statistical-model test):

```sh
MPLBACKEND=Agg python -c "from adc.definitions.test_adc import make_adc; from signals.generator import generate_sine; from model.empirical import run_adc; signal = generate_sine(frequency_Hz=100, sampling_frequency_Hz=100_000, duration_s=0.02); run = run_adc(make_adc(), signal, fs_Hz=100_000, progress=False); assert len(run.eb_txs_s) > 1; print('ADC smoke OK:', len(run.eb_txs_s), 'crossings')"
```

## Model wiring

- `model/simulation.py` owns numerical parameter dataclasses and orchestration; physical ADC settings belong to `DesignParameters` in `adc/adc.py`. ADC definitions expose `make_adc()` and are selected by their path under `adc/definitions/` without `.py` (for example, `rtvcm_adc` or `mock/offinj`); experiment signals are actual `Timeseries` objects, not names.
- Statistical runs need a cached characterization with the exact characterization parameters. Use `run_experiment(..., characterize=True)` to create it (default: `False`). Comparisons need both empirical and statistical results; missing stages are not generated automatically.
- `model_order` selects the deepest calculation: `W` (ADC only), `D0` (amplitude), `D1` (amplitude/derivative), `D2` (second derivative); lower orders are also reported. Derivative and second-derivative bin counts must be even so zero is a bin edge.
- `CharacterizationParameters` deliberately requires signal-independent, linearly spaced slopes; do not substitute a signal-derived/logarithmic grid.
- Shared paper plotting configuration lives in `figures/format/paper.py`; importing it applies Matplotlib defaults.

## Persistence gotchas

- `RunStore(root)` writes histories under `root/runs/`; `root` must also contain `adc/definitions/`. Even a comment edit to a definition changes its source hash and creates a distinct ADC history.
- Cache keys include signal data/time/params and loader/generator provenance, but not model implementation code. Use `force=True` to verify algorithm changes. Empirical entries are keyed only by empirical parameters within each signal entry, so force recomputation after changing metric settings too.
- Load stored signals with `signals.loader.load_signal()` from `signals/data/`; it accepts local `Timeseries` and portable dictionary pickles. `.gitignore` explicitly allows data-directory contents despite ignoring most pickles: input data are not disposable caches.
- Figure scripts have separate caches under `figures/outputs/` and PDFs under `figures/figs/`; orchestration's `force=True` does not invalidate them. Inspect the script's cache signature/version and `FORCE_RECOMPUTE` control.

## Paper-style matrix workflow

- `run_explorations/run_characterization.py` creates four mock ADC bundles via `model/matrices.py`; its guarded execution is safe to import for settings. Bundles live in `outputs/characterizations/`, separate from legacy W caches because interval-duration conditioning and NaN validity semantics differ. Do not feed them into legacy interpolation without an explicit adapter.
- `step_by_step.py` retains empirical chirp records in `runs/characterizations/` and saves compact matrix dictionaries in `outputs/characterizations/`. `FORCE_RUN=True` simulates and rebuilds; `BUILD_MATRICES=True` rebuilds from retained runs; both `False` loads matrices only. The matrix-loading cell starts the independent plotting/evaluation section, which also needs its chosen input under `signals/data/`, but no empirical run files.
- Store uniform bin centers only, never edges. `P` is 2D average power, not a power histogram. `report` is explanatory text; DC width is undefined for LC even if events occur. Cancellation is an explicitly labeled local circuit-law estimate, not proof of an exact no-crossing boundary.
- Offset-injection discharge now uses `lvl_discharge_V_s * dt_s`. Recompute old affected histories; their cache keys do not encode this implementation change.
- Power is explicitly behavioral: the three mock LC definitions share a linear idle-power law through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW), extrapolated beyond the endpoints, plus 100 pJ per crossing. Mock FR has constant 2 µW power and no conversion-energy increment. Mock physical parameters are not calibrated Table II results.
