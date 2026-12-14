# Repository instructions

## Project objective

Build and evaluate a statistical model for comparing level-crossing (LC) ADCs with each other and with fixed-rate ADCs: predict converter metrics from an ADC characterization plus the input signal's PMF, then assess the predictions against independent time-domain simulations.

Workflow: (1) build empirical time-domain ADC models covering non-idealities (mismatch, noise, leakage, finite response times); (2) characterize each ADC with controlled, signal-independent stimuli into the reusable matrix W (plus companion activity/power matrices where required); (3) compute the input PMF directly from the input data, with the derivatives required by the model order (biological recordings are the target inputs; synthetic signals are controlled checks); (4) predict metrics by weighting the characterized matrices with the PMF, marginalizing, and applying the metric's normalization — keep time-occupancy and crossing-conditioned statistics distinct (conditioned LC width uses D1*C1*W1, not D1*W1); (5) independently run the same input through the empirical ADC in the time domain; (6) compare the independent predictions and measurements to evaluate the model and compare designs.

## Statistical/empirical separation (scientific requirement)

This separation is why ADC behavior, statistical prediction, and validation live in distinct folders/modules.

- Characterization is the only permitted bridge from the empirical model to statistical prediction: it produces a fixed, signal-independent matrix artifact. Prediction may never inspect the simulator afterward.
- Statistical metrics depend only on characterization matrices, input-signal PMFs, and explicitly declared nominal parameters (e.g. a nominal decoder step). Never use empirical ADC internal state or the evaluated signal's simulation results (event counts/rates, timestamps, directions, reconstructed waveforms, power traces, correction factors) to obtain, fit, correct, or fill in statistical metrics. Missing characterization support stays explicit rather than being supplied by validation data.
- Input data may build the signal PMF; they must not become a waveform-based shortcut around PMF/matrix prediction. Characterization stimuli and grids stay independent of the validation simulation.
- Keep prediction functions separate from simulation and measurement functions; compute statistical metrics before obtaining validation observations where practical. Comparison/presentation code may consume both completed result sets to report discrepancies, but never feeds measured results back into predictions.

## Folder map

- `adc/`: empirical converters, physical design parameters, non-ideal behavior, native power modeling, characterization interface. Named definitions/factories under `adc/definitions/` (`mock/`: `dac.py`, `snh.py`, `offinj.py`, `fr.py`).
- `model/`: `characterization.py`, `matrices.py`, `matrix_io.py` (characterization and input D1 PMFs); `statistical.py` (legacy PMF-based statistics), `weighting.py`/`distributions.py` (matrix-only conditioned metrics); `empirical.py`, `reconstruction.py`, `conditioned.py` (time domain and conditioned comparison); `simulation.py`, `comparison.py` (legacy orchestration), `storage.py`, `conditioned_io.py` (persistence/caching); `matrix_plots.py`, `conditioned_plots.py` (presentation).
- `signals/`: input `Timeseries` loading/conditioning/generation. `signals/generator.py` owns all synthetic waveform construction (including chirps); `signals/loader.py` owns loading/conditioning stored inputs; `signals/data/` holds source recordings (input data, not disposable caches). Experiment scripts only select parameters and call generators/loaders — no inlined waveform construction or signal-specific handling in later stages.
- `tools/`: shared containers, numerical utilities, parameter helpers, logging, process utilities. `tests/`: automated checks. `figures/`: paper figures (`format/` shared style, `outputs/` caches, `figs/` generated PDFs).
- `runs/`: empirical results and simulation caches (top-level histories = legacy workflow; `characterizations/` chirp input/crossing/power records; `reconstruction_observations/` time-domain observations; `conditioned_comparisons/` conditioned results). `results/<ADC_NAME>/`: per-ADC characterization, inputs/D1, and time-domain runs from `step_by_step.py`. `outputs/`: compact matrices under `characterizations/`, reports, exports, analysis caches (derived artifacts — keep matrix artifacts when clearing empirical runs).
- Root drivers: `run_characterization.py` (matrix bundles), `run_conditioned_comparison.py` (PMF-weighted predictions vs time-domain measurements), `run_reconstruction.py`, `run_experiment.py` / `example_experiment.py` (legacy workflow).

## Coding conventions

- Preserve existing code unless the task requires a change; no unrelated cleanup or refactoring. Do not wrap long Python lines. Use `#In[]:` cells for experiment scripts. Keep plotting configuration separate from analysis logic. Run relevant tests or experiments after modifying code. Never silently change scientific definitions or metrics. Prefer simple, explicit implementations; inspect the existing implementation before large architectural changes.
- No LaTeX/math markup in replies or generated reports (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`) — the terminal displays raw source. Write math in plain text with Unicode symbols (`Eb/N0`, `x²`, `√`, `±`, `Σ`, `Δ`, subscripts like `eb_txs`).

## Experiment-script style (required)

- Scripts read top to bottom like the pipeline they run; each `#In[]:` cell is one conceptual step (settings, build signals, run ADC, reduce, solve, save, load, evaluate). No orchestrator mega-function and no `main()`.
- Characterization and evaluation are separate sections; evaluation starts by loading the characterization file from disk, so it can only use what the characterization contains, never in-memory values.
- Scalable flows: signals, slopes, and levels live in plain lists at the top (`LEVELS_V`, `SLOPES_V_s`) with visible top-level loops; adding one more slope/level/signal must not require changes anywhere else. Count and store both event directions explicitly (column 0 = UP, column 1 = DOWN) even when only one is used.
- Plain words everywhere (code names, comments, printouts); no invented jargon ("frozen", "ablation"); one ADC simulated on one signal is a "run", not an "observation". Align `=` inside blocks; add short comments when a name alone is not enough. Import whole modules, not name-by-name lists. Small functions with one-line docstrings; no defensive wrappers — if it crashes, we read the crash. Long loops print in-place progress via `utils.timed_progress(stage, total)`.
- Scripts print their own numbers; reports, summary tables, and plots are produced only when the owner asks.

## Execution and verification

- Run commands from the repository root; source-tree project, not installable. Python 3.10+; deps via `python -m pip install -r requirements.txt`.
- `run_experiment.py` is the working driver; `example_experiment.py` is the full-pipeline example. Both execute simulations and plotting at top level — reduce resolutions/duration and disable plotting for focused checks instead of running the full baseline by default.
- Focused tests: `MPLBACKEND=Agg python -m unittest discover -s tests -v`. `adc/definitions/test_adc.py` is an ADC factory, not a test suite. No lint/typecheck config. Syntax check: `python -m compileall -q adc model signals tools run_characterization.py run_experiment.py example_experiment.py tests`; whole-repo compilation fails on IPython `%` magics in `figures/slope_range.py` and `figures/use_cases.py` — execute those as interactive cells.
- Fast headless ADC smoke check (no saved artifacts; not a statistical-model test):

```sh
MPLBACKEND=Agg python -c "from adc.definitions.test_adc import make_adc; from signals.generator import generate_sine; from model.empirical import run_adc; signal = generate_sine(frequency_Hz=100, sampling_frequency_Hz=100_000, duration_s=0.02); run = run_adc(make_adc(), signal, fs_Hz=100_000, progress=False); assert len(run.eb_txs_s) > 1; print('ADC smoke OK:', len(run.eb_txs_s), 'crossings')"
```

## Model wiring

- `model/simulation.py` owns numerical parameter dataclasses and orchestration; physical ADC settings belong to `DesignParameters` in `adc/adc.py`. ADC definitions expose `make_adc()` and are selected by path under `adc/definitions/` without `.py` (e.g. `rtvcm_adc`, `mock/offinj`); experiment signals are actual `Timeseries` objects, not names.
- Statistical runs need a cached characterization with the exact characterization parameters: create with `run_experiment(..., characterize=True)` (default `False`). Comparisons need both empirical and statistical results; missing stages are not generated automatically.
- `model_order` selects the deepest calculation: `W` (ADC only), `D0` (amplitude), `D1` (amplitude/derivative), `D2` (second derivative); lower orders are also reported. Derivative and second-derivative bin counts must be even so zero is a bin edge. `CharacterizationParameters` deliberately requires signal-independent, linearly spaced slopes — do not substitute a signal-derived/logarithmic grid.
- Shared paper plotting configuration lives in `figures/format/paper.py`; importing it applies Matplotlib defaults.

## Persistence gotchas

- `RunStore(root)` writes histories under `root/runs/`; `root` must also contain `adc/definitions/`. Even a comment edit to a definition changes its source hash and creates a distinct ADC history.
- Cache keys include signal data/time/params and loader/generator provenance, but not model implementation code — use `force=True` to verify algorithm changes. Empirical entries are keyed only by empirical parameters, so force recomputation after changing metric settings too.
- Load stored signals with `signals.loader.load_signal()` from `signals/data/` (local `Timeseries` and portable dictionary pickles). `.gitignore` explicitly allows data-directory contents: input data are not disposable caches.
- Figure scripts have separate caches under `figures/outputs/` and PDFs under `figures/figs/`; orchestration's `force=True` does not invalidate them — inspect the script's cache signature/version and `FORCE_RECOMPUTE` control.

## Paper-style matrix workflow

- `run_explorations/run_characterization.py` creates four mock ADC bundles via `model/matrices.py` in `outputs/characterizations/` (its guarded execution is safe to import for settings). Separate from legacy W caches: interval-duration conditioning and NaN validity semantics differ; no legacy interpolation without an explicit adapter.
- `step_by_step.py` stores everything for one ADC under `results/<ADC_NAME>/`: `characterization_runs.pkl` (chirp, crossings, per-run power totals per fine cell; no per-step arrays), `characterization.pkl` (matrices), and per signal `<signal>/input.pkl` (conditioned input + D1) and `<signal>/time_domain_seed<seed>.pkl` (crossings + windowed power). Each stage runs only when its file is missing, its settings ID changed, or a `FORCE_*` flag is set; later cells load whatever they need from disk. Changing characterization bins requires `FORCE_CHARACTERIZATION_RUNS=True` (power totals fix the fine grid).
- Time-domain power is the ADC's own moving mean over a fixed `power_window_s` (`LC_ADC.run(..., power_window_s=...)`), sampled once per window with exact window energies; the window must not depend on the ADC's crossings. `PowerTrace` integrates the averages online (no per-step power stored); `adc.power.average_on_grid` is the offline reference it must match. Only characterization runs may use `power_edges_s` (the chirp's input-cell segments) to fill the power matrix while simulating; comparison runs never do, even on the chirp. Chirp runs (`chirp_characterization.simulate_chirp_run`) each build a fresh ADC with an explicit seed and run in a `fork` process pool (`CHARACTERIZATION_WORKERS`); chirp seeds follow `adc.adc.next_noise_seed`, the same sequence as `reset(new_noise_seed=True)`. Comparison runs (`model/time_domain.run_signal`) run one after another, all with `TEST_NOISE_SEED`.
- Store uniform bin centers only, never edges. `P` is 2D average power, not a power histogram. `report` is explanatory text; DC width is undefined for LC even if events occur. Cancellation is an explicitly labeled local circuit-law estimate, not proof of an exact no-crossing boundary.
- Offset-injection discharge now uses `lvl_discharge_V_s * dt_s`; recompute old affected histories (their cache keys do not encode this implementation change).
- Power is explicitly behavioral: the three mock LC definitions share a linear idle-power law through (0.1 V, 1.55 µW) and (0.9 V, 1.25 µW), extrapolated beyond the endpoints, plus 100 pJ per crossing. Mock FR has constant 2 µW power and no conversion-energy increment. Mock physical parameters are not calibrated Table II results.

## Context and session economy

- Keep tool calls targeted: grep for symbols before opening files, read specific line ranges instead of whole files, and keep command output small (filters, `head`, counts). Never dump large files, logs, or datasets into the conversation.
- For long-running simulations, prefer background execution or write results to files and report summaries instead of streaming full output.
- When a task is complete, close it out briefly and suggest the user start a fresh session for the next task rather than continuing a very long session — context re-reads dominate token usage.
