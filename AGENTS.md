# Repository instructions

- Preserve existing code unless a change is necessary for the requested task.
- Do not wrap long Python lines.
- Use #In[]: cells for experiment scripts intended for interactive execution.
- Keep plotting configuration separate from analysis logic.
- Run relevant tests or experiments after modifying code.
- Do not silently change scientific definitions or metrics.
- Prefer simple, explicit implementations over unnecessary abstraction.
- Before large architectural changes, inspect the existing implementation.

## Execution and verification

- Run commands from the repository root; this is a source-tree project, not an installable package. Dependencies: `python -m pip install -r requirements.txt`; source syntax requires Python 3.10+.
- `run_experiment.py` is the working driver; `example_experiment.py` is the full-pipeline example. Running or importing either executes simulations and plotting at top level; reduce resolutions/duration and disable plotting for focused checks instead of running the full baseline by default.
- No automated test suite or lint/typecheck configuration is present. `adc/definitions/test_adc.py` is an ADC factory, not a test suite.
- Core syntax check: `python -m compileall -q adc model signals tools run_experiment.py example_experiment.py`. Whole-repo compilation fails on IPython `%` magics in `figures/slope_range.py` and `figures/use_cases.py`; execute those as interactive cells.
- Fast headless ADC smoke check (no saved artifacts; not a statistical-model test):

```sh
MPLBACKEND=Agg python -c "from adc.definitions.test_adc import make_adc; from signals.generator import generate_sine; from model.empirical import run_adc; signal = generate_sine(frequency_Hz=100, sampling_frequency_Hz=100_000, duration_s=0.02); run = run_adc(make_adc(), signal, fs_Hz=100_000, progress=False); assert len(run.eb_txs_s) > 1; print('ADC smoke OK:', len(run.eb_txs_s), 'crossings')"
```

## Model wiring

- `model/simulation.py` owns numerical parameter dataclasses and orchestration; physical ADC settings belong to `DesignParameters` in `adc/adc.py`. ADC definitions expose `make_adc()` and are selected by filename stem; experiment signals are actual `Timeseries` objects, not names.
- Statistical runs need a cached characterization with the exact characterization parameters. Use `run_experiment(..., characterize=True)` to create it (default: `False`). Comparisons need both empirical and statistical results; missing stages are not generated automatically.
- `model_order` selects the deepest calculation: `W` (ADC only), `D0` (amplitude), `D1` (amplitude/derivative), `D2` (second derivative); lower orders are also reported. Derivative and second-derivative bin counts must be even so zero is a bin edge.
- `CharacterizationParameters` deliberately requires signal-independent, linearly spaced slopes; do not substitute a signal-derived/logarithmic grid.
- Shared paper plotting configuration lives in `figures/format/paper.py`; importing it applies Matplotlib defaults.

## Persistence gotchas

- `RunStore(root)` writes histories under `root/runs/`; `root` must also contain `adc/definitions/`. Even a comment edit to a definition changes its source hash and creates a distinct ADC history.
- Cache keys include signal data/time/params and loader/generator provenance, but not model implementation code. Use `force=True` to verify algorithm changes. Empirical entries are keyed only by empirical parameters within each signal entry, so force recomputation after changing metric settings too.
- Load stored signals with `signals.loader.load_signal()` from `signals/data/`; it accepts local `Timeseries` and portable dictionary pickles. `.gitignore` explicitly allows data-directory contents despite ignoring most pickles: input data are not disposable caches.
- Figure scripts have separate caches under `figures/outputs/` and PDFs under `figures/figs/`; orchestration's `force=True` does not invalidate them. Inspect the script's cache signature/version and `FORCE_RECOMPUTE` control.
