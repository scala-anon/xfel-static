# mode-aware-fel-surrogate

A mode-aware, metadata-augmented continual-learning surrogate for LCLS FEL pulse-energy
prediction.

The machine drifts over months and runs in different operating modes (SASE, XLEAP, self-seeding),
so a surrogate trained once and frozen goes stale. This pipeline conditions the surrogate on
operating mode and retrains it online as the machine drifts, then measures whether a mode-aware
model beats a mode-blind one and a frozen baseline without forgetting the modes it already knew.

The comparison is built in. `xfel continual` runs three update policies on identical
warm-started weights (frozen, mode-blind, mode-aware) and reports a cross-cell forgetting matrix.
`xfel ablation` isolates capacity: per-mode heads versus one pooled head with mode as a feature.

## The pipeline

The source tree is organized as ML **pillars**. Each pillar owns its interface (in
`core.contracts`) and its concrete implementations, so the directory layout reads as the pipeline
itself:

```
core -> ingest -> preprocess -> model -> train -> evaluate
```

| Pillar | Package | What it does |
|--------|---------|--------------|
| core | `xfel.core` | the pillar interfaces (`contracts`), Pydantic config + packaged recipes, `paths`, `beamlines` domain data |
| ingest | `xfel.ingest` | the `Collector`: `snapshots/` (MEME PV pull) and `archiver.py` (S3DF `.pkl` load) |
| preprocess | `xfel.preprocess` | the `Preprocessor` + `Labeler`: `label/` (calendar weak-labels + `taper/` XLEAP detection), physics filter, feature sets, time-based split (no leakage), `prepare_cells` |
| model | `xfel.model` | the `ModelBuilder`: `MultiTaskFELNet` (shared trunk + per-cell heads), `FelModelBuilder`, `FeatureAligner` |
| train | `xfel.train` | the `Trainer`: `trainer` (loop), `retrain` (single-model driver), `continual/` (drift-gated CL with EWC), `ablation/` (capacity experiment) |
| evaluate | `xfel.evaluate` | the `Evaluator` + `Tracker`: per-mode metrics and the forgetting matrix, plots, MLflow `tracker`, `fusion`, `census/` data audit |

`cli.py` (lazy-dispatch entry point) and `doctor.py` (preflight) sit at the top level. Each
adapted module carries a `# provenance:` note back to its original source.

## The model

`MultiTaskFELNet` is a shared trunk feeding one Softplus output head per operating cell, where a
cell is a (mode, line, machine) triple. Mode is the conditioning: it partitions the data and
routes to a head, it is never an output. A data-rich cell's head can be trained first, the trunk
frozen, then a data-poor cell's head fine-tuned on the shared representation.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"        # everything, incl. torch/pandas/river + pytest
# or minimal: pip install -e .  (config/label/census core, pure-python, no science stack)
```

Extras: `[data]` (pandas/numpy/scipy), `[model]` (torch), `[cl]` (river), `[viz]` (matplotlib),
`[tracking]` (mlflow-skinny, lazy), `[archiver]` (meme is site-installed at S3DF, never pinned).

**Import contract:** `core.config`, `core.beamlines`, `core.paths`, `preprocess.label`
(calendar), `evaluate.census.common`, and `evaluate.census.calendar_census` import with **zero**
scientific deps, proven by `tests/test_no_coupling.py` + `tests/test_contract.py`, so a light
command (`xfel config`/`census`/`label`) never drags in the heavy stack.

## CLI

```bash
xfel doctor    [recipe] [--env E]           # preflight: cuda + data paths + calendar
xfel train     [recipe] [--env E] [--kfold] # train+eval one cell (recipe = zero flags)
xfel run       <recipe> [--env E]           # run the recipe's whole stage list
xfel continual [recipe] [--env E]           # mode-aware CL: frozen/blind/aware + forgetting
xfel ablation  [recipe] [--env E]           # capacity ablation: per-cell heads vs mode-as-feature
xfel config    [cfg.yaml] [--set k=v ...]   # print the resolved config
xfel census    [--no-write]                 # Tier A scheduled-shift census (mode x line x NC/SC)
xfel census-archiver [...]                  # Tier B delivered-row census (cluster only)
xfel label     [...]                        # (re)generate classified calendar CSVs
xfel collect   [...]                        # fetch PV snapshots via MEME
```

### Recipes

A *recipe* is a self-contained YAML in the packaged config tree
(`src/xfel/core/config/presets/recipes/*.yaml`) bundling the cell, stages, and any overrides, so
a whole run is one word:

```bash
xfel train sase-hxr --env s3df            # SASE/HXR anchor on the S3DF corpus, no other flags
xfel doctor sase-hxr --env s3df           # check cuda + data + calendar before the long run
xfel run sase-hxr --env s3df              # doctor -> train, gated (a failed preflight aborts)
xfel continual continual-sxr --env s3df   # 3-regime CL comparison + forgetting matrix
xfel train sase-hxr --kfold               # forward-chaining time k-fold error (mean +/- std)
```

Precedence (low to high): `default.yaml` < `env/<env>.yaml` < recipe body < `--set`. The env
profile (`--env s3df` or `$XFEL_ENV`) is the one place S3DF absolute paths live, so nobody types
`/sdf/data/...`. `xfel doctor` lists what a recipe is missing. The SXR archiver pull tooling lives
in `scripts/` (`pull_sxr_feat.py`, `pull_sxr_campaign.py`); data lives in an external
`data_samples/` tree (not packaged), resolved from `$XFEL_DATA_ROOT` or an upward search from CWD.

## Test

```bash
pytest -q            # full suite: unit per pillar + recipe/doctor/kfold/taper/continual/ablation
                     # + tracking/fusion + collaborators/golden + smoke + no-coupling
ruff check src tests
```

Notable gates: the calendar classifier is regression-tested against the clean HXR ground truth
(every special mode exact); `test_smoke.py` wires all stages end-to-end on synthetic data;
`test_no_coupling.py` enforces the import contract; and the golden test pins the continual and
ablation RMSEs bit-for-bit, so a numerics change has to be a deliberate, documented re-baseline.
