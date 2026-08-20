# `scripts/postrun/` — the standard read-out

Everything you run **after a run finishes**. One command, one figure per question, no decisions
to make about where things go.

```bash
xa; python scripts/postrun/run_all.py --dir measurements/epoch_sweep/<tag>
```

Or locally, once the dump is synced down:

```bash
.venv/bin/python scripts/postrun/run_all.py \
    --dir ~/Documents/xfel-measurements/epoch_sweep/<tag>
```

## How this differs from `scripts/readers/`

`readers/` is the library: one script per figure, each usable on its own, and most of it is
inherited from the continual-learning project and reads paths this repo never produces.

`postrun/` is the batch: the four readers that actually apply to a static run, driven together,
with the output location decided by convention rather than by whoever typed the command.

## What you get

| file | the question it answers |
|---|---|
| `loss_curves.png` | Does it overfit, and at which epoch? |
| `loss_curves_zoom.png` | Same, early epochs, where the minimum usually is |
| `diagnostics.png` | *How* is it wrong? Residual structure, error over time, calibration |
| `epoch_sweep.png` | Is it better than a matched-freshness baseline? |
| `<cell>_agreement_parity.png` | Predicted vs measured |
| `<cell>_agreement_timeseries.png` | Truth and prediction over time |

## Where the figures go

Derived from the dump path, never from the working directory:

```
.../xfel-measurements/<family>/<tag>   ->   .../xfel-plots/<family>/<tag>
.../measurements/<family>/<tag>        ->   .../plots/<family>/<tag>        (cluster layout)
anything else                          ->   <dump>/plots/
```

Override with `--out`. The convention exists because figures written next to raw values get
mistaken for raw values, and figures written to `$PWD` get lost.

## Flags

| flag | effect |
|---|---|
| `--out DIR` | write somewhere other than the derived plot directory |
| `--only STEM` | run one reader, e.g. `--only plot_diagnostics` |
| `--quiet` | figures only, suppress the readers' tables |

## What it will not do

- **No compute.** Every figure is a pure function of the dump, so re-running is free and is how
  you pick up a reader fix without touching the cluster.
- **No mutation.** It reads the dump and writes elsewhere.
- **No crashing on a partial dump.** A reader whose input is missing is skipped with a reason
  printed, so a 20-epoch smoke test and a 10,000-epoch run both work.
- **No PDF.** `plot_epoch_sweep` defaults to PDF on its own because it was written for a report;
  here it is one figure among six and opens like the rest.

## The probes are separate on purpose

`scripts/probes/probe_split_shift.py` and `probe_permutation_importance.py` answer *why* a run
came out the way it did, but they read the **corpus and the checkpoint**, not the dump. They only
run on S3DF, they cost real minutes, and you run them when a result needs explaining rather than
after every job. See their own docstrings.
