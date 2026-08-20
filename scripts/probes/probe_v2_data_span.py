#!/usr/bin/env python
"""Probe: does the FULL 2022-02..2026-06 v2 corpus reach TRAINING, or only 2025?

Read-only diagnostic for the "where did all our data go?" concern (2026-07-29): the continual
regime plots only showed 2025 even though the corpus spans 19 months. This script reproduces
the EXACT continual data pipeline -- ``load_and_label`` -> ``prepare_cells`` -> the
warmup/stream split -- and prints, per stage and per cell, the timestamp span and a per-year
row histogram. No model, no training, no writes: it just tells you which calendar years land
in the labeled frame, the per-cell train block, the warm-start head, the streamed remainder,
and the holdout.

The regime PNGs render only ``eval_index`` (the per-cell holdout = the last ``test_fraction``
by time), so "plots show only 2025" is EXPECTED if the corpus row mass is 2025-heavy. This
probe distinguishes that benign case (train block DOES span 2022+) from a real bug (2022-2024
silently dropped before training).

The recipe DEFAULT is sub=1 with no cache dir; the actual run sets sub=5 +
``pickle_output_dir=$XFEL_HOME/cache`` via ``--set`` in the sbatch. This probe replays those
same overrides by default so it READS the committed sub5 cache in seconds instead of doing a
full-res 12.5 M-row read (which OOM-kills a login node). Override with repeated ``--set k=v``.

Run on S3DF with the xfel env (reads the committed sub5 cache in seconds):
    xa ; python scripts/probes/probe_v2_data_span.py                 # continual-sxr-v2 / s3df, sub=5
    xa ; python scripts/probes/probe_v2_data_span.py --recipe continual-sxr --env s3df   # v1 corpus
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.core.modes import MODE_COL
from xfel.evaluate.census.common import calendar_csv_for
from xfel.preprocess.prepare import prepare_cells
from xfel.train.loading import load_and_label


def _year_hist(index: pd.DatetimeIndex) -> str:
    """`2022:N  2023:N ...` row counts by calendar year (empty years omitted)."""
    if len(index) == 0:
        return "(empty)"
    counts = pd.Series(1, index=index).groupby(index.year).size()
    return "  ".join(f"{int(y)}:{int(n):,}" for y, n in counts.items())


def _span(index: pd.DatetimeIndex) -> str:
    if len(index) == 0:
        return "(empty)"
    return f"{index.min()}  ->  {index.max()}  ({len(index):,} rows)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="k=v",
        help="extra config override (repeatable); appended after the cache-hit defaults",
    )
    ap.add_argument(
        "--warmup-fraction",
        type=float,
        default=None,
        help="override lcl.warmup_fraction for the warmup/stream cut report",
    )
    args = ap.parse_args()

    # Replay the sbatch's cache-hitting overrides so we read the sub5 cache, not the full corpus.
    data_root = os.environ.get("XFEL_DATA_ROOT", "")
    cache_dir = os.path.join(os.environ.get("XFEL_HOME", ""), "cache")
    overrides = [
        f"data.pickle_dir={data_root}",
        "data.subsample_step=5",
        "data.save_pickle=true",
        f"data.pickle_output_dir={cache_dir}",
        *args.overrides,
    ]
    meta, cfg = load_recipe(args.recipe, env=args.env, overrides=overrides)
    cells = tuple(Cell.from_key(k) for k in meta.all_cells)
    line = cells[0].line
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, line))

    print(f"=== recipe={args.recipe} env={args.env} line={line} ===")
    print(
        f"pickle_dir={cfg.data.pickle_dir}  pattern={cfg.data.pickle_pattern}  "
        f"sub={cfg.data.subsample_step}  test_fraction={cfg.data.test_fraction}"
    )
    print(f"cells={[c.key for c in cells]}")
    print()

    # 1) Raw labeled frame -- the whole corpus after calendar + delivery-gate labeling.
    labeled = load_and_label(cfg, cells, calendar)
    idx = pd.DatetimeIndex(labeled.index)
    print("--- [1] LABELED CORPUS (all rows, pre-curation) ---")
    print(f"span: {_span(idx)}")
    print(f"by year: {_year_hist(idx)}")
    if MODE_COL in labeled.columns:
        print("by year x primary_class:")
        pivot = pd.crosstab(idx.year, labeled[MODE_COL].to_numpy()).rename_axis(index="year")
        print(pivot.to_string())
    print()

    # 2) prepare_cells: union-curate + scale + per-cell TimeBasedSplit (train | holdout).
    prepared = prepare_cells(labeled, cells, cfg)
    warmup_fraction = (
        args.warmup_fraction if args.warmup_fraction is not None else cfg.lcl.warmup_fraction
    )
    print(f"--- [2] PER-CELL SPLIT (warmup_fraction={warmup_fraction}) ---")
    if prepared.notes:
        print("notes:")
        for note in prepared.notes:
            print(f"  - {note}")
    for cell, (train_df, test_df) in prepared.per_cell_frames.items():
        tr = pd.DatetimeIndex(train_df.index)
        te = pd.DatetimeIndex(test_df.index)
        n = len(tr)
        cut = n if n < 2 else min(max(round(n * warmup_fraction), 1), n - 1)
        warm, stream = tr[:cut], tr[cut:]
        print(f"\ncell {cell.key}:")
        print(f"  TRAIN   span: {_span(tr)}")
        print(f"  TRAIN   by year: {_year_hist(tr)}")
        print(f"    warm-start span: {_span(warm)}")
        print(f"    warm-start by year: {_year_hist(warm)}")
        print(f"    stream     span: {_span(stream)}")
        print(f"    stream     by year: {_year_hist(stream)}")
        print(f"  HOLDOUT span: {_span(te)}   (this is what the regime PNGs render)")
        print(f"  HOLDOUT by year: {_year_hist(te)}")


if __name__ == "__main__":
    main()
