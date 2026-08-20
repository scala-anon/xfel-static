#!/usr/bin/env python
"""Localize WHERE the 2022/2024/2026 rows drop out of the continual split.

The converged plots showed the sase/xleap holdout is 2025-only, though the labeled corpus spans
2022-02..2026-06 (probe_v2_data_span.py [1]). `prepare_cells` has no obvious row-drop, so this
walks its REAL stages one at a time -- calling the same functions the pipeline calls -- and prints
the by-year row count after each. Whichever line the 2022/2024/2026 counts vanish at is the culprit
(or, if the cache itself already stops in 2025, it's a stale cache, not curation).

Read-only; replays the sbatch's sub=5 + `$XFEL_HOME/cache` overrides so it reads the built cache.
Run on S3DF with the xfel env:
    xa ; python scripts/probes/probe_prepare_stages.py            # continual-sxr-v2 / s3df
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.core.modes import MODE_COL
from xfel.evaluate.census.common import calendar_csv_for
from xfel.preprocess.datasets import select_cell_rows
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.preprocessing import apply_scaler, fit_scaler, preprocess_pipeline
from xfel.preprocess.split import TimeBasedSplit
from xfel.train.loading import load_and_label


def _yh(df_or_idx) -> str:
    """`2022:N 2024:N ...` by calendar year, + total."""
    idx = df_or_idx.index if hasattr(df_or_idx, "index") else df_or_idx
    idx = pd.DatetimeIndex(idx)
    if len(idx) == 0:
        return "(empty)"
    c = pd.Series(1, index=idx).groupby(idx.year).size()
    body = "  ".join(f"{int(y)}:{int(n):,}" for y, n in c.items())
    return f"{body}   [total {len(idx):,}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    args = ap.parse_args()

    cache_dir = os.path.join(os.environ.get("XFEL_HOME", ""), "cache")
    overrides = [
        f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
        "data.subsample_step=5",
        "data.save_pickle=true",
        f"data.pickle_output_dir={cache_dir}",
    ]
    meta, cfg = load_recipe(args.recipe, env=args.env, overrides=overrides)
    cells = tuple(Cell.from_key(k) for k in meta.all_cells)
    line = cells[0].line
    target = target_for(line)
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, line))

    labeled = load_and_label(cfg, cells, calendar)
    print(f"[0] load_and_label (whole corpus):        {_yh(labeled)}")
    print(
        f"    target NaN rows:                       "
        f"{int(pd.to_numeric(labeled[target], errors='coerce').isna().sum()):,}"
    )

    # [0b] WHY rows drop at select_cell_rows: the calendar-derived `machine` tag. Rows the calendar
    # does not cover default to "unknown" and fail the cell's machine==SC filter.
    if "machine" in labeled.columns:
        idx = pd.DatetimeIndex(labeled.index)
        print("[0b] machine tag by year (unknown = no calendar coverage):")
        print(pd.crosstab(idx.year, labeled["machine"]).to_string())
    try:
        from xfel.evaluate.census.common import load_events

        events = load_events(calendar, line)
        epochs = [e.start for e in events] + [e.end for e in events]
        ev = pd.to_datetime(pd.Series(epochs, dtype="float64"), unit="s", utc=True)
        print(f"[0c] calendar events: {len(events)}  span {ev.min()} -> {ev.max()}  ({calendar})")
    except Exception as exc:  # noqa: BLE001 -- diagnostic only
        print(f"[0c] calendar span probe skipped: {exc}")

    # --- replicate prepare_cells stage by stage --------------------------------
    subsets = {c: select_cell_rows(labeled, c, MODE_COL) for c in cells}
    present = {c: s for c, s in subsets.items() if not s.empty}
    for c, s in subsets.items():
        print(f"[1] select_cell_rows {c.key:<16}          {_yh(s)}")

    combined = pd.concat(present.values()).sort_index()
    print(f"[2] concat(present).sort_index():          {_yh(combined)}")

    result = preprocess_pipeline(
        combined, candidate_inputs=feature_list(line), output_cols=[target], config=cfg.data
    )
    clean = result["df"]
    input_cols = list(result["input_cols"])
    print(
        f"[3] preprocess_pipeline (filter/exclude/clip): {_yh(clean)}   "
        f"({len(input_cols)} input cols)"
    )

    clean = clean.sort_index()
    cut = int(round(len(clean) * (1.0 - cfg.data.test_fraction)))
    fit_block = clean.iloc[: max(cut, 1)]
    scaler = fit_scaler(fit_block, columns=input_cols, kind="standard")
    tscaler = fit_scaler(fit_block, columns=[target], kind="minmax")
    clean = apply_scaler(apply_scaler(clean, scaler), tscaler)
    print(f"[4] apply_scaler x2:                       {_yh(clean)}")

    na = clean[input_cols].isna()
    n_bad = int(na.to_numpy().sum())
    if n_bad:
        clean[input_cols] = clean[input_cols].fillna(0.0)
    print(f"[5] impute residual NaN ({n_bad} cells):       {_yh(clean)}")

    # --- per cell: split into train / holdout ----------------------------------
    splitter = TimeBasedSplit(test_fraction=cfg.data.test_fraction, embargo=cfg.data.split_embargo)
    keep = [*input_cols, target]
    for cell in present:
        sub = select_cell_rows(clean, cell, MODE_COL).sort_index()[keep]
        print(f"\n[6] cell {cell.key}")
        print(f"    post-curation rows:                {_yh(sub)}")
        if len(sub) < 2:
            print("    <2 rows -- skipped")
            continue
        train_df, test_df = splitter.split(sub, time_col=None)
        print(f"    TRAIN:                             {_yh(train_df)}")
        print(f"    HOLDOUT:                           {_yh(test_df)}")


if __name__ == "__main__":
    main()
