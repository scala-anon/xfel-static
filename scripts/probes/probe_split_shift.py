"""Is the holdout the same operating regime as the training block?

THE QUESTION. The 10,000-epoch sase run reached train R2 0.83 and test R2 -3.24, and its own log
flagged ``target std: train 0.1256 | test 0.08045``. Two very different explanations fit that:

  (1) the inputs do not predict the target, so the model learned nothing transferable; or
  (2) the test block is a DIFFERENT MACHINE STATE than the train block, and the model is being
      asked to extrapolate rather than to interpolate.

They call for opposite next steps -- (1) says change the feature set or the model, (2) says the
split is the problem -- and no plot built from the holdout residuals alone can tell them apart,
because those residuals only ever see one side of the boundary.

This probe dumps BOTH sides so the comparison is possible: the full target vector for each block,
plus a two-sample KS test and the moments. It needs no model and no GPU.

⚠ IT REPORTS THE SPLIT THE RUNS ACTUALLY USED. The block boundaries come from the same
``prepare_cells`` path the training driver calls, at the same ``subsample_step``, so this is the
split under test rather than a re-derived approximation of it. Change the recipe and this changes
with it.

⚠ A LARGE KS STATISTIC IS NOT AUTOMATICALLY A VERDICT. At n in the hundreds of thousands the KS
p-value is essentially always below any threshold, because the test has power to detect a
difference far smaller than one that matters. Read the STATISTIC (a distance in [0,1]) and the
quantile table, not the p-value. The p-value is printed only so nobody has to wonder.

Run on S3DF (reads the sub=5 cache; a couple of minutes, no GPU):

    xa; python scripts/probes/probe_split_shift.py --out $XFEL_HOME/measurements/probes/split_shift

Then pull the dump down and render it with ``scripts/readers/plot_split_shift.py``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.core.modes import MODE_COL
from xfel.evaluate.census.common import calendar_csv_for
from xfel.measure import FileRunRecorder, Measurements
from xfel.preprocess.features import target_for
from xfel.preprocess.prepare import prepare_cells
from xfel.train.loading import load_and_label

#: Quantiles reported per block. Enough to see a shift in location, spread and both tails.
QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def ks_two_sample(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """``(statistic, p_value)`` for the two-sample KS test.

    The statistic is the maximum vertical distance between the two empirical CDFs, so it is a
    distance in [0, 1] and is directly interpretable: 0.30 means that at some target value the two
    blocks disagree about the cumulative fraction of rows by 30 percentage points.
    """
    from scipy.stats import ks_2samp

    result = ks_2samp(a, b)
    return float(result.statistic), float(result.pvalue)


def block_summary(name: str, values: np.ndarray) -> dict[str, float]:
    """Moments plus quantiles for one block, all in the target's own units."""
    out: dict[str, float] = {
        f"{name}_n": float(values.size),
        f"{name}_mean": float(values.mean()),
        f"{name}_std": float(values.std()),
        f"{name}_min": float(values.min()),
        f"{name}_max": float(values.max()),
    }
    for q in QUANTILES:
        out[f"{name}_p{int(q * 100):02d}"] = float(np.quantile(values, q))
    return out


def split_blocks(train: pd.DataFrame, test: pd.DataFrame, val_fraction: float, target: str):
    """``{block: values}`` matching the runs' nested split.

    ``prepare_cells`` returns the outer (fit, test) split. The training driver then carves
    validation off the END of the fit block by time, so reproduce exactly that here -- reporting
    a train block that includes the validation rows would compare the wrong thing.
    """
    fit = train.sort_index()
    blocks: dict[str, np.ndarray] = {}
    if val_fraction > 0 and len(fit) > 1:
        cut = int(round(len(fit) * (1.0 - val_fraction)))
        blocks["train"] = fit.iloc[:cut][target].to_numpy(float)
        blocks["validation"] = fit.iloc[cut:][target].to_numpy(float)
    else:
        blocks["train"] = fit[target].to_numpy(float)
    blocks["test"] = test.sort_index()[target].to_numpy(float)
    return {k: v[np.isfinite(v)] for k, v in blocks.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recipe", default="static-sxr-v2", help="recipe to take the split from")
    ap.add_argument("--cells", default="sase|SXR|SC", help="comma-separated cell keys")
    ap.add_argument("--out", default="measurements/probes/split_shift", help="dump directory")
    ap.add_argument("--subsample-step", type=int, default=5, help="corpus stride (default 5)")
    args = ap.parse_args(argv)

    xfel_home = os.environ.get("XFEL_HOME", ".")
    _meta, cfg = load_recipe(
        args.recipe,
        env="s3df",
        overrides=[
            f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
            f"data.subsample_step={args.subsample_step}",
            "data.save_pickle=true",
            f"data.pickle_output_dir={xfel_home}/cache",
        ],
    )
    cells = [Cell.from_key(k.strip()) for k in args.cells.split(",") if k.strip()]
    line = cells[0].line
    target = target_for(line)
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, line))

    print(f"loading + labelling {line} at sub={args.subsample_step} ...")
    labeled = load_and_label(cfg, cells, calendar)
    prepared = prepare_cells(labeled, cells, cfg, mode_col=MODE_COL)

    val_fraction = float(getattr(cfg.data, "val_fraction", 0.0) or 0.0)
    scalars: dict[str, Any] = {"val_fraction": val_fraction, "recipe": args.recipe}
    series: dict[str, Any] = {}
    notes: list[str] = []

    for cell in cells:
        frames = prepared.per_cell_frames.get(cell)
        if frames is None:
            notes.append(f"{cell.key}: not present after prep -- skipped")
            print(f"  {cell.key}: SKIPPED (not present after prep)")
            continue
        blocks = split_blocks(frames[0], frames[1], val_fraction, target)
        slug = cell.key.replace("|", "__")

        print(f"\n  {cell.key}")
        for name, values in blocks.items():
            scalars.update({f"{slug}_{k}": v for k, v in block_summary(name, values).items()})
            series[f"target__{slug}__{name}"] = values.tolist()
            print(
                f"    {name:<11} n={values.size:>9,}  mean {values.mean():.5f}  std {values.std():.5f}"
            )

        # Every block against the block the model was fit on. Validation matters too: if it has
        # already drifted from train, then the epoch chosen on it was chosen on a shifted block.
        for other in [b for b in blocks if b != "train"]:
            stat, pval = ks_two_sample(blocks["train"], blocks[other])
            scalars[f"{slug}_ks_train_vs_{other}"] = stat
            scalars[f"{slug}_ks_p_train_vs_{other}"] = pval
            print(f"    KS train vs {other:<11} statistic {stat:.4f}   p {pval:.3g}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    FileRunRecorder(args.out).record(
        Measurements(
            stage="train",  # the recorder's stage dir; the readers look under train/
            scalars=scalars,
            series=series,
            provenance={
                "probe": "split_shift",
                "recipe": args.recipe,
                "cells": [c.key for c in cells],
                "line": line,
                "target_pv": target,
                "subsample_step": args.subsample_step,
                "test_fraction": cfg.data.test_fraction,
                "val_fraction": val_fraction,
                "split_embargo": getattr(cfg.data, "split_embargo", None),
                "units": "target values are in the target PV's own units (mJ on SXR)",
            },
            notes=tuple(notes),
        )
    )
    print(f"\n[probe] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
