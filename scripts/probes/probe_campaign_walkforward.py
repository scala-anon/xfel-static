"""CAMPAIGN WALK-FORWARD: does a model trained on one XLEAP campaign survive to the next?

WHY THE CAMPAIGN IS THE UNIT. A time percentile (our 80/20) and a fixed ROW cadence (refit every
200) both assume delivery is roughly continuous. On a rare mode it is not. Taper-confirmed XLEAP is
delivered in bursts: 99.1% of confirmed rows sit in FIVE months, and 500 rows spans a median 132 min
but a p90 of ~5 days. So a percentile boundary lands somewhere with no operational meaning, and a
row cadence means something different every time it fires.

A CAMPAIGN is a real event -- the machine is set up for the mode, tuned, run, torn down. Whether
last campaign's model works on the next one IS the deployment question, and both sides of that split
are dense enough to score. That is what this probe measures.

THE DESIGN. Campaigns are cut from DELIVERY GAPS (``era_labels``, >30 d), never from the calendar
and never hardcoded, so the blocks are a property of the data rather than of this script. For each
consecutive pair the probe fits three arms and dumps per-row predictions on the TEST campaign:

    frozen      fit on campaign i        -> predict campaign i+1   the transfer question
    cumulative  fit on campaigns 0..i    -> predict campaign i+1   does more history help?
    rolling     refit inside campaign i+1 (w=500, r=200)           the within-campaign cadence floor

Reading it (stated before the run):
  C1  frozen beats the blocked level on i+1  -> a campaign model TRANSFERS; controls carry signal
                                                across a setup/teardown boundary.
  C2  frozen collapses, rolling works        -> campaigns do NOT transfer; it is cadence again, and
                                                the operational answer is "refit on arrival".
  C3  cumulative > frozen                    -> history accumulates and old campaigns still help.
      cumulative ~ frozen                    -> only the most recent campaign carries information.
  C4  SASE CONTROL: the same boundaries run on sase, which is delivered continuously. If the
      campaign structure matters specifically for a RARE mode, xleap and sase should behave
      DIFFERENTLY across these cuts. If they behave the same, "campaign" is just another word for
      "time" and the framing buys nothing.

⚠ PAIRS ARE NOT INTERCHANGEABLE. Some boundaries also cross an accelerator change (the corpus runs
Cu -> SC -> Cu), so a pair that fails may be failing on the machine, not on the campaign. The probe
labels each pair with its gap length so the reader never averages a 4-month same-machine boundary
together with a 3-year cross-machine one.

⚠ NOT paired with drift-triggered retraining, deliberately. That half was measured and lost: D-11
found fixed-cadence refitting beats drift-triggered retraining, and D-6 found the detector mostly
fires on loss spikes while the retrains wander. This carries the PARTITION idea forward, not the
trigger.

This script only FITS and DUMPS. Era/campaign slicing, the matched-freshness baselines and
significance are functions of (ts, y_true) and live reader-side in ``xfel.evaluate.freshness``, so
they are free and rerunnable without the cluster.

Run on S3DF (needs the corpus + the ``[baselines]`` extra):
    sbatch scripts/jobs/probe_campaign_walkforward.sbatch
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
WINDOW = 500
REFIT_EVERY = 200

#: A campaign smaller than this can neither train a model nor score one. The thin months produce
#: campaigns of a few hundred rows; including them would add noise wearing the costume of a result.
#: 2,000 is ~4x the rolling window, so a retained campaign can always host at least a few refits.
MIN_CAMPAIGN_ROWS = 2000


def _load_sibling(name: str):
    """Import a sibling probe module so the FITTING code has exactly one definition.

    Duplicating ``fit_once`` / ``fit_rolling`` here is how two runs silently stop being comparable,
    which this project has already been burned by. Importing keeps one source of truth.
    """
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover -- defensive
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses need the module registered before exec
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Pair:
    """One walk-forward step: train on campaigns ``[0..i]``, test on campaign ``i+1``."""

    index: int
    train_rows: int
    test_rows: int
    train_end: str
    test_start: str
    gap_days: float

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
            "train_end": self.train_end,
            "test_start": self.test_start,
            "gap_days": round(self.gap_days, 2),
        }


def campaigns(ts_ns: np.ndarray, min_rows: int = MIN_CAMPAIGN_ROWS) -> list[np.ndarray]:
    """Row-index blocks, one per delivery campaign, dropping blocks below ``min_rows``.

    Delegates the cut to ``era_labels`` so campaigns and eras are the SAME construct at the same
    threshold -- a second gap rule would be a second, unpinned definition of "contiguous".
    """
    from xfel.evaluate.freshness import era_labels

    labels = era_labels(ts_ns)
    blocks = [np.flatnonzero(labels == label) for label in sorted(set(labels.tolist()))]
    return [b for b in blocks if len(b) >= min_rows]


def describe(ts_ns: np.ndarray, block: np.ndarray) -> tuple[str, str]:
    """``(start, end)`` of a block as ISO dates, for labelling pairs in the dump."""
    import pandas as pd

    stamps = pd.to_datetime(ts_ns[block], unit="ns", utc=True).tz_convert("US/Pacific")
    return str(stamps.min().date()), str(stamps.max().date())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="continual-sxr-v2-taper")
    ap.add_argument("--env", default="s3df")
    ap.add_argument("--out", default="plots/campaign_walkforward")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kind", default="gbt", choices=("gbt", "mlp_tuned"))
    ap.add_argument("--check", action="store_true", help="resolve imports then exit")
    args = ap.parse_args()

    from xfel.core.cell import Cell
    from xfel.core.config import load_recipe
    from xfel.core.provenance import git_describe
    from xfel.evaluate.census.common import calendar_csv_for
    from xfel.preprocess.features import target_for
    from xfel.preprocess.prepare import prepare_cells
    from xfel.train.loading import load_and_label

    import sklearn.ensemble  # noqa: F401  -- fail here, not 30 minutes in
    import joblib  # noqa: F401

    probe = _load_sibling("probe_class_vs_cadence")

    if args.check:
        print(
            f"[cwf] fitting helpers from {probe.__name__}: {args.kind} in {list(probe.FACTORIES)}"
        )
        print(f"[cwf] min campaign rows {MIN_CAMPAIGN_ROWS}, window {WINDOW}, refit {REFIT_EVERY}")
        print("[cwf] imports resolve -- safe to sbatch")
        return

    xfel_home = os.environ.get("XFEL_HOME", ".")
    overrides = [
        f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
        # Same target transform as every other arm in the project (scale-only); boosting is NOT
        # scale-invariant, so a different transform is a different experiment.
        "model.distribution=gamma",
        "data.subsample_step=5",
        # Uncensored truth, as in the raw rerun -- the cap is made non-load-bearing reader-side.
        "data.clip_targets=false",
        "data.save_pickle=true",
        f"data.pickle_output_dir={xfel_home}/cache",
    ]

    _meta, cfg = load_recipe(args.recipe, env=args.env, overrides=overrides)
    cells = [Cell.from_key(k) for k in CELLS]
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, cells[0].line))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labeled = load_and_label(cfg, cells, calendar)
    probe.label_sanity(labeled, cells, out_dir)
    data = prepare_cells(labeled, cells, cfg)
    probe.curation_sanity(data, out_dir)

    target = target_for(data.line)
    input_cols = list(data.input_cols)
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None

    scaler = data.target_scaler
    tgt_offset = float(scaler.offset[0]) if scaler is not None else 0.0
    tgt_divisor = float(scaler.scale[0]) if scaler is not None else 1.0

    summary: dict[str, dict] = {}

    for cell, (train_df, test_df) in data.per_cell_frames.items():
        # The WHOLE cell, not the holdout: campaigns span the corpus, and the 80/20 split is the
        # very construct this probe exists to replace.
        import pandas as pd

        full = pd.concat([train_df, test_df]).sort_index()
        x = full[input_cols].to_numpy(dtype=np.float64)
        y = full[target].to_numpy(dtype=np.float64)
        ts = np.asarray(full.index.values, dtype="datetime64[ns]").astype("int64")

        blocks = campaigns(ts)
        starts = [describe(ts, b) for b in blocks]
        print(
            f"\n[cwf] {cell.key}: {len(full):,} rows -> {len(blocks)} campaigns "
            f"(>= {MIN_CAMPAIGN_ROWS:,} rows each)",
            flush=True,
        )
        for i, (block, (lo, hi)) in enumerate(zip(blocks, starts, strict=True)):
            print(f"[cwf]   campaign {i}: {lo}..{hi}  {len(block):,} rows", flush=True)

        if len(blocks) < 2:
            print(f"[cwf]   only {len(blocks)} campaign(s) -- no walk-forward step possible")
            summary[cell.key] = {"campaigns": len(blocks), "pairs": []}
            continue

        pairs: list[dict] = []
        for i in range(len(blocks) - 1):
            train_idx = np.concatenate(blocks[: i + 1])
            test_idx = blocks[i + 1]
            gap_days = float((ts[test_idx[0]] - ts[train_idx[-1]]) / 86_400e9)
            pair = Pair(
                index=i,
                train_rows=len(train_idx),
                test_rows=len(test_idx),
                train_end=describe(ts, blocks[i])[1],
                test_start=describe(ts, test_idx)[0],
                gap_days=gap_days,
            )
            print(
                f"[cwf]   pair {i}: train {pair.train_rows:,} -> test {pair.test_rows:,} "
                f"(gap {gap_days:.1f} d, {pair.train_end} -> {pair.test_start})",
                flush=True,
            )

            x_te, y_te, ts_te = x[test_idx], y[test_idx], ts[test_idx]
            preds: dict[str, np.ndarray] = {}

            # frozen: the immediately preceding campaign only.
            last = blocks[i]
            preds["frozen"] = probe.fit_once(x[last], y[last], x_te, args.kind, args.seed)
            # cumulative: every campaign so far.
            preds["cumulative"] = probe.fit_once(
                x[train_idx], y[train_idx], x_te, args.kind, args.seed
            )
            # rolling: refit INSIDE the test campaign -- the cadence floor. Skipped when the
            # campaign cannot host a single refit rather than dumping an all-NaN arm.
            if len(x_te) > WINDOW:
                preds["rolling"] = probe.fit_rolling(
                    x_te,
                    y_te,
                    args.kind,
                    args.seed,
                    window=WINDOW,
                    refit_every=REFIT_EVERY,
                    n_jobs=n_jobs,
                )
            else:
                print(f"[cwf]     rolling SKIPPED: {len(x_te):,} rows <= window {WINDOW}")

            scored = {}
            for name, pred in preds.items():
                stem = f"{cell.key.replace('|', '_')}__pair{i}__{name}"
                np.savez_compressed(
                    out_dir / f"{stem}.npz",
                    ts_ns=ts_te,
                    y_true=y_te,
                    y_pred=pred,
                    arm=name,
                    cell=cell.key,
                    pair=i,
                    kind=args.kind,
                    seed=args.seed,
                    window=WINDOW,
                    refit_every=REFIT_EVERY,
                    target_offset=tgt_offset,
                    target_divisor=tgt_divisor,
                    gap_days=gap_days,
                )
                scored[name] = probe.metrics(y_te, pred)
                print(
                    f"[cwf]     {name:11} R2 {scored[name]['r2']:+.3f}  "
                    f"MAE {scored[name]['mae'] * tgt_divisor:.4f} mJ",
                    flush=True,
                )
            pairs.append({**pair.as_dict(), "metrics": scored})

        summary[cell.key] = {
            "campaigns": [
                {"index": i, "start": lo, "end": hi, "rows": len(b)}
                for i, (b, (lo, hi)) in enumerate(zip(blocks, starts, strict=True))
            ],
            "pairs": pairs,
        }

    payload = {
        "code": git_describe(),
        "recipe": args.recipe,
        "kind": args.kind,
        "seed": args.seed,
        "min_campaign_rows": MIN_CAMPAIGN_ROWS,
        "window": WINDOW,
        "refit_every": REFIT_EVERY,
        "cells": summary,
    }
    (out_dir / "campaign_walkforward_result.json").write_text(json.dumps(payload, indent=2))
    print(f"\n[cwf] wrote {out_dir / 'campaign_walkforward_result.json'}")


if __name__ == "__main__":
    main()
