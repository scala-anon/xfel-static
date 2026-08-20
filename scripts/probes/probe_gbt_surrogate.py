"""D-10: promote the per-mode GBT from YARDSTICK to SURROGATE, and test whether the MODE earns its keep.

WHY THIS EXISTS. Three arms of NN conditioning (D-9: split heads, mode flag, fully separate model)
all land 39-78% WORSE than a constant predictor on xleap, while the per-cell GBT beats a
target-history climatology by +0.151 on the same controls-only features. So the binding constraint on
the rare mode is MODEL CLASS, not conditioning, and the next honest step is a boosted surrogate --
not more NN conditioning.

THE GAP THIS CLOSES, and it is the whole point. The existing GBT is per-cell ONLY. That means
+0.151 could equally well mean "a GBT beats our NN" as "per-mode conditioning helps" -- the
experiment that separates them was never run. So this probe fits THREE GBT arms on identical rows:

  pooled    one model over both cells' rows, NO mode information       <- the control
  flag      one model, mode one-hot appended to the features           <- cheap conditioning
  per_mode  one model per cell, that cell's rows only                  <- the methodology claim

**pooled vs per_mode is the actual test of the mode-aware methodology.** Everything else in this
project measured conditioning inside one model class that could not extract the signal at all.

WHAT IT DUMPS, AND WHY THAT MATTERS. Per-row predictions (`ts_ns`, `y_true`, quantiles) per arm per
cell. The ablation persisted only summary RMSE, so its numbers can never be era-split -- and since
the holdout straddles a multi-month shutdown (D-8: 60%/75% of rows are on the far side, machine back
at ~3x intensity), a single number answers neither the deployment question nor the transfer question.
Dumping rows means every era-aware analysis afterwards is free.

⚠ A REAL PROPERTY, NOT AN ARTIFACT, THAT MUST BE STATED WITH THE RESULT. The rolling window is a
fixed number of ROWS. xleap is ~8% of rows, so a 500-row window spans roughly 12x more wall-clock
time for the per_mode xleap model than for the pooled one -- it trains on an older, wider slice of
history. That is inherent to per-mode modelling of a rare mode (the same structural fact as D-4's
"separate heads get fewer batches"), so it is part of what is being measured, not a confound to
remove. Report it.

Scoring: CRPS against the SAME causal rolling climatology denominator and the SAME cold-start mask
as the registered path, so these numbers sit on the registered scale. Units are the scaled target
(as in the ablation), not mJ.

Run on S3DF (needs the corpus + the ``[baselines]`` extra):
    sbatch scripts/jobs/probe_gbt_surrogate.sbatch
Then, locally:
    .venv/bin/python scripts/plot_gbt_surrogate.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

CLIM_WINDOW = 500  # registered climatology / GBT trailing window (rows)
REFIT_EVERY = 200  # registered GBT refit cadence (rows)
TAUS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
ARMS = ("pooled", "flag", "per_mode")


def mode_onehot(modes: list[str], all_modes: list[str]) -> np.ndarray:
    """``[N, n_modes]`` one-hot over the sorted distinct modes (same construction as the ablation)."""
    order = {m: i for i, m in enumerate(sorted(all_modes))}
    out = np.zeros((len(modes), len(order)), dtype=np.float64)
    for i, m in enumerate(modes):
        out[i, order[m]] = 1.0
    return out


def fit_arms(
    per_cell: dict[str, dict[str, np.ndarray]],
    *,
    window: int = CLIM_WINDOW,
    refit_every: int = REFIT_EVERY,
    n_jobs: int | None = None,
    max_iter: int = 150,
) -> dict[str, dict[str, np.ndarray]]:
    """``{arm: {cell: quantiles [N, K]}}`` for the three conditioning arms.

    ``per_cell[cell]`` carries ``x``, ``y``, ``ts`` for that cell's holdout. The pooled arms interleave
    every cell's rows by timestamp before fitting -- a single model seeing the stream as it actually
    arrives -- then return each row's prediction under its own cell, so all three arms are scored on
    exactly the same rows in the same order.

    Every cell's arrays MUST already be in ascending-``ts`` order, which is asserted rather than
    assumed: the whole alignment argument below rests on it, and a silently mis-ordered cell would
    scatter one mode's predictions onto the other's rows and still produce plausible-looking numbers.
    """
    from xfel.evaluate.gbt_baseline import rolling_gbt_quantiles

    cells = sorted(per_cell)
    for cell in cells:
        ts_c = per_cell[cell]["ts"]
        if np.any(np.diff(ts_c) < 0):
            raise ValueError(f"{cell}: rows must be sorted by timestamp before fitting")
    out: dict[str, dict[str, np.ndarray]] = {a: {} for a in ARMS}

    # --- per_mode: one model per cell, its own rows only ---
    for cell in cells:
        d = per_cell[cell]
        out["per_mode"][cell] = rolling_gbt_quantiles(
            d["x"],
            d["y"],
            TAUS,
            window=window,
            refit_every=refit_every,
            n_jobs=n_jobs,
            max_iter=max_iter,
        )

    # --- pooled / flag: one model over the interleaved stream ---
    ts = np.concatenate([per_cell[c]["ts"] for c in cells])
    owner = np.concatenate([np.full(len(per_cell[c]["y"]), i) for i, c in enumerate(cells)])
    x = np.concatenate([per_cell[c]["x"] for c in cells])
    y = np.concatenate([per_cell[c]["y"] for c in cells])
    order = np.argsort(ts, kind="stable")
    ts, owner, x, y = ts[order], owner[order], x[order], y[order]

    modes = [cells[i].split("|")[0] for i in owner]
    hot = mode_onehot(modes, [c.split("|")[0] for c in cells])

    for arm, feats in (("pooled", x), ("flag", np.hstack([x, hot]))):
        q = rolling_gbt_quantiles(
            feats,
            y,
            TAUS,
            window=window,
            refit_every=refit_every,
            n_jobs=n_jobs,
            max_iter=max_iter,
        )
        for i, cell in enumerate(cells):
            sel = owner == i
            # `ts` is globally sorted, so `ts[sel]` is that cell's rows in ascending time -- which is
            # exactly the order the caller supplied them in (asserted above). So the pooled model's
            # predictions for this cell already line up row-for-row with per_cell[cell]["y"], and a
            # plain boolean select is the correct alignment. Verified rather than trusted:
            assert np.array_equal(ts[sel], per_cell[cell]["ts"]), f"{cell}: row alignment broken"
            out[arm][cell] = q[sel]
    return out


def score(
    y: np.ndarray,
    ts: np.ndarray,
    q: np.ndarray,
    *,
    gap_days: float = 30.0,
    window: int = CLIM_WINDOW,
    min_rows: int | None = None,
) -> dict[str, float]:
    """CRPS skill vs the causal rolling climatology + RMSE, whole holdout and split by era.

    ``window`` is the climatology's trailing window and defaults to the registered 500, so the
    numbers land on the registered scale. ``min_rows`` (default = ``window``) is the smallest sample
    a slice may have before its score is reported as NaN rather than as a number computed from too
    few rows to mean anything -- an era with 30 surviving rows should not produce a headline skill.
    """
    from xfel.evaluate.dist_metrics import crps_from_quantiles, rolling_climatology_quantiles

    floor = window if min_rows is None else min_rows
    clim_q, valid = rolling_climatology_quantiles(y, TAUS, window=window)
    finite = valid & np.isfinite(q).all(axis=1)
    model = crps_from_quantiles(q, y, TAUS, per_obs=True)
    clim = crps_from_quantiles(clim_q, y, TAUS, per_obs=True)
    med = q[:, len(TAUS) // 2]

    era = np.concatenate([[0], np.cumsum(np.diff(ts) / 1e9 / 86400.0 > gap_days)])
    res: dict[str, float] = {}
    for tag, sel in (
        ("all", finite),
        ("era0", finite & (era == 0)),
        ("post", finite & (era > 0)),
    ):
        if sel.sum() < floor:
            res[f"crps_skill_{tag}"] = float("nan")
            res[f"rmse_{tag}"] = float("nan")
            res[f"n_{tag}"] = int(sel.sum())
            continue
        res[f"crps_skill_{tag}"] = float(1.0 - model[sel].mean() / clim[sel].mean())
        res[f"rmse_{tag}"] = float(np.sqrt(((med[sel] - y[sel]) ** 2).mean()))
        res[f"n_{tag}"] = int(sel.sum())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    ap.add_argument("--out", default="plots/gbt_surrogate")
    ap.add_argument("--gap-days", type=float, default=30.0)
    ap.add_argument(
        "--check",
        action="store_true",
        help="resolve every import + the GBT extra, then exit -- run this locally before sbatch",
    )
    args = ap.parse_args()

    # Imports are deferred into main() so the pure compute core (fit_arms/score) stays importable and
    # unit-testable without the heavy stack. The cost of that is real: a single mistyped module path
    # here is invisible until a job is already on a node, and one did exactly that (importing
    # calendar_csv_for from xfel.preprocess.label instead of xfel.evaluate.census.common burned a
    # submission). `--check` resolves them all and exits, so that failure is a one-second local check.
    from xfel.core.cell import Cell
    from xfel.core.config import load_recipe
    from xfel.core.provenance import git_describe
    from xfel.evaluate.census.common import calendar_csv_for
    from xfel.evaluate.gbt_baseline import GBT_UNAVAILABLE_MSG, gbt_available
    from xfel.preprocess.features import target_for
    from xfel.train.ablation.run import _prepare_ablation_frames

    if not gbt_available():
        raise SystemExit(GBT_UNAVAILABLE_MSG)
    if args.check:
        print("[gbt] imports resolve, [baselines] extra present -- safe to sbatch")
        return

    xfel_home = os.environ.get("XFEL_HOME", ".")
    _meta, cfg = load_recipe(
        args.recipe,
        env=args.env,
        overrides=[
            # Match the registered grid so the rows are the SAME rows every other result used.
            f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
            # ⚠ REQUIRED, and omitting it silently changes the answer. prepare_cells picks the TARGET
            # transform from model.distribution: gamma -> scale-only (z = y/p99), anything else ->
            # min-max. Boosting with a fixed learning rate and max_iter is NOT scale-invariant, so a
            # differently-scaled target produces a genuinely different fit. The first run of this
            # probe omitted it and returned per_mode xleap = +0.139 against the registered +0.151 --
            # same rows, same features, same code, bit-identical parallelism, purely the target scale.
            "model.distribution=gamma",
            "data.subsample_step=5",
            "data.save_pickle=true",
            f"data.pickle_output_dir={xfel_home}/cache",
        ],
    )
    cells = [Cell.from_key("sase|SXR|SC"), Cell.from_key("xleap|SXR|SC")]
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, cells[0].line))
    data = _prepare_ablation_frames(cfg, cells, calendar)
    target = target_for(data.line)
    input_cols = list(data.input_cols)

    per_cell: dict[str, dict[str, np.ndarray]] = {}
    for cell, (_train_df, test_df) in data.per_cell_frames.items():
        df = test_df.sort_index()
        per_cell[cell.key] = {
            "x": df[input_cols].to_numpy(dtype=np.float64),
            "y": df[target].to_numpy(dtype=np.float64),
            "ts": np.asarray(df.index.values, dtype="datetime64[ns]").astype("int64"),
        }
        print(f"[gbt] {cell.key}: {len(df):,} holdout rows, {len(input_cols)} features", flush=True)

    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None
    quantiles = fit_arms(per_cell, n_jobs=n_jobs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, dict[str, float]]] = {}
    for arm in ARMS:
        results[arm] = {}
        for cell_key, d in per_cell.items():
            q = quantiles[arm][cell_key]
            results[arm][cell_key] = score(d["y"], d["ts"], q, gap_days=args.gap_days)
            # Per-row dump: the ablation's summary-only output is exactly why nothing there can be
            # era-split after the fact. Never make that mistake twice.
            np.savez_compressed(
                out_dir / f"{arm}__{cell_key.replace('|', '_')}.npz",
                ts_ns=d["ts"],
                y_true=d["y"],
                quantiles=q,
                levels=TAUS,
                arm=arm,
                cell=cell_key,
            )

    payload = {
        "code": {"git_describe": git_describe()},
        "window": CLIM_WINDOW,
        "refit_every": REFIT_EVERY,
        "gap_days": args.gap_days,
        "levels": TAUS.tolist(),
        "results": results,
    }
    (out_dir / "gbt_surrogate_result.json").write_text(json.dumps(payload, indent=2))
    print(f"[gbt] result JSON -> {out_dir / 'gbt_surrogate_result.json'}", flush=True)

    print("\nCRPS skill vs causal rolling climatology (skill > 0 = controls beat target history)")
    for cell_key in sorted(per_cell):
        print(f"=== {cell_key}")
        print(f"  {'arm':<10}{'all':>10}{'era0':>10}{'post':>10}   {'RMSE all':>10}")
        for arm in ARMS:
            r = results[arm][cell_key]
            print(
                f"  {arm:<10}{r['crps_skill_all']:>10.3f}{r['crps_skill_era0']:>10.3f}"
                f"{r['crps_skill_post']:>10.3f}   {r['rmse_all']:>10.4f}"
            )
        pm = results["per_mode"][cell_key]["crps_skill_all"]
        po = results["pooled"][cell_key]["crps_skill_all"]
        print(f"  --> per_mode - pooled = {pm - po:+.3f}  (>0 means the MODE earns its keep)")


if __name__ == "__main__":
    main()
