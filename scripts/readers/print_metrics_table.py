"""One plain metrics table for every model we have, in PHYSICAL UNITS (mJ).

WHY THIS EXISTS. Results have been quoted in three different unit systems and compared as though they
were one: the registered grid dumps mJ, the ablation and the GBT probe are in MIN-MAX scaled units
(y-0.05)/0.8093, and the B6 baselines are in GAMMA scale-only units y/0.8593. Those last two differ
by ~6%, which is small enough to look like a real effect and has been read as one.

So everything here is converted to mJ first. The scaled->mJ map is not assumed, it is FITTED against
the registered grid's own mJ dump on the identical rows (residual ~2.6e-8, i.e. exact).

R^2 is against the holdout mean, so:
    R^2 = 0    ties an oracle constant predictor (the holdout's own mean -- not causal, a free gift)
    R^2 < 0    WORSE than predicting one number forever
That is the honest reference for a surrogate and it is the number this project never reported.

⚠ The holdout straddles a multi-month shutdown (D-8): 60% of sase rows and 75% of xleap rows are on
the far side, after the machine returned at ~3x intensity. The `era 0` column is the contiguous era --
the only one you would ever deploy into -- and is the number to read for "does this work in practice".

Usage:  .venv/bin/python scripts/readers/print_metrics_table.py
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import numpy as np

from xfel.evaluate.freshness import format_era_windows

ROOT = Path.home() / "xfel"
GRID = Path(os.environ.get("XFEL_GRID_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid")))
GBT = Path(os.environ.get("XFEL_GBT_DIR", str(ROOT / "plots" / "gbt_surrogate")))
CELLS = ("sase", "xleap")
NN_REGIMES = ("frozen", "mode-blind", "mode-aware")
GBT_ARMS = ("pooled", "per_mode")
ERA_GAP_DAYS = 30.0
ROLL = 500  # ~42 min at the effective cadence


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """R^2 (vs the holdout mean), MSE, RMSE, MAE -- all in whatever unit y is in."""
    err = p - y
    mse = float(np.mean(err**2))
    var = float(np.var(y))
    return {
        "r2": 1.0 - mse / var if var > 0 else float("nan"),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
    }


def era_mask(ts: np.ndarray) -> np.ndarray:
    """True for rows in era 0 -- the run period contiguous with training."""
    era = np.concatenate([[0], np.cumsum(np.diff(ts) / 1e9 / 86400.0 > ERA_GAP_DAYS)])
    return era == 0


def rolling_pred(y: np.ndarray) -> np.ndarray:
    """Causal mean of the previous ROLL delivered samples (the persistence-style reference)."""
    import pandas as pd

    return pd.Series(y).shift(1).rolling(ROLL, min_periods=1).mean().to_numpy()


def scaled_to_mj(cell: str, y_scaled: np.ndarray, ts_scaled: np.ndarray) -> tuple[float, float]:
    """Fit ``y_mJ = a*y_scaled + b`` against the grid's own mJ dump on the identical rows."""
    z = np.load(GRID / f"s0_f0/frozen__{cell}_SXR_SC.npz", allow_pickle=True)
    og, ob = np.argsort(z["ts_ns"]), np.argsort(ts_scaled)
    a, b = np.polyfit(y_scaled[ob], z["y_true"][og], 1)
    resid = float(np.max(np.abs(np.polyval([a, b], y_scaled[ob]) - z["y_true"][og])))
    if resid > 1e-4:
        raise SystemExit(
            f"{cell}: scaled->mJ map is not affine (resid {resid:.2e}) -- do not trust"
        )
    return float(a), float(b)


def collect(cell: str) -> tuple[dict[str, dict[str, dict[str, float]]], np.ndarray]:
    """``{model: {slice: metrics}}`` in mJ, plus the era-0 mask."""
    rows: dict[str, dict[str, dict[str, float]]] = {}

    z = np.load(GRID / f"s0_f0/frozen__{cell}_SXR_SC.npz", allow_pickle=True)
    order = np.argsort(z["ts_ns"])
    ts, y = z["ts_ns"][order], z["y_true"][order]
    e0 = era_mask(ts)

    # --- our NN, median over the 20 registered grid cells -------------------
    for regime in NN_REGIMES:
        per_slice: dict[str, list[dict[str, float]]] = {"all": [], "era0": []}
        for path in sorted(glob.glob(str(GRID / f"s*_f*/{regime}__{cell}_SXR_SC.npz"))):
            zz = np.load(path, allow_pickle=True)
            oo = np.argsort(zz["ts_ns"])
            yy, pp = zz["y_true"][oo], zz["y_pred"][oo]
            per_slice["all"].append(metrics(yy, pp))
            per_slice["era0"].append(metrics(yy[e0], pp[e0]))
        rows[f"NN {regime}"] = {
            s: {k: float(np.median([m[k] for m in v])) for k in v[0]} for s, v in per_slice.items()
        }

    # --- GBT arms, converted from scaled units to mJ ------------------------
    for arm in GBT_ARMS:
        f = GBT / f"{arm}__{cell}_SXR_SC.npz"
        if not f.exists():
            continue
        zz = np.load(f, allow_pickle=True)
        a, b = scaled_to_mj(cell, zz["y_true"], zz["ts_ns"])
        oo = np.argsort(zz["ts_ns"])
        yy = zz["y_true"][oo] * a + b
        pp = zz["quantiles"][oo][:, zz["quantiles"].shape[1] // 2] * a + b
        ok = np.isfinite(pp)
        rows[f"GBT {arm}"] = {
            "all": metrics(yy[ok], pp[ok]),
            "era0": metrics(yy[ok & e0], pp[ok & e0]),
        }

    # --- references ---------------------------------------------------------
    rows["-- constant (holdout mean)"] = {
        "all": metrics(y, np.full_like(y, y.mean())),
        "era0": metrics(y[e0], np.full_like(y[e0], y[e0].mean())),
    }
    rp = rolling_pred(y)
    ok = np.isfinite(rp)
    rows["-- 42-min rolling mean"] = {
        "all": metrics(y[ok], rp[ok]),
        "era0": metrics(y[ok & e0], rp[ok & e0]),
    }
    return rows, e0


def main() -> None:
    print(
        "\nAll numbers in mJ. R^2 is against the holdout mean: 0 = ties an oracle constant, <0 = worse."
    )
    print("'era 0' = the contiguous run period, the only case you would deploy into (D-8).\n")
    for cell in CELLS:
        rows, e0 = collect(cell)
        z = np.load(GRID / f"s0_f0/frozen__{cell}_SXR_SC.npz", allow_pickle=True)
        n, n0 = len(z["y_true"]), int(e0.sum())
        print(
            f"=== {cell.upper()}   holdout {n:,} rows ({n0:,} in era 0, {n - n0:,} post-shutdown)"
        )
        # S1a: the split is per-cell by row count, so "era 0" is a DIFFERENT calendar period on
        # each cell (sase ~12 days, xleap ~5 weeks) -- state the windows so the side-by-side
        # cannot be read as comparing the same period.
        print(f"    [windows] {format_era_windows(np.sort(z['ts_ns']), ERA_GAP_DAYS)}")
        print(
            f"  {'model':<27}{'R2':>8}{'MSE':>10}{'RMSE':>9}{'MAE':>9}  |{'R2 era0':>9}{'RMSE era0':>11}"
        )
        print(f"  {'-' * 27}{'-' * 8}{'-' * 10}{'-' * 9}{'-' * 9}  |{'-' * 9}{'-' * 11}")
        for name, m in rows.items():
            a, e = m["all"], m["era0"]
            print(
                f"  {name:<27}{a['r2']:>8.3f}{a['mse']:>10.4f}{a['rmse']:>9.4f}{a['mae']:>9.4f}  |"
                f"{e['r2']:>9.3f}{e['rmse']:>11.4f}"
            )
        print()


if __name__ == "__main__":
    main()
