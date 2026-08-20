"""ERA-AWARE RE-SCORING: separate "predicting the next shift" from "predicting across a shutdown".

THE PROBLEM THIS FIXES. The holdout is one block of time, scored as one number. But the SXR corpus is
19 populated months out of 53 -- the machine takes regular multi-month downs -- and the holdout
straddles one of them (rows in 2025-12, nothing 2026-01..04, then 2026-05/06). So 60% of the sase
holdout and 75% of the xleap holdout are on the far side of a shutdown, after which the machine came
back at a different operating point.

WARNING -- THE RATIOS THIS SCRIPT PRINTS ARE ON A WINSORIZED TARGET. `clip_outliers_iqr` clips the
TARGET with Tukey fences fit on train+holdout before the split, so every y_true here is capped at
0.859267 mJ: 24.2% of the sase holdout and 8.9% of the xleap holdout sit exactly on that ceiling
(0% in era 0, 40.1% / 11.8% post-shutdown). The "0.206 -> 0.532 mJ, 2.58x" this docstring used to
quote is an artifact of that ceiling. On RAW targets the restart is 6.33x by mean / 2.90x by median
(sase) and 2.95x by mean / 0.98x by MEDIAN (xleap -- i.e. the typical xleap shot did not brighten at
all; the mean moved because the tail got heavier). Era-0 conclusions below are unaffected (no
censored rows there); every post-shutdown and whole-holdout number is against partly synthetic
truth. Quote mean AND median, always.

That single number therefore averages two questions with different answers:
  * "how well does the surrogate predict the beam it was just trained on?"  -- the deployment case;
    you refit before a run, you do not let a December model sit through a shutdown
  * "how well does it survive a multi-month down?"                          -- a different question,
    and one no controls-only model should be expected to answer
Averaging them answers neither, and it silently convicted the update policy: the mode-aware penalty
vs frozen is +35% on the whole sase holdout but only +6% within the contiguous era, and on xleap it
flips sign entirely (+5% -> -10%).

WHAT AN ERA IS. A contiguous delivery period. The shutdown is the GAP; the era is the run period
between gaps. Eras are cut wherever delivered rows are separated by more than ``ERA_GAP_DAYS``.

WHY 30 DAYS, AND WHY IT IS NOT A TUNED KNOB. Taken from the gap distribution, not chosen for a
result: across the whole corpus sase's largest gaps are 4.3, 4.3, 6.0, 6.5, 8.8, 12.0 days and then
jump straight to 30.5, 60.2, 92.3, 93.7, 137.4, 706.7 -- nothing lies between 12 and 30 days. Inside
the HOLDOUT the cut is even less delicate: every threshold from 14 to 45 days yields the same 2 eras
on both cells (the sensitivity block prints this). ``--gap-days`` sweeps it.

WHAT IS REPORTED. Per era: rows, dates, days since training ended, each regime's RMSE, and two
references -- the era's own standard deviation (the best CONSTANT for that era, which is an oracle:
it uses the era's own mean) and a strictly causal 500-sample rolling mean. Then the headline split:
era 0 (contiguous with training) against everything after the shutdown.

⚠ POWER. sase has exactly ONE contiguous holdout month and xleap's pre-shutdown rows are dominated
by 2025-10. The direction here is clear; the magnitudes rest on few distinct eras and should not be
quoted as precise.

Inputs : plots/continual_sxr_v2_gamma_grid/s*_f*/<regime>__<cell>.npz  (ts_ns, y_true, y_pred)
Outputs: artifacts/graphics/diagnostics/era_aware.{pdf,png}

Run under the local dev env (``.venv/bin/python``). No new compute -- this re-reads the registered
grid's per-row dumps.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
GRID = Path(os.environ.get("XFEL_GRID_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid")))
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
REGIMES = ("frozen", "mode-blind", "mode-aware")
CELLS = ("sase", "xleap")
COLOR = {"frozen": "#1c1a17", "mode-blind": "#0891b2", "mode-aware": "#b91c1c"}
ROLL_WINDOW = 500  # ~42 min at the 5 s effective cadence -- the B6 persistence reference

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


def era_labels(ts_ns: np.ndarray, gap_days: float) -> np.ndarray:
    """Integer era id per row: a new era starts wherever the gap exceeds ``gap_days``."""
    order = np.argsort(ts_ns)
    lab = np.empty(len(ts_ns), dtype=int)
    gaps = np.diff(ts_ns[order]) / 1e9 / 86400.0
    lab[order] = np.concatenate([[0], np.cumsum(gaps > gap_days)])
    return lab


def causal_rolling_rmse(ts_ns: np.ndarray, y: np.ndarray, window: int = ROLL_WINDOW) -> float:
    """RMSE of predicting the mean of the previous ``window`` delivered samples (strictly causal)."""
    order = np.argsort(ts_ns)
    ys = pd.Series(y[order])
    pred = ys.shift(1).rolling(window, min_periods=1).mean().to_numpy()
    err = pred - ys.to_numpy()
    return float(np.sqrt(np.nanmean(err**2)))


def load_cell(cell: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """``(ts_ns, y_true, {regime: [n_cells, n_rows] errors})`` over every grid cell.

    The holdout rows are identical in every grid cell -- only the model differs -- so the per-row
    errors stack and a median across cells is a median over (seed, stream start).
    """
    errs: dict[str, list[np.ndarray]] = {}
    ts = y = None
    for regime in REGIMES:
        for path in sorted(GRID.glob(f"s*_f*/{regime}__{cell}_SXR_SC.npz")):
            z = np.load(path, allow_pickle=True)
            if ts is None:
                ts, y = z["ts_ns"], z["y_true"]
            errs.setdefault(regime, []).append(z["y_pred"] - z["y_true"])
    if ts is None:
        raise SystemExit(f"no npz for {cell} under {GRID}")
    return ts, y, {r: np.vstack(v) for r, v in errs.items()}


def era_table(cell: str, gap_days: float) -> pd.DataFrame:
    ts, y, errs = load_cell(cell)
    lab = era_labels(ts, gap_days)
    train_end = ts.min()  # holdout starts the instant training ends

    rows = []
    for era in sorted(set(lab)):
        sel = lab == era
        t = ts[sel]
        row = {
            "era": int(era),
            "n": int(sel.sum()),
            "start": pd.Timestamp(t.min(), unit="ns"),
            "end": pd.Timestamp(t.max(), unit="ns"),
            "days_since_train": (t.min() - train_end) / 1e9 / 86400.0,
            "mean_y": float(y[sel].mean()),
            "const": float(y[sel].std()),
            "rolling": causal_rolling_rmse(t, y[sel]),
        }
        for regime in REGIMES:
            per_cell = np.sqrt((errs[regime][:, sel] ** 2).mean(axis=1))
            row[regime] = float(np.median(per_cell))
        rows.append(row)
    return pd.DataFrame(rows)


def split_summary(cell: str, gap_days: float) -> dict[str, tuple[float, float]]:
    """``{regime: (RMSE on era 0, RMSE on everything after the first shutdown)}``."""
    ts, y, errs = load_cell(cell)
    lab = era_labels(ts, gap_days)
    first, rest = lab == lab.min(), lab > lab.min()
    out = {}
    for regime in REGIMES:
        e = errs[regime]
        out[regime] = (
            float(np.median(np.sqrt((e[:, first] ** 2).mean(axis=1)))),
            float(np.median(np.sqrt((e[:, rest] ** 2).mean(axis=1))))
            if rest.any()
            else float("nan"),
        )
    out["_rolling"] = (
        causal_rolling_rmse(ts[first], y[first]),
        causal_rolling_rmse(ts[rest], y[rest]) if rest.any() else float("nan"),
    )
    return out


def report(gap_days: float) -> dict[str, pd.DataFrame]:
    tables = {}
    for cell in CELLS:
        t = era_table(cell, gap_days)
        tables[cell] = t
        print(f"\n=== {cell}  (eras cut at gaps > {gap_days:g} days; median over 20 grid cells)")
        print(
            f"  {'era':>3} {'n':>8} {'window':<24} {'d+':>5} {'mean y':>7} "
            f"{'const':>7} {'roll':>7} {'frozen':>7} {'blind':>7} {'aware':>7}"
        )
        for _, r in t.iterrows():
            win = f"{r['start']:%Y-%m-%d}..{r['end']:%Y-%m-%d}"
            print(
                f"  {int(r['era']):>3} {int(r['n']):>8,} {win:<24} {r['days_since_train']:>5.0f} "
                f"{r['mean_y']:>7.3f} {r['const']:>7.3f} {r['rolling']:>7.3f} "
                f"{r['frozen']:>7.3f} {r['mode-blind']:>7.3f} {r['mode-aware']:>7.3f}"
            )
        s = split_summary(cell, gap_days)
        print(f"  {'-' * 88}")
        print("  HEADLINE SPLIT — era 0 (contiguous with training) vs after the shutdown:")
        fz0, fz1 = s["frozen"]
        for regime in REGIMES:
            a, b = s[regime]
            d0 = 100 * (a - fz0) / fz0
            d1 = 100 * (b - fz1) / fz1
            tag = "" if regime == "frozen" else f"   vs frozen: {d0:+5.0f}%  ->  {d1:+5.0f}%"
            print(f"    {regime:<11} {a:.4f}  ->  {b:.4f}{tag}")
        print(f"    {'rolling mean':<11} {s['_rolling'][0]:.4f}  ->  {s['_rolling'][1]:.4f}")
    return tables


def figure(tables: dict[str, pd.DataFrame], gap_days: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, cell in zip(axes, CELLS, strict=True):
        t = tables[cell]
        x = np.arange(len(t))
        width = 0.26
        for i, regime in enumerate(REGIMES):
            ax.bar(
                x + (i - 1) * width,
                t[regime],
                width,
                color=COLOR[regime],
                label=regime,
                edgecolor="white",
                linewidth=0.5,
            )
        ax.plot(x, t["rolling"], "o--", color="#ca8a04", ms=4, lw=1.2, label="causal rolling mean")
        ax.plot(x, t["const"], "s:", color="#6b7280", ms=4, lw=1.2, label="era constant (oracle)")

        # Mark where the shutdown falls: era 0 is the only one contiguous with training.
        if len(t) > 1:
            ax.axvline(0.5, color="#b91c1c", ls="--", lw=1.2)
            ax.annotate(
                "shutdown",
                (0.5, ax.get_ylim()[1]),
                textcoords="offset points",
                xytext=(4, -10),
                fontsize=8,
                color="#b91c1c",
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                f"era {int(r.era)}\n{r.start:%Y-%m}\n+{r.days_since_train:.0f}d"
                for r in t.itertuples()
            ],
            fontsize=7.5,
        )
        ax.set_ylabel("holdout RMSE (mJ)")
        ax.set_title(
            f"{cell} — scored within each contiguous delivery era", fontsize=9.5, color=INK
        )
        ax.grid(axis="y", color="#e5e7eb", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")

    fig.suptitle(
        "Era-aware scoring: the deployment case and the cross-shutdown case are different questions",
        fontsize=11,
        color=INK,
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    fig.text(
        0.5,
        0.065,
        f"Era = contiguous delivery, cut at gaps > {gap_days:g} days; inside the holdout every "
        "threshold from 14 to 45 days gives this same 2-era cut. Median over the 20 registered cells.",
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    fig.text(
        0.5,
        0.025,
        "Era 0 is the only one contiguous with training — the case you would actually deploy into. "
        "Everything right of the line is transfer across a multi-month shutdown.",
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"era_aware.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {FIG_OUT / 'era_aware.pdf'}")


def sensitivity(thresholds=(14.0, 21.0, 30.0, 45.0)) -> None:
    print("\nTHRESHOLD SENSITIVITY (does the cut depend on the number chosen?)")
    for cell in CELLS:
        ts, _y, _e = load_cell(cell)
        counts = {t: len(set(era_labels(ts, t))) for t in thresholds}
        print(f"  {cell:<6} holdout eras: " + "  ".join(f"{t:g}d->{n}" for t, n in counts.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-days", type=float, default=30.0)
    args = ap.parse_args()
    tables = report(args.gap_days)
    sensitivity()
    figure(tables, args.gap_days)


if __name__ == "__main__":
    main()
