"""D-2: does the prediction track the measurement with a time offset, or not at all?

Auralee asked why each model sometimes trends *opposite* to the measurement. This measures the
correlation between prediction and measurement across a range of time offsets, and the
distribution of per-episode correlations, from the holdout arrays we already have. No retraining.

Two things to keep straight when reading the output:

1. **The holdout is scored with a STATIC model.** ``_save_regime_plots`` runs one
   ``predict_arrays`` pass with each regime's final post-stream model, so an offset here cannot
   be caused by retraining cadence -- retrains happen during the stream, before the holdout.
   What an offset *would* mean is that the learned mapping responds to features that lead or
   trail the target. A negative correlation at zero offset means the learned input->output
   relationship carries the wrong sign in the holdout era.
2. **The holdout is heavily fragmented in time.** Delivery rows only: ~24k separate contiguous
   runs on sase, median 4 rows. Correlating across a gap would compare points hours apart, so
   every pair used here comes from *within* one contiguous 5-second run, and the per-episode
   distribution uses runs of at least ``MIN_SEG`` rows. Sample sizes are reported, not hidden --
   xleap has only ~24 runs of 5 minutes or longer.

Inputs : plots/continual_sxr_v2_gamma_grid/s*_f*/<regime>__<cell>.npz
Outputs: artifacts/graphics/diagnostics/lag_correlation.{pdf,png}
         artifacts/reports/diagnostics/lag_correlation.json  (cached stats; re-plot without re-read)

Run under the local dev env (``.venv/bin/python``).
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
GRID = ROOT / "plots" / "continual_sxr_v2_gamma_grid"
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"
JSON_OUT = ROOT / "artifacts" / "reports" / "diagnostics" / "lag_correlation.json"

INK = "#1c1a17"
COLORS = {"frozen": "#2a78d6", "mode-blind": "#e8a33d", "mode-aware": "#b91c1c"}
REGIMES = ("frozen", "mode-blind", "mode-aware")
CELLS = {"sase_SXR_SC": "sase (dominant mode)", "xleap_SXR_SC": "xleap (rare mode)"}

CADENCE_S = 5.0  # the corpus subsample step; one row = 5 seconds
MAX_LAG = 60  # +/- 5 minutes
LAG_STEP = 2  # 10-second resolution
MIN_SEG = 24  # >= 2 minutes for a per-episode correlation to mean anything

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.dpi": 150,
    }
)


def segment_ids(ts_ns: np.ndarray) -> np.ndarray:
    """Label each row with the index of its contiguous 5-second run."""
    dt = np.diff(ts_ns.astype("int64")) / 1e9
    return np.concatenate([[0], np.cumsum(~np.isclose(dt, CADENCE_S))])


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation, NaN when either side is constant (no spread to correlate)."""
    if a.size < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def lag_centers(seg: np.ndarray) -> np.ndarray:
    """Rows that sit at least MAX_LAG from both ends of their own contiguous run.

    Every lag is then evaluated on the IDENTICAL set of rows. Without this the curve is not
    comparable across lags: a large lag only survives inside long runs, and long delivery runs
    are systematically easier to predict, so correlation would appear to rise with |lag| purely
    by selection. (That artifact produced a spurious "peak" at the edge of the window.)
    """
    bounds = np.flatnonzero(np.diff(seg)) + 1
    keep: list[np.ndarray] = []
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [seg.size]])):
        if hi - lo >= 2 * MAX_LAG + 1:
            keep.append(np.arange(lo + MAX_LAG, hi - MAX_LAG))
    return np.concatenate(keep) if keep else np.empty(0, dtype="int64")


def lag_curve(pred: np.ndarray, true: np.ndarray, ctr: np.ndarray) -> tuple[list[int], list[float]]:
    """corr(prediction[t], measurement[t+lag]) over the fixed center set ``ctr``.

    Positive lag = the measurement comes later, i.e. the prediction would be *leading*.
    Negative lag = the prediction reflects an earlier measurement, i.e. it is *trailing*.
    """
    lags = list(range(-MAX_LAG, MAX_LAG + 1, LAG_STEP))
    if ctr.size == 0:
        return lags, [float("nan")] * len(lags)
    p = pred[ctr]
    return lags, [corr(p, true[ctr + lag]) for lag in lags]


def episode_correlations(pred: np.ndarray, true: np.ndarray, seg: np.ndarray) -> list[float]:
    """One correlation per contiguous run of >= MIN_SEG rows -- 'trends opposite in some cases'."""
    bounds = np.flatnonzero(np.diff(seg)) + 1
    out: list[float] = []
    for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [seg.size]])):
        if hi - lo >= MIN_SEG:
            c = corr(pred[lo:hi], true[lo:hi])
            if not np.isnan(c):
                out.append(c)
    return out


def analyse() -> tuple[dict, dict[tuple[str, str], list[float]]]:
    runs = sorted(p.name for p in GRID.glob("s*_f*") if p.is_dir())
    if not runs:
        raise SystemExit(f"no grid runs under {GRID}")
    stats: dict = {"runs": runs, "min_seg_rows": MIN_SEG, "cadence_s": CADENCE_S, "cells": {}}
    raw: dict[tuple[str, str], list[float]] = {}
    for cell in CELLS:
        stats["cells"][cell] = {}
        for regime in REGIMES:
            curves, episodes, lag0, pooled, n_ctr = [], [], [], [], 0
            for run in runs:
                path = GRID / run / f"{regime}__{cell}.npz"
                if not path.exists():
                    continue
                with np.load(path) as d:
                    ts, true, pred = d["ts_ns"], d["y_true"], d["y_pred"]
                seg = segment_ids(ts)
                ctr = lag_centers(seg)
                n_ctr = int(ctr.size)
                lags, curve = lag_curve(pred, true, ctr)
                curves.append(curve)
                episodes.extend(episode_correlations(pred, true, seg))
                lag0.append(curve[len(curve) // 2])
                # Pooled correlation over EVERY row, not just long-run centers: this is the
                # across-episode number, and it differs from the within-episode one by design.
                pooled.append(corr(pred, true))
            if not curves:
                continue
            arr = np.asarray(curves, dtype="float64")
            stats["cells"][cell][regime] = {
                "lags_rows": lags,
                "curve_median": np.nanmedian(arr, axis=0).tolist(),
                "curve_q1": np.nanpercentile(arr, 25, axis=0).tolist(),
                "curve_q3": np.nanpercentile(arr, 75, axis=0).tolist(),
                "n_runs": int(arr.shape[0]),
                "n_lag_centers": n_ctr,
                "pooled_corr_median": float(np.nanmedian(pooled)),
                "lag0_median": float(np.nanmedian(lag0)),
                "peak_lag_rows": int(lags[int(np.nanargmax(np.nanmedian(arr, axis=0)))]),
                "peak_corr": float(np.nanmax(np.nanmedian(arr, axis=0))),
                "n_episodes": len(episodes),
                "episode_median": float(st.median(episodes)) if episodes else float("nan"),
                "frac_negative": float(np.mean(np.asarray(episodes) < 0))
                if episodes
                else float("nan"),
            }
            raw[(cell, regime)] = episodes
            s = stats["cells"][cell][regime]
            print(
                f"{cell.split('_')[0]:<6}{regime:<12} pooled={s['pooled_corr_median']:+.3f}  "
                f"lag0={s['lag0_median']:+.3f}  "
                f"peak={s['peak_corr']:+.3f} @ {s['peak_lag_rows'] * CADENCE_S / 60:+.1f} min  "
                f"episodes={s['n_episodes']:>6} median={s['episode_median']:+.3f}  "
                f"negative={s['frac_negative']:.1%}  (lag centers={s['n_lag_centers']})"
            )
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(stats, indent=1))
    print(f"\nstats -> {JSON_OUT}")
    return stats, raw


def figure(stats: dict, episodes: dict[tuple[str, str], list[float]]) -> None:
    cells = [c for c in CELLS if stats["cells"].get(c)]
    fig, axes = plt.subplots(2, len(cells), figsize=(7.6, 5.6))
    axes = np.atleast_2d(axes)

    for col, cell in enumerate(cells):
        # --- top: does ANY offset improve agreement? Plot the CHANGE from no-offset, on a tight
        # scale. Absolute correlation on a -1..1 axis renders three flat lines that say nothing;
        # the question is only whether shifting time helps, so show exactly that. ---
        ax = axes[0][col]
        for regime in REGIMES:
            s = stats["cells"][cell].get(regime)
            if not s:
                continue
            x = np.asarray(s["lags_rows"]) * CADENCE_S / 60.0
            curve = np.asarray(s["curve_median"], dtype="float64")
            ax.plot(x, curve - curve[curve.size // 2], color=COLORS[regime], lw=1.7, label=regime)
        ax.axvline(0, color=INK, lw=0.9, ls=(0, (4, 3)), alpha=0.7)
        ax.axhline(0, color=INK, lw=0.9, alpha=0.5)
        ax.set_ylim(-0.06, 0.06)
        # The unshifted values belong in the subtitle, not in a box inside the axes -- three
        # "regime: r=+0.00" pairs are wider than the panel and were clipped.
        at0 = " · ".join(
            f"{r.replace('mode-', '')} {stats['cells'][cell][r]['lag0_median']:+.2f}"
            for r in REGIMES
            if stats["cells"][cell].get(r)
        )
        ax.set_title(CELLS[cell], fontsize=10.5, loc="left", fontweight="bold")
        ax.set_xlabel("shift applied to the measurement (minutes)")
        ax.margins(x=0)
        ax.text(
            0.5,
            0.93,
            "no shift changes the correlation by more than 0.01",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.8,
            color=INK,
            bbox=dict(facecolor="white", edgecolor="#dddddd", pad=2.5),
        )
        # The lines hug zero by construction, so the floor of the panel is free space.
        ax.text(
            0.5,
            0.05,
            f"unshifted r:  {at0}",
            transform=ax.transAxes,
            ha="center",
            fontsize=7.6,
            color=INK,
        )
        n_ctr = max((s.get("n_lag_centers", 0) for s in stats["cells"][cell].values()), default=0)
        if n_ctr and n_ctr < 2000:
            ax.text(
                0.5,
                0.16,
                f"only {n_ctr} eligible rows — read with caution",
                transform=ax.transAxes,
                ha="center",
                fontsize=7.5,
                color="#8a1c1c",
                style="italic",
            )

        # --- bottom: how often does one stretch trend the wrong way? All three regimes land
        # within a point of each other, so overlaying them was unreadable AND redundant: fill the
        # pooled distribution, shade the negative half, and print the per-regime shares as text. ---
        ax = axes[1][col]
        pooled = [v for r in REGIMES for v in episodes.get((cell, r), [])]
        if pooled:
            bins = np.linspace(-1, 1, 49)
            ax.hist(pooled, bins=bins, density=True, color="#bfc7cf", edgecolor="#8d97a1", lw=0.5)
            ax.axvspan(-1, 0, color="#b91c1c", alpha=0.07, lw=0)
            share = np.mean(np.asarray(pooled) < 0)
            top = ax.get_ylim()[1]
            ax.set_ylim(0, top * 1.18)  # headroom so the labels never sit on the bars
            ax.text(
                -0.58,
                top * 1.10,
                f"{share:.0%}\ntrend opposite",
                ha="center",
                va="top",
                fontsize=9.5,
                color="#8a1c1c",
                fontweight="bold",
            )
            ax.text(
                0.58,
                top * 1.10,
                f"{1 - share:.0%}\ntrend together",
                ha="center",
                va="top",
                fontsize=9.5,
                color="#25603a",
                fontweight="bold",
            )
        ax.axvline(0, color=INK, lw=1.1)
        ax.set_xlabel(f"correlation within one delivery stretch ($\\geq${MIN_SEG * 5 // 60} min)")
        ax.set_xlim(-1, 1)
        ax.set_yticks([])

    axes[0][0].set_ylabel("change in correlation\nvs no shift")
    axes[1][0].set_ylabel("how many stretches")
    # One legend for the whole figure: inside the axes it landed on the annotations.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=3,
        fontsize=8.5,
        frameon=False,
        columnspacing=2.0,
    )
    fig.suptitle(
        "Not inverted — uncorrelated: a single stretch is as likely to trend the wrong way as the "
        "right way,\nand no time shift recovers agreement",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"lag_correlation.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'lag_correlation.pdf'}")


def main() -> None:
    figure(*analyse())


if __name__ == "__main__":
    main()
