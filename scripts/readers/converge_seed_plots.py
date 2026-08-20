#!/usr/bin/env python
"""Converge the per-seed continual holdout arrays into ONE clean figure per cell.

Styled after the reference "FEL pulse intensity: measurement vs. original and adapted models"
(Zihan's HXR plot -- the look Auralee wants). Per cell, a SINGLE panel on a real datetime axis:

  * Measurement (raw)          -- light-gray dots, the holdout ground truth (same every seed)
  * Measurement (rolling mean) -- black line
  * Original model             -- the FROZEN regime, across-seed mean (blue)
  * Retrained model            -- the MODE-AWARE regime, across-seed mean (red)
  * (optional) Naive retrain   -- the MODE-BLIND regime (--show-blind, orange)

The ground truth is identical across seeds (deterministic holdout); only each regime's prediction
varies with the training seed, so the model lines are the across-seed MEAN (optionally a +/-1 std
band, --band). The holdout is the most-recent ``test_fraction`` by time and is non-contiguous in
the calendar -- we plot on a REAL date axis and let the dark gaps be whitespace (honest, like the
reference), and break each line at a gap so no straight segment is drawn across a downtime.

Reads only the ``<regime>__<cell>.npz`` dumps the seed array now writes (regimes._save_regime_plots);
never re-trains, so window / span / styling iterate with no cluster run.

Usage:
    .venv/bin/python scripts/readers/converge_seed_plots.py [glob-root] [--window N] [--band] [--show-blind]
        glob-root default: plots/continual_sxr_v2_seeds   (contains seed_*/)
"""

from __future__ import annotations

import argparse
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# regime -> (legend label, colour, linestyle). "frozen"=original baseline, "mode-aware"=adapted.
_ORIGINAL = ("frozen", "Original model", "#5b9bd5", "-")
_RETRAINED = ("mode-aware", "Retrained model", "#c0392b", "-")
_NAIVE = ("mode-blind", "Naive retrain (mode-blind)", "#e08214", "--")
_RAW_COLOR = "#c9c9c9"
_TRUTH_COLOR = "#111111"
_GAP_FACTOR = 12.0  # a jump > _GAP_FACTOR x the median cadence is a real downtime -> break the line
_MAX_DOTS = 9000  # thin the raw scatter to this many points (autocorrelated -> shape preserved)


def _centered_ma(y: np.ndarray, window: int) -> np.ndarray:
    """Vectorised centered rolling mean; edges shrink the window (cumsum, O(n))."""
    if window <= 1 or len(y) < 2:
        return y
    n = len(y)
    csum = np.concatenate([[0.0], np.cumsum(y)])
    half = window // 2
    lo = np.maximum(0, np.arange(n) - half)
    hi = np.minimum(n, np.arange(n) + half + 1)
    return (csum[hi] - csum[lo]) / (hi - lo)


def _segments(ts_ns: np.ndarray) -> list[tuple[int, int]]:
    """`[start, end)` runs split where the timestamp jumps >> the median cadence (real downtime)."""
    if len(ts_ns) < 2 or (ts_ns < 0).all():
        return [(0, len(ts_ns))]
    d = np.diff(ts_ns)
    med = np.median(d[d > 0]) if (d > 0).any() else 1
    breaks = np.flatnonzero(d > _GAP_FACTOR * med) + 1
    bounds = [0, *breaks.tolist(), len(ts_ns)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _load(root: str) -> dict[str, dict[str, list[dict]]]:
    """`{cell: {regime: [per-seed npz dicts]}}` gathered over seed_*/ under ``root``."""
    paths = sorted(glob.glob(f"{root}/seed_*/*.npz"))
    if not paths:
        raise SystemExit(
            f"no npz under {root}/seed_*/*.npz -- rerun the seed array with the array-dump "
            "patch (regimes._save_regime_plots) so the holdout arrays are persisted."
        )
    store: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for p in paths:
        z = np.load(p, allow_pickle=False)
        cell = str(z["cell"]) if "cell" in z else Path(p).stem.split("__")[1]
        regime = str(z["regime"]) if "regime" in z else Path(p).stem.split("__")[0]
        store[cell][regime].append({"ts": z["ts_ns"], "yt": z["y_true"], "yp": z["y_pred"]})
    return store


def _seed_mean(seeds: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(ts, y_true, mean_pred, std_pred)` aligned on the shared holdout (crop to shortest seed)."""
    n = min(len(s["yp"]) for s in seeds)
    ts = seeds[0]["ts"][:n]
    y_true = seeds[0]["yt"][:n]
    preds = np.vstack([s["yp"][:n] for s in seeds])
    return ts, y_true, preds.mean(axis=0), preds.std(axis=0)


def _plot_line(ax, ts_ns, y, window, *, color, label, ls="-", lw=1.7, z=3) -> None:
    """Plot a per-segment rolling-mean line (broken at real gaps); label only the first segment."""
    first = True
    for a, b in _segments(ts_ns):
        if b - a < 2:
            continue
        x = ts_ns[a:b].astype("datetime64[ns]")
        ax.plot(
            x,
            _centered_ma(y[a:b], window),
            ls,
            color=color,
            lw=lw,
            zorder=z,
            label=label if first else None,
        )
        first = False


def _band(ax, ts_ns, lo, hi, window, *, color) -> None:
    for a, b in _segments(ts_ns):
        if b - a < 2:
            continue
        x = ts_ns[a:b].astype("datetime64[ns]")
        ax.fill_between(
            x,
            _centered_ma(lo[a:b], window),
            _centered_ma(hi[a:b], window),
            color=color,
            alpha=0.16,
            lw=0,
            zorder=1,
        )


def _draw_panel(ax, ts, y_true, means, lines, window, *, band, ylim, with_ylabel) -> None:
    """Draw one overlay panel (raw dots + rolling-mean lines) over the given ts slice."""
    step = max(1, len(ts) // 1500)
    ax.scatter(
        ts[::step].astype("datetime64[ns]"),
        y_true[::step],
        s=2,
        color=_RAW_COLOR,
        alpha=0.5,
        edgecolors="none",
        rasterized=True,
        zorder=0,
        label="Measurement (raw)",
    )
    _plot_line(
        ax, ts, y_true, window, color=_TRUTH_COLOR, label="Measurement (rolling mean)", lw=1.3, z=2
    )
    for regime, label, color, ls in lines:
        mean, std = means[regime]
        if band:
            _band(ax, ts, mean - std, mean + std, window, color=color)
        _plot_line(ax, ts, mean, window, color=color, label=label, ls=ls, lw=1.5, z=3)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=4))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.tick_params(labelsize=7)
    if with_ylabel:
        ax.set_ylabel("pulse intensity (mJ)", fontsize=8)
    ax.margins(x=0.01)


def _plot_cell(
    cell: str,
    regimes: dict[str, list],
    window: int,
    outdir: Path,
    *,
    show_blind: bool,
    band: bool,
    layout: str,
    panels: int,
    ncols: int,
) -> Path:
    lines = [_ORIGINAL, _RETRAINED] + ([_NAIVE] if show_blind else [])
    lines = [spec for spec in lines if regimes.get(spec[0])]
    if not lines:
        raise SystemExit(f"cell {cell}: none of the expected regimes present")

    ts, y_true, _, _ = _seed_mean(regimes[lines[0][0]])
    means = {r: _seed_mean(regimes[r])[2:] for r, *_ in lines}  # {regime: (mean, std)}
    n_seeds = max(len(v) for v in regimes.values())
    top = float(np.nanpercentile(y_true, 99.5)) * 1.25
    ylim = (0.0, max(top, 0.1))
    title = (
        f"FEL pulse intensity: measurement vs. original and adapted models -- "
        f"{cell} holdout ({n_seeds}-seed mean, rolling window {window})"
    )

    if layout == "single":
        fig, ax = plt.subplots(figsize=(15, 5.2))
        _draw_panel(ax, ts, y_true, means, lines, window, band=band, ylim=ylim, with_ylabel=True)
        ax.set_xlabel("time")
        ax.set_title(title, fontsize=11)
        ax.legend(loc="upper left", fontsize=8, framealpha=0.9, markerscale=3)
    else:  # small-multiples: split the holdout into equal-count time slices, one zoomed panel each
        n = len(ts)
        panels = max(1, min(panels, n))
        bounds = np.linspace(0, n, panels + 1).astype(int)
        nrows = int(np.ceil(panels / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.6 * nrows), squeeze=False)
        flat = axes.ravel()
        for k in range(panels):
            a, b = bounds[k], bounds[k + 1]
            if b - a < 2:
                flat[k].set_visible(False)
                continue
            _draw_panel(
                flat[k],
                ts[a:b],
                y_true[a:b],
                {r: (m[a:b], s[a:b]) for r, (m, s) in means.items()},
                lines,
                window,
                band=band,
                ylim=ylim,
                with_ylabel=(k % ncols == 0),
            )
        for k in range(panels, len(flat)):
            flat[k].set_visible(False)
        handles, labels = flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncols=len(labels),
            fontsize=8,
            markerscale=3,
            frameon=False,
            bbox_to_anchor=(0.5, 0.985),
        )
        fig.suptitle(title, fontsize=11, y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.95))

    out = outdir / f"converged__{cell.replace('|', '_')}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", nargs="?", default="plots/continual_sxr_v2_seeds")
    ap.add_argument("--window", type=int, default=301, help="rolling-mean window (samples)")
    ap.add_argument(
        "--layout",
        choices=("facets", "single"),
        default="facets",
        help="facets = grid of zoomed time-slice panels (default); single = one wide panel",
    )
    ap.add_argument("--panels", type=int, default=12, help="facets: number of zoomed panels")
    ap.add_argument("--ncols", type=int, default=3, help="facets: columns in the panel grid")
    ap.add_argument("--band", action="store_true", help="shade +/-1 std across seeds per model")
    ap.add_argument(
        "--show-blind", action="store_true", help="add the mode-blind naive-retrain line"
    )
    ap.add_argument("--outdir", default=None, help="output dir (default: <root>/converged)")
    args = ap.parse_args()

    store = _load(args.root)
    outdir = Path(args.outdir) if args.outdir else Path(args.root) / "converged"
    outdir.mkdir(parents=True, exist_ok=True)
    for cell, regimes in sorted(store.items()):
        out = _plot_cell(
            cell,
            regimes,
            args.window,
            outdir,
            show_blind=args.show_blind,
            band=args.band,
            layout=args.layout,
            panels=args.panels,
            ncols=args.ncols,
        )
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
