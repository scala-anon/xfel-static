"""Prediction-vs-truth figures for updates -- time series + parity, saved as PNG.

Scalar metrics hide *when* a model tracks and when it drifts; overlaying prediction on
ground truth vs time makes the forward-chaining k-fold's fold-to-fold instability (the R^2
swing) visible as a figure. Behind the ``[viz]`` extra (matplotlib); the import is lazy so
the rest of ``evaluate`` needs no plotting stack.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "plot_timeseries",
    "plot_parity",
    "plot_kfold_timeline",
    "plot_fusion_heatmap",
]

_TARGET_LABEL = "GDET:FEE1:241:ENRC (mJ)"
_TRUTH_COLOR = "#1f77b4"
_PRED_COLOR = "#d62728"
# The k-fold timeline colors each fold's prediction from tab10 (starts at blue), so its shared
# truth line must sit outside that cycle -- black -- or fold 1's prediction hides in the truth.
_KFOLD_TRUTH_COLOR = "black"


def _pyplot() -> Any:
    """Import pyplot on the headless Agg backend, or raise pointing at the [viz] extra."""
    try:
        import matplotlib

        matplotlib.use("Agg")  # cluster nodes have no display; set before pyplot import
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
        raise ModuleNotFoundError(
            "plotting needs the [viz] extra: pip install 'xfel-pipeline[viz]'"
        ) from exc
    return plt


def _xaxis(timestamps: Any, n: int) -> np.ndarray:
    """Real timestamps when supplied and length-matched, else a plain sample index."""
    if timestamps is None:
        return np.arange(n)
    x = np.asarray(timestamps)
    return x if x.shape[0] == n else np.arange(n)


def _thin(n: int, max_points: int) -> slice:
    """Even stride keeping <= ``max_points`` rows -- light PNGs, shape preserved (autocorrelated)."""
    step = max(1, n // max_points) if max_points > 0 else 1
    return slice(None, None, step)


def _save(fig: Any, path: str | Path) -> Path:
    """Write ``fig`` to ``path`` (parents created) and close it."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


def _robust_ylim(
    ax: Any, *arrays: Any, lo: float = 0.5, hi: float = 99.5, pad: float = 0.05
) -> None:
    """Set y-limits to the [lo, hi] percentile of the data so a few outliers don't flatten it.

    Operational pulse-energy has rare huge spikes (and the model can predict wilder ones);
    without this the meaningful 0-6 mJ band collapses to a sliver. The residual panel still
    shows the full error, so clipping the overview axis loses nothing.
    """
    vals = np.concatenate([np.asarray(a, dtype=float).reshape(-1) for a in arrays])
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return
    a, b = np.percentile(vals, [lo, hi])
    if b > a:
        margin = (b - a) * pad
        ax.set_ylim(a - margin, b + margin)


def plot_timeseries(
    timestamps: Any,
    y_true: Any,
    y_pred: Any,
    *,
    path: str | Path,
    title: str,
    ylabel: str = _TARGET_LABEL,
    max_points: int = 6000,
) -> Path:
    """Two-panel PNG: truth vs prediction over time (top) + residual (bottom)."""
    plt = _pyplot()
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    x = _xaxis(timestamps, yt.shape[0])
    sl = _thin(yt.shape[0], max_points)
    x, yt, yp = x[sl], yt[sl], yp[sl]

    # Markers, not lines: the corpus has long non-delivery gaps, and a line would draw
    # misleading straight segments across them. Dots show where data actually exists.
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(x, yt, ".", ms=1.4, color=_TRUTH_COLOR, label="ground truth", rasterized=True)
    ax1.plot(x, yp, ".", ms=1.4, color=_PRED_COLOR, alpha=0.55, label="prediction", rasterized=True)
    _robust_ylim(ax1, yt, yp)
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)
    ax1.legend(loc="upper right", fontsize=8, markerscale=6)
    ax2.plot(x, yp - yt, ".", ms=1.1, color="#555", rasterized=True)
    ax2.axhline(0.0, color="k", lw=0.5)
    _robust_ylim(ax2, yp - yt)
    ax2.set_ylabel("residual")
    ax2.set_xlabel("time")
    fig.autofmt_xdate()
    return _save(fig, path)


def plot_parity(
    y_true: Any,
    y_pred: Any,
    *,
    path: str | Path,
    title: str,
    max_points: int = 20000,
) -> Path:
    """Prediction-vs-truth scatter with the ``y = x`` reference line."""
    plt = _pyplot()
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    sl = _thin(yt.shape[0], max_points)
    yt, yp = yt[sl], yp[sl]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(yt, yp, s=3, alpha=0.3, edgecolors="none", color=_PRED_COLOR)
    if yt.size:
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, label="y = x")
        ax.legend(loc="upper left", fontsize=8)
    ax.set_xlabel("ground truth (mJ)")
    ax.set_ylabel("prediction (mJ)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    return _save(fig, path)


def plot_kfold_timeline(
    folds: Sequence[tuple[Any, Any, Any, str]],
    *,
    path: str | Path,
    title: str,
    ylabel: str = _TARGET_LABEL,
    max_points_per_fold: int = 3000,
) -> Path:
    """Stitch each fold's held-out block into one timeline; truth shared, prediction per fold.

    ``folds`` = ``(timestamps, y_true, y_pred, label)`` in chronological order. Forward-chaining
    folds tile time sequentially, so each fold owns its own segment; black truth dots under
    per-fold colored prediction dots make each fold read as its own model on its own future
    block -- where a fold's cloud peels off the truth is the temporal-instability result.
    Markers (not lines) avoid drawing across the corpus's non-delivery gaps.
    """
    plt = _pyplot()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    cmap = plt.get_cmap("tab10")
    ax1.plot([], [], ".", ms=6, color=_KFOLD_TRUTH_COLOR, label="ground truth")  # legend proxy
    all_y: list[np.ndarray] = []
    for i, (ts, y_true, y_pred, label) in enumerate(folds):
        yt = np.asarray(y_true, dtype=float).reshape(-1)
        yp = np.asarray(y_pred, dtype=float).reshape(-1)
        if not yt.size:
            continue
        x = _xaxis(ts, yt.shape[0])
        sl = _thin(yt.shape[0], max_points_per_fold)
        x, yt, yp = x[sl], yt[sl], yp[sl]
        color = cmap(i % 10)
        ax1.plot(x, yt, ".", ms=1.0, color=_KFOLD_TRUTH_COLOR, alpha=0.5, rasterized=True)
        ax1.plot(x, yp, ".", ms=1.2, color=color, alpha=0.7, label=label, rasterized=True)
        ax1.axvline(x[0], color="grey", ls=":", lw=0.6)
        ax2.plot(x, yp - yt, ".", ms=1.0, color=color, rasterized=True)
        all_y.extend((yt, yp))
    _robust_ylim(ax1, *all_y)
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)
    ax1.legend(loc="upper right", fontsize=7, ncol=2, markerscale=5)
    ax2.axhline(0.0, color="k", lw=0.5)
    if all_y:
        _robust_ylim(ax2, *[all_y[j + 1] - all_y[j] for j in range(0, len(all_y), 2)])
    ax2.set_ylabel("residual")
    ax2.set_xlabel("time")
    fig.autofmt_xdate()
    return _save(fig, path)


def plot_fusion_heatmap(counts: Any, *, path: str | Path, title: str) -> Path:
    """Annotated heatmap of a scheduled-vs-delivered cross-tab (rows=scheduled, cols=beam).

    Color = row-normalized fraction (each scheduled mode's delivery breakdown), so the eye
    reads "where did booked-XLEAP actually go"; the printed cell is the raw row count.
    """
    plt = _pyplot()
    raw = counts.to_numpy(dtype=float)
    row_sums = raw.sum(axis=1)
    frac = raw / np.where(row_sums, row_sums, 1.0)[:, None]
    rows = [str(r) for r in counts.index]
    cols = [str(c) for c in counts.columns]

    fig, ax = plt.subplots(figsize=(1.6 + 1.6 * len(cols), 1.2 + 0.5 * len(rows)))
    im = ax.imshow(frac, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cols)), labels=cols)
    ax.set_yticks(range(len(rows)), labels=rows)
    ax.set_xlabel("delivered (beam) mode")
    ax.set_ylabel("scheduled (calendar) mode")
    ax.set_title(title)
    for i in range(len(rows)):
        for j in range(len(cols)):
            # Raw count over row-% -- both matter (how many, and what share of the scheduled row).
            ax.text(
                j,
                i,
                f"{int(raw[i, j]):,}\n{100 * frac[i, j]:.0f}%",
                ha="center",
                va="center",
                color="white" if frac[i, j] < 0.6 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="row fraction")
    return _save(fig, path)
