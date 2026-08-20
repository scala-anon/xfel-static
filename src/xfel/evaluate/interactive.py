"""Render a continual run's per-panel npz dumps into ZOOMABLE interactive HTML (plotly).

The continual stage writes NO PNGs -- only ``<regime>__<cell>.npz`` (``ts_ns`` / ``y_true`` /
``y_pred`` and, in quantile mode, ``quantiles`` / ``levels``). :func:`render_seed_dir` reads them
into one self-contained ``<cell>__interactive.html`` per cell: the three regimes (frozen /
mode-blind / mode-aware) as separate stacked graphs on a shared, zoomable x-axis. Every panel
shares ONE robust y-scale (linked across the three regimes) so they stay visually comparable.

Each panel layers, back to front: raw measurement (light gray) · measurement rolling-mean (black)
· the model's MEAN prediction (solid red) -- plus, in quantile mode, the shaded confidence band
(light red) and the model's MEDIAN (dashed red) inside it. The solid red is drawn against the black
rolling-MEAN so the point-prediction comparison is apples-to-apples (mean vs mean); the median is a
distributional read of where the band centres, which for a right-skewed target sits below the mean.

This module is import-light: numpy at module scope, pandas/plotly imported lazily inside the
functions that need them, so the continual pipeline can call :func:`render_seed_dir` as a pure
side artifact and simply skip it (logging) if plotly is not installed.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

_REGIME_ORDER = ["frozen", "mode-blind", "mode-aware", "mode-flag"]
_RAW = "#444444"  # raw measurement, dark gray (visible against the white panel)
_ROLL = "#000000"  # measurement rolling-mean, black
_MODEL = "#d62728"  # model MEAN prediction, solid red (tracks the black rolling-mean)
_MEDIAN = "#d62728"  # model MEDIAN, dashed red (distributional centre, inside the band)
_BAND_RGB = (214, 39, 40)  # confidence band = light red (the model color)

# Defaults shared by render_seed_dir and the CLI wrapper.
DEFAULT_WINDOW = 201
DEFAULT_MAX_POINTS = 40000


def _thin(n: int, max_points: int) -> slice:
    step = max(1, n // max_points) if max_points > 0 else 1
    return slice(None, None, step)


def _xaxis(ts_ns, n: int):
    """Datetime x from int64 ns (tz-naive UTC); sample index when absent (-1) or length-off."""
    if ts_ns is None or ts_ns.shape[0] != n or np.all(ts_ns < 0):
        return np.arange(n)
    return ts_ns.astype("datetime64[ns]")


def _rolling_mean(y: np.ndarray, window: int) -> np.ndarray:
    """Centered rolling mean over the (time-ordered) holdout; edges use a shrinking window."""
    if window <= 1:
        return y
    import pandas as pd

    return (
        pd.Series(y).rolling(window, center=True, min_periods=max(1, window // 4)).mean().to_numpy()
    )


def _load(seed_dir: Path) -> dict[str, dict[str, dict]]:
    """``{cell_key: {regime: npz-dict}}`` for every ``<regime>__<cell>.npz`` under ``seed_dir``."""
    by_cell: dict[str, dict[str, dict]] = defaultdict(dict)
    for npz_path in sorted(seed_dir.glob("*.npz")):
        d = np.load(npz_path, allow_pickle=True)
        regime = str(d["regime"]) if "regime" in d else npz_path.stem.split("__")[0]
        cell = str(d["cell"]) if "cell" in d else "__".join(npz_path.stem.split("__")[1:])
        by_cell[cell][regime] = {k: d[k] for k in d.files}
    return by_cell


def _rgba(alpha: float) -> str:
    r, g, b = _BAND_RGB
    return f"rgba({r},{g},{b},{alpha:.3f})"


def _add_bands(fig, go, x, q, levels, *, row, show) -> None:
    """Shade nested quantile bands (light red) on subplot ``row``, visible by default."""
    med = levels.index(0.5)
    n_pairs = min(med, len(levels) - 1 - med)
    for j in range(n_pairs):  # outer (palest) -> inner
        lo, hi = q[:, j], q[:, len(levels) - 1 - j]
        frac = levels[len(levels) - 1 - j] - levels[j]
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=lo,
                mode="lines",
                line=dict(width=0),
                hoverinfo="skip",
                showlegend=False,
                legendgroup="band",
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=hi,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor=_rgba(0.10 + 0.16 * (j / max(1, n_pairs - 1))),
                name=f"{frac * 100:.0f}% band",
                legendgroup="band",
                hoverinfo="skip",
                showlegend=(show and j == 0),
            ),
            row=row,
            col=1,
        )


def _build_cell(cell: str, regimes: dict[str, dict], window: int, max_points: int):
    """One HTML figure for ``cell``: the 3 regimes stacked, shared-x, each in the layered format."""
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    present = [r for r in _REGIME_ORDER if r in regimes] or list(regimes)
    fig = make_subplots(
        rows=len(present), cols=1, shared_xaxes=True, vertical_spacing=0.05, subplot_titles=present
    )
    lo, hi = np.inf, -np.inf  # one shared y-range across regimes so panels are visually comparable
    for i, regime in enumerate(present, start=1):
        d = regimes[regime]
        y_true = np.asarray(d["y_true"], dtype=float).reshape(-1)
        n = y_true.shape[0]
        roll = _rolling_mean(y_true, window)
        sl = _thin(n, max_points)
        x, yt = _xaxis(d.get("ts_ns"), n)[sl], y_true[sl]
        # The MEAN head is the point-prediction central (compared vs the black rolling-MEAN); it is
        # present in both modes. In quantile mode the MEDIAN (q_p50) is additionally drawn dashed
        # inside the band -- for a right-skewed target the median legitimately sits below the mean,
        # so pinning it against the rolling-mean (as an earlier version did) read as a false miss.
        central = np.asarray(d["y_pred"], dtype=float).reshape(-1)[sl]
        has_q = "quantiles" in d and "levels" in d
        median = None
        if has_q:
            q = np.asarray(d["quantiles"], dtype=float)[sl]
            levels = list(np.asarray(d["levels"], dtype=float))
            median = q[:, levels.index(0.5)]
        show = i == 1  # one legend entry per series, shared across the stacked subplots

        # back -> front: band, raw, rolling-mean, model median (dashed), model mean (solid).
        if has_q:
            _add_bands(fig, go, x, q, levels, row=i, show=show)
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=yt,
                mode="markers",
                marker=dict(color=_RAW, size=2),
                name="Measurement (raw)",
                legendgroup="raw",
                showlegend=show,
            ),
            row=i,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=roll[sl],
                mode="lines",
                line=dict(color=_ROLL, width=1.4),
                name=f"Measurement (rolling mean, {window})",
                legendgroup="roll",
                showlegend=show,
            ),
            row=i,
            col=1,
        )
        if median is not None:
            fig.add_trace(
                go.Scattergl(
                    x=x,
                    y=median,
                    mode="lines",
                    line=dict(color=_MEDIAN, width=1.0, dash="dash"),
                    name="model (median)",
                    legendgroup="median",
                    showlegend=show,
                ),
                row=i,
                col=1,
            )
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=central,
                mode="lines",
                line=dict(color=_MODEL, width=1.3),
                name="model (mean)",
                legendgroup="model",
                showlegend=show,
            ),
            row=i,
            col=1,
        )
        fig.update_yaxes(title_text="pulse intensity (mJ)", row=i, col=1)
        stack = [yt, roll[sl], central]
        if has_q:
            stack.extend([q, median])
        finite = np.concatenate([np.asarray(a, float).reshape(-1) for a in stack])
        finite = finite[np.isfinite(finite)]
        if finite.size:  # robust bounds -- a single outlier must not squash every panel
            p_lo, p_hi = np.percentile(finite, [0.5, 99.5])
            lo, hi = min(lo, p_lo), max(hi, p_hi)
    # Link every regime's y-axis (matches) so the panels share ONE scale and stay locked
    # together through any zoom/pan/reset -- and seed that scale with the robust range.
    fig.update_yaxes(matches="y")
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        pad = 0.05 * (hi - lo)
        fig.update_yaxes(range=[lo - pad, hi + pad])
    fig.update_xaxes(title_text="Time", row=len(present), col=1)
    fig.update_layout(
        title=f"FEL pulse intensity -- measurement vs. model  ({cell})",
        hovermode="x unified",
        height=360 * len(present),
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
        margin=dict(l=70, r=20, t=80, b=40),
    )
    return fig


def render_seed_dir(
    seed_dir,
    out=None,
    *,
    window: int = DEFAULT_WINDOW,
    max_points: int = DEFAULT_MAX_POINTS,
    cdn: bool = False,
) -> list[Path]:
    """Write one ``<cell>__interactive.html`` per cell found under ``seed_dir``; return the paths."""
    seed_dir = Path(seed_dir)
    out = Path(out) if out is not None else seed_dir
    out.mkdir(parents=True, exist_ok=True)
    by_cell = _load(seed_dir)
    written: list[Path] = []
    for cell, regimes in by_cell.items():
        fig = _build_cell(cell, regimes, window, max_points)
        path = out / f"{cell.replace('|', '_')}__interactive.html"
        fig.write_html(path, include_plotlyjs=("cdn" if cdn else "inline"), full_html=True)
        written.append(path)
    return written
