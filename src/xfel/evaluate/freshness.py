"""Matched-freshness baselines, era/run slicing, and the block bootstrap.

WHY THIS MODULE EXISTS. The 2026-08-09 audit killed a headline claim ("the refit GBT beats target
history on xleap, +0.144") for one reason: **the baseline was untuned and its window was mislabelled
in TIME.** A 500-row window is ~46 min on sase but a median 123 min / p90 ~5 days on xleap, because
delivery is sparse there. Beating a stale reference proved nothing. The lesson, stated as code:

    A BASELINE IS A CLAIM. Give the baseline family the same tuning freedom as the model, and
    always report what a window means in TIME on the cell being scored.

So the reference this module makes cheapest to reach for is the **blocked level**: the mean of the
exact same ``window`` labels a rolling refit consumed, held for the exact same ``refit_every`` rows.
Nothing fresher, nothing staler -- it isolates "did the controls add anything beyond the level of
the refit's own label window?" from "did the refit see more recent labels?". On sase in-era that
margin is +0.004 (i.e. nothing); on xleap it is +0.315.

EVERYTHING HERE IS A FUNCTION OF ``(ts_ns, y_true)`` PLUS A PREDICTION VECTOR. No model, no corpus,
no fitting. That is deliberate: it means era splits, cap sensitivity, baseline retuning and
significance are all FREE from the per-row npz dumps, and can be redone without touching the
cluster. Dump the full trace; decide the slicing later.

Units: pass whatever units you like -- R^2 is invariant under an affine target transform, and
RMSE/MAE/median-AE come back in the units you passed. Convert to mJ before reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "LCLS_RUNS",
    "RunPeriod",
    "blocked_level",
    "bootstrap_delta_r2",
    "cap_arrays",
    "common_mask",
    "era_labels",
    "era_windows",
    "format_era_windows",
    "metric_set",
    "persistence",
    "rolling_mean",
    "run_labels",
    "window_span_minutes",
]


# --- metrics -----------------------------------------------------------------
def metric_set(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """``{r2, rmse, mae, medae, n}`` over rows finite in BOTH vectors.

    All four are emitted together on purpose. R^2 and RMSE are tail-sensitive; MAE and median-AE
    are not. Reporting the robust pair beside them makes any tail dependence *visible* rather than
    load-bearing -- which matters here because the target's tail is exactly what prep was censoring.
    """
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y, p = np.asarray(y_true, float)[ok], np.asarray(y_pred, float)[ok]
    if y.size == 0:
        return {
            "r2": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "medae": float("nan"),
            "n": 0,
        }
    err = p - y
    mse = float(np.mean(err**2))
    var = float(np.var(y))
    return {
        "r2": float(1.0 - mse / var) if var > 0 else float("nan"),
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(err))),
        "medae": float(np.median(np.abs(err))),
        "n": int(y.size),
    }


def common_mask(*preds: np.ndarray) -> np.ndarray:
    """Rows finite in EVERY prediction vector -- the only fair comparison set.

    Arms cold-start at different rows (``fit_rolling`` leaves ``[0, window)`` NaN, persistence
    leaves row 0, a w=200 rolling mean leaves 200 rows). Scoring each arm on its own coverage
    silently compares them on different populations -- and since the early holdout is the
    contiguous, uncensored, *harder* era, that difference is not neutral. Always intersect first.
    """
    if not preds:
        raise ValueError("common_mask needs at least one prediction vector")
    mask = np.isfinite(np.asarray(preds[0], float))
    for p in preds[1:]:
        arr = np.asarray(p, float)
        if arr.shape != mask.shape:
            raise ValueError(
                f"prediction vectors must be the same length; got {arr.shape} vs {mask.shape}"
            )
        mask &= np.isfinite(arr)
    return mask


# --- matched-freshness baselines ---------------------------------------------
def blocked_level(y: np.ndarray, *, window: int, refit_every: int) -> np.ndarray:
    """THE matched-information reference: mean of the same labels a rolling refit consumed.

    Mirrors ``fit_rolling``/``rolling_gbt_quantiles`` exactly -- same block starts, same held
    horizon, same cold-start NaN over ``[0, window)`` -- but predicts the *mean* of the trailing
    window instead of fitting a model to it. Any margin over this is skill the CONTROLS supplied,
    because the label information available to the two is identical by construction.

    This is the project's standard reference. A fixed-window rolling mean is not: it is fresher or
    staler than the refit depending on the cell's delivery density, which is what made the xleap
    comparison meaningless.
    """
    y = np.asarray(y, float)
    if window <= 0 or refit_every <= 0:
        raise ValueError(f"window and refit_every must be positive; got {window}, {refit_every}")
    out = np.full(len(y), np.nan)
    for t in range(window, len(y), refit_every):
        block = y[t - window : t]
        stop = min(t + refit_every, len(y))
        finite = block[np.isfinite(block)]
        out[t:stop] = float(np.mean(finite)) if finite.size else np.nan
    return out


def rolling_mean(y: np.ndarray, w: int) -> np.ndarray:
    """Causal trailing mean of the previous ``w`` labels; ``[0, w)`` is NaN.

    A *tuned family* member -- always sweep w and report the best, because handing the model a
    tuning budget the baseline does not get is how claim D died.
    """
    y = np.asarray(y, float)
    if w <= 0:
        raise ValueError(f"window must be positive; got {w}")
    n = len(y)
    out = np.full(n, np.nan)
    if n <= w:
        return out
    # csum[k] = sum of y[0:k] (NaN treated as absent), cnt[k] = how many of those were finite.
    csum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(y, nan=0.0))])
    cnt = np.concatenate([[0], np.cumsum(np.isfinite(y).astype(np.int64))])
    tot = csum[w:n] - csum[0 : n - w]  # sum over y[i-w:i] for i in [w, n)
    num = cnt[w:n] - cnt[0 : n - w]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[w:] = np.where(num > 0, tot / np.maximum(num, 1), np.nan)
    return out


def persistence(y: np.ndarray) -> np.ndarray:
    """Last observed label carried forward one row; row 0 is NaN.

    ⚠ Report this in every table, prominently. Where a low-latency intensity readback exists,
    persistence scores R^2 0.95-0.97 on both cells and beats every model in this project. The
    surrogate's niche is horizons and latencies where that readback is NOT available; a write-up
    that buries this is overclaiming.
    """
    y = np.asarray(y, float)
    out = np.full(len(y), np.nan)
    out[1:] = y[:-1]
    return out


def window_span_minutes(ts_ns: np.ndarray, window: int) -> dict[str, float]:
    """What ``window`` rows actually MEAN in wall-clock time on this cell: median/p90/max minutes.

    The single check that would have caught the dead claim D. Sparse delivery makes a fixed row
    count span wildly different durations per cell, so a row-count window is not a time window and
    must never be described as one ("the 42-min rolling mean" was 123 min median / ~5 d p90 on
    xleap).
    """
    ts = np.sort(np.asarray(ts_ns, dtype="int64"))
    if len(ts) <= window:
        return {"median_min": float("nan"), "p90_min": float("nan"), "max_min": float("nan")}
    spans = (ts[window:] - ts[:-window]) / 1e9 / 60.0
    return {
        "median_min": float(np.median(spans)),
        "p90_min": float(np.percentile(spans, 90)),
        "max_min": float(np.max(spans)),
    }


# --- slicing: eras (data-driven) and runs (calendar-driven) ------------------
def era_labels(ts_ns: np.ndarray, gap_days: float = 30.0) -> np.ndarray:
    """Integer era id per row; a new era starts wherever the delivery gap exceeds ``gap_days``.

    Not a tuned knob: corpus gaps jump 12.0 d -> 30.5 d with nothing between, and inside the
    holdout every threshold from 14 to 45 days yields the same 2-era cut on both cells.
    """
    ts = np.asarray(ts_ns, dtype="int64")
    order = np.argsort(ts)
    lab = np.empty(len(ts), dtype=int)
    gaps = np.diff(ts[order]) / 1e9 / 86400.0
    lab[order] = np.concatenate([[0], np.cumsum(gaps > gap_days)])
    return lab


def era_windows(ts_ns: np.ndarray, gap_days: float = 30.0) -> list[dict[str, object]]:
    """Per-era ``{era, start, end, days, n}`` -- what each era MEANS in calendar time on this cell.

    Exists because of audit finding S1a: the holdout split is per-cell by ROW COUNT, so "era 0"
    does not denote the same period on different cells (sase era 0 is ~12 days, xleap era 0 is
    ~5 weeks). Any table that puts two cells' era-0 numbers side by side must therefore state each
    cell's window dates and duration -- this is the one place that computes them.
    ``start``/``end`` are ISO dates (UTC -- npz ``ts_ns`` is UTC, so up to 8 h off Pacific; see
    :func:`run_labels` for why that matters near run boundaries).
    """
    ts = np.asarray(ts_ns, dtype="int64")
    lab = era_labels(ts, gap_days)
    out: list[dict[str, object]] = []
    for era in sorted(set(lab.tolist())):
        sel = lab == era
        t = ts[sel]
        t0, t1 = int(t.min()), int(t.max())
        out.append(
            {
                "era": int(era),
                "start": str(np.datetime64(t0, "ns").astype("datetime64[D]")),
                "end": str(np.datetime64(t1, "ns").astype("datetime64[D]")),
                "days": float((t1 - t0) / 1e9 / 86400.0),
                "n": int(sel.sum()),
            }
        )
    return out


def format_era_windows(ts_ns: np.ndarray, gap_days: float = 30.0) -> str:
    """One printable line of :func:`era_windows` -- for every table that shows per-era columns."""
    return " | ".join(
        f"era {w['era']}: {w['start']}..{w['end']} ({w['days']:.1f} d, {w['n']:,} rows)"
        for w in era_windows(ts_ns, gap_days)
    )


@dataclass(frozen=True)
class RunPeriod:
    """One LCLS run period, with the accelerator that served it."""

    name: str
    start: str  # ISO date, inclusive
    end: str  # ISO date, exclusive
    machine: str  # "SC" | "Cu" -- see the PROVENANCE warning on LCLS_RUNS


# PROVENANCE / STATUS -- read before using the ``machine`` field for anything.
#
# Dates and machines are read off the LCLS per-run FEL parameter sheets in
# ``.claude/docs/lcls-run-params/``. Those sheets are "PROJECTED Run N parameters", i.e. plans, NOT
# delivered-performance records. The Run 26 copper attribution is strongly consistent with our raw
# data (era-0 max < 0.86 mJ matches the SC SXU envelope <=0.5; post-restart p90 4.28 mJ matches the
# Cu SXU curve topping ~4.3; the beam-code-2 L1 RF columns go dark 2024-05 and return exactly at
# Run 26) but it remains CIRCUMSTANTIAL.
#
# ⛔ DO NOT use ``machine`` to relabel anything -- not ``pin_machine``, not a cell tag -- until a
# human confirms "was the 2026 SXR beam the copper linac?". It is here to SLICE and to LABEL PLOTS,
# which is safe and reversible, and to make the machine-swap hypothesis testable.
#
# Run 24 is deliberately absent: its dates were not established, and guessing them would put a
# fabricated boundary into the corpus walk-forward.
LCLS_RUNS: tuple[RunPeriod, ...] = (
    RunPeriod("Run 25", "2025-09-01", "2026-03-01", "SC+Cu"),
    RunPeriod("Run 26", "2026-03-01", "2026-08-01", "Cu"),
    RunPeriod("Run 27", "2026-09-01", "2027-06-01", "Cu"),
)


def run_labels(ts_ns: np.ndarray, runs: tuple[RunPeriod, ...] = LCLS_RUNS) -> np.ndarray:
    """Run name per row (``""`` where no listed run covers it).

    For the SXR holdout this cut is INSENSITIVE to the exact Run 25/26 boundary date: the corpus
    has no delivered rows between 2026-01 and 2026-04, so any boundary inside that gap produces the
    same partition -- which is also why it agrees with :func:`era_labels` here. That agreement is
    worth asserting rather than assuming; it will NOT hold corpus-wide, where a machine change
    without a delivery gap is exactly the case the gap heuristic cannot see.

    ⚠ TIMEZONE. The npz dumps carry ``ts_ns`` from ``DatetimeIndex.values``, which converts a
    tz-aware corpus index (this one is ``US/Pacific``) to **UTC**, while the boundary dates above
    are plain calendar dates. The two therefore differ by up to 8 hours. That is immaterial for the
    SXR holdout, whose Run 25/26 boundary sits inside a months-long delivery gap, but it is NOT
    automatically safe for the corpus walk-forward: any run boundary that falls within 8 hours of
    delivered rows needs the offset resolved explicitly before the split is trusted.
    """
    ts = np.asarray(ts_ns, dtype="int64")
    out = np.full(len(ts), "", dtype=object)
    for period in runs:
        lo = np.datetime64(period.start, "ns").astype("int64")
        hi = np.datetime64(period.end, "ns").astype("int64")
        out[(ts >= lo) & (ts < hi)] = period.name
    return np.asarray(out)


# --- censoring sensitivity ---------------------------------------------------
def cap_arrays(
    y_true: np.ndarray, y_pred: np.ndarray, cap: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Clip truth AND prediction at ``cap`` (``None`` = untouched), for cap-sensitivity tables.

    Applied to both vectors because a cap is a statement about the *validity range of the
    instrument*, not a handicap on one arm: above the cap the reading is not trusted, so neither a
    measurement nor a prediction there should carry error weight.

    ⚠ This is a post-hoc SENSITIVITY, never a prep decision. Clipping in prep is the bug this whole
    rerun exists to undo, and a cap fitted on a data block is the same bug wearing a quantile
    (train-only p99.9 = 3.11 mJ would drop 9.35% of the sase holdout, because the post-restart
    regime is out of the fit block's range by construction). The conclusion must be invariant
    across the cap grid; if it is not, THAT is the finding and it gets reported, not tuned away.
    """
    if cap is None:
        return np.asarray(y_true, float), np.asarray(y_pred, float)
    if not np.isfinite(cap):
        raise ValueError(f"cap must be finite or None; got {cap!r}")
    return np.minimum(np.asarray(y_true, float), cap), np.minimum(np.asarray(y_pred, float), cap)


# --- significance ------------------------------------------------------------
def bootstrap_delta_r2(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    block: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Moving-block bootstrap on ``R^2(a) - R^2(b)``; returns the CI and ``P(delta <= 0)``.

    Blocks, not rows, because 1 Hz FEL rows are heavily autocorrelated and an iid bootstrap would
    report a CI several times too narrow. Sweep ``block`` over {200, 500, 1000} and require the CI
    to exclude zero at EVERY size before saying "clearly beats" -- that rule is fixed in the job
    spec ahead of the run, so it cannot be relaxed after seeing the numbers.

    Both arms are scored on the same rows (intersect with :func:`common_mask` first, which this
    does defensively) and resampled with the SAME block indices, so the pairing is preserved.
    """
    mask = common_mask(pred_a, pred_b) & np.isfinite(np.asarray(y, float))
    yv = np.asarray(y, float)[mask]
    a = np.asarray(pred_a, float)[mask]
    b = np.asarray(pred_b, float)[mask]
    n = len(yv)
    if n <= block:
        return {
            "delta": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "p_le_zero": float("nan"),
            "n": int(n),
            "block": int(block),
        }

    def _r2(yy: np.ndarray, pp: np.ndarray) -> float:
        var = float(np.var(yy))
        return float(1.0 - np.mean((pp - yy) ** 2) / var) if var > 0 else float("nan")

    observed = _r2(yv, a) - _r2(yv, b)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts_pool = n - block + 1
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, starts_pool, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        yy = yv[idx]
        deltas[i] = _r2(yy, a[idx]) - _r2(yy, b[idx])
    finite = deltas[np.isfinite(deltas)]
    return {
        "delta": float(observed),
        "lo": float(np.percentile(finite, 2.5)) if finite.size else float("nan"),
        "hi": float(np.percentile(finite, 97.5)) if finite.size else float("nan"),
        "p_le_zero": float(np.mean(finite <= 0.0)) if finite.size else float("nan"),
        "n": int(n),
        "block": int(block),
    }
