"""Value REPAIR: clip into a fitted Tukey fence, cap at a fixed validity bound.

Neither function removes a row -- both return a frame of the same length with values pulled
inside a bound, plus a population report saying how many values moved. Removal lives in
:mod:`xfel.preprocess.filters`. Report the two separately; conflating them is how the target
winsorization went unnoticed.

Split out of ``preprocessing.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["clip_outliers_iqr", "apply_validity_cap"]

logger = logging.getLogger(__name__)


# --- Outlier clipping --------------------------------------------------------
def clip_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str],
    iqr_multiplier: float = 3.0,
    min_samples: int = 100,
    fit_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cap each column into ``[Q25 - k*IQR, Q75 + k*IQR]`` (Tukey fences); returns ``(df, report)``.

    Clipped, not dropped, to preserve the DatetimeIndex the leakage-safe split depends on.
    ``fit_df`` (default ``df`` itself) is the frame the fences are COMPUTED on; pass the
    pre-holdout block to keep held-out rows out of the fit (U2). Columns with fewer than
    ``min_samples`` finite values in the fit frame are left untouched.
    """
    cleaned = df.copy()
    stats_source = df if fit_df is None else fit_df
    report: dict[str, Any] = {}

    for col in columns:
        if col not in cleaned.columns:
            continue
        data = stats_source[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(data) < min_samples:
            continue

        q25, q75 = data.quantile([0.25, 0.75])
        iqr = q75 - q25
        lower = q25 - iqr_multiplier * iqr
        upper = q75 + iqr_multiplier * iqr

        out_of_fence = (cleaned[col] < lower) | (cleaned[col] > upper)
        report[col] = {
            "n_outliers": int(out_of_fence.sum()),
            "bounds": (float(lower), float(upper)),
        }
        cleaned[col] = cleaned[col].clip(lower=lower, upper=upper)

    n_clipped = sum(r["n_outliers"] for r in report.values())
    logger.info("outlier clip: capped %d values across %d columns", n_clipped, len(report))
    return cleaned, report


def apply_validity_cap(
    df: pd.DataFrame,
    columns: list[str],
    cap: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clip ``columns`` at a FIXED ABSOLUTE upper bound; returns ``(df, population_report)``.

    The counterpart to :func:`clip_outliers_iqr` for the target. The cap is a constant, never
    derived from the data, because any data-derived fence is computed on a block that excludes the
    post-shutdown regime and therefore censors exactly the rows under test (train-only p99.9 =
    3.11 mJ drops 9.3% of the sase holdout).

    The report is a *population statement* -- N and fraction affected per column -- so every table
    downstream can state what was excluded instead of silently absorbing it.
    """
    if not np.isfinite(cap):
        raise ValueError(f"validity cap must be finite; got {cap!r}")

    cleaned = df.copy()
    report: dict[str, Any] = {}
    for col in columns:
        if col not in cleaned.columns:
            continue
        finite = cleaned[col].replace([np.inf, -np.inf], np.nan).notna()
        over = (cleaned[col] > cap) & finite
        n_over = int(over.sum())
        n_finite = int(finite.sum())
        report[col] = {
            "cap": float(cap),
            "n_capped": n_over,
            "n_finite": n_finite,
            "frac_capped": (n_over / n_finite) if n_finite else 0.0,
        }
        cleaned[col] = cleaned[col].clip(upper=cap)
        logger.info(
            "validity cap %.6g on %r: capped %d/%d rows (%.4f%%)",
            cap,
            col,
            n_over,
            n_finite,
            100.0 * report[col]["frac_capped"],
        )
    return cleaned, report
