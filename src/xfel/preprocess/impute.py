"""Mean-imputation of residual feature NaN, in SCALED space.

The coverage-honest v2 puller leaves genuine NaN where a feature PV was unarchived for a span
(``SIOC:SYS0:ML00:CALC038`` is dark in 2022-03; the beam-code-2 L1 columns across 2024-05..2026-05)
rather than zero-filling like v1. ``FELDataset`` rejects non-finite inputs outright, so something
must fill them or no model can be built on the v2 corpus at all.

⚠ **This runs AFTER scaling, and that is what makes it leakage-safe.** Inputs use a standard
scaler whose ``offset`` IS the train-block mean, so ``0.0`` in scaled space is exactly the train
mean -- a neutral fill that no held-out row contributed to. Filling ``0.0`` in RAW space would
instead inject a physically meaningless value; filling the column mean in raw space would compute
a statistic over the holdout. Neither is acceptable.

⚠ The TARGET is never imputed. Its NaN rows are the ``not_delivering`` class, already removed by
per-cell selection; inventing a label is not a repair.

Split out 2026-08-18. ``prepare.prepare_cells`` has carried this logic inline since 2026-08-11;
the single-cell path (``build_cell_dataset`` / ``kfold_report``) did NOT, so ``xfel train`` failed
on the v2 corpus with "FELDataset inputs contain 5598 non-finite value(s)". This module is the one
definition both paths now call.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["impute_scaled_feature_nan"]

logger = logging.getLogger(__name__)


def impute_scaled_feature_nan(
    df: pd.DataFrame, input_cols: list[str]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill non-finite values in ``input_cols`` with ``0.0``; return ``(df, report)``.

    ``df`` must already be standard-scaled on those columns -- see the module docstring for why.
    ``+/-inf`` is treated as missing alongside NaN: it is equally unusable downstream and equally
    a signal that a PV was not archived.

    The report is a POPULATION statement (``n_imputed``, ``n_rows``, ``frac_imputed``, and the
    per-column counts), so a run can say what it filled instead of silently absorbing it. An empty
    ``per_column`` means nothing was imputed -- never that imputation did not run.
    """
    present = [c for c in input_cols if c in df.columns]
    if not present:
        return df, {"n_imputed": 0, "n_rows": len(df), "frac_imputed": 0.0, "per_column": {}}

    out = df.copy()
    # np.nan, not pd.NA: these are float columns, and pd.NA produces an object/NAType block that
    # cannot be cast back to float64. Matches the idiom in xfel.preprocess.clipping.
    block = out.loc[:, present].replace([np.inf, -np.inf], np.nan)
    missing = block.isna()
    n_bad = int(missing.to_numpy().sum())

    per_column = {c: int(n) for c, n in missing.sum().items() if n}
    report: dict[str, Any] = {
        "n_imputed": n_bad,
        "n_rows": int(len(out)),
        "frac_imputed": (n_bad / (len(out) * len(present))) if len(out) and present else 0.0,
        "per_column": dict(sorted(per_column.items(), key=lambda kv: -kv[1])),
    }
    if n_bad:
        out[present] = block.astype("float64").fillna(0.0)
        worst = list(report["per_column"].items())[:5]
        logger.info(
            "imputed %d non-finite feature cell(s) to the scaled mean across %d column(s); worst: %s",
            n_bad,
            len(per_column),
            worst,
        )
    return out, report
