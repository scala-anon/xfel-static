"""The train fit block: the ONLY rows a statistic fitted before the split may see.

CLAUDE.md invariant 2 -- selection, scalers and Tukey fences fit on the train block, never on the
holdout -- reduces to "everything that fits calls :func:`train_fit_block` first". One definition,
so there is one place to audit.

Split out of ``preprocessing.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

import pandas as pd

from xfel.core.config.schema import DataConfig

__all__ = ["train_fit_block"]


def _holdout_start(df: pd.DataFrame, config: DataConfig):
    """First held-out timestamp for ``df`` under the downstream per-cell split, or ``None``.

    Mirrors ``prepare_cells``/``TimeBasedSplit`` exactly: sort by index,
    ``round(len * (1 - test_fraction))``, floor 1. ``None`` when the block has no holdout at all.
    """
    df = df.sort_index()
    cut = max(int(round(len(df) * (1.0 - config.test_fraction))), 1)
    return df.index[cut] if cut < len(df) else None


def train_fit_block(
    df: pd.DataFrame, config: DataConfig, group_col: str | None = None
) -> pd.DataFrame:
    """The block anything fitted before the split may see.

    Without ``group_col`` this is the earliest ``(1 - test_fraction)`` of ``df`` by time, matching
    the union cut ``prepare_cells`` uses for its scalers.

    ⚠ WITH ``group_col`` it is narrower, and the difference is the point. ``prepare_cells`` fits on
    the UNION frame but splits PER CELL by each cell's own row count, so those boundaries diverge
    whenever cells deliver at different densities -- and a sparse cell's holdout then sits INSIDE
    the union's fit block. On the SXR corpus that is the whole of xleap era 0 (sase train + xleap
    train = 1,306,407 rows against a union cut at ~1,306,645, so the union block runs to
    ~2025-12-04 while xleap's holdout starts ~2025-10-30). Grouping takes the EARLIEST group's
    holdout start as the boundary, so no cell's held-out rows can reach a shared statistic.

    This is strictly conservative: it can only shrink the fit block, never grow it.
    """
    df = df.sort_index()
    if config.cell_safe_fit_block and group_col is not None and group_col in df.columns:
        starts = [
            start
            for _, sub in df.groupby(group_col, sort=False)
            if (start := _holdout_start(sub, config)) is not None
        ]
        if starts:
            return df.loc[df.index < min(starts)]
    cut = int(round(len(df) * (1.0 - config.test_fraction)))
    return df.iloc[: max(cut, 1)]
