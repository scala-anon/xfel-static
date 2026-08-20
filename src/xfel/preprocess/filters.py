"""Row REMOVAL: the only two places preprocessing drops a row.

Everything else in this pillar repairs values in place (see :mod:`xfel.preprocess.clipping`).
Keeping removal in its own module is the point: "repair vs removal" is the most misread
distinction in the pipeline, and a reader should be able to see the complete removal surface
in one file.

Split out of ``preprocessing.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

import logging

import pandas as pd

from xfel.core.config.schema import FilterBounds

__all__ = ["dataset_filter", "apply_exclusion_windows"]

logger = logging.getLogger(__name__)


# --- Physics-based filtering -------------------------------------------------
def dataset_filter(dataset: pd.DataFrame, filter_bounds: list[FilterBounds]) -> pd.DataFrame:
    """Keep rows satisfying every ``FilterBounds`` (``min_val < col < max_val``, either side optional).

    Bounds on absent columns are skipped with a warning, never fatal.
    """
    if not filter_bounds:
        return dataset

    condition = pd.Series(True, index=dataset.index)
    for bound in filter_bounds:
        if bound.column not in dataset.columns:
            logger.warning("Filter column %r not in data, skipping", bound.column)
            continue
        if bound.min_val is not None:
            condition &= dataset[bound.column] > bound.min_val
        if bound.max_val is not None:
            condition &= dataset[bound.column] < bound.max_val

    kept = int(condition.sum())
    logger.info("dataset_filter: kept %d / %d rows", kept, len(dataset))
    return dataset[condition]


# --- Exclusion windows -------------------------------------------------------
def apply_exclusion_windows(
    df: pd.DataFrame,
    windows: list[tuple[str, str]],
    tz: str = "US/Pacific",
) -> pd.DataFrame:
    """Drop rows whose DatetimeIndex falls inside any ``[start, end]`` window (parsed in ``tz``)."""
    if not windows:
        return df

    mask = pd.Series(False, index=df.index)
    for start_raw, end_raw in windows:
        start = pd.Timestamp(start_raw, tz=tz)
        end = pd.Timestamp(end_raw, tz=tz)
        mask |= (df.index >= start) & (df.index <= end)

    result = df[~mask]
    logger.info("exclusion windows: removed %d rows", int(mask.sum()))
    return result
