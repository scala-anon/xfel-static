"""Leakage-safe time-based train/test split.

Archiver snapshots are ~1 Hz and heavily autocorrelated: a random split leaks near-duplicate
neighbours across the boundary and inflates the score. Chronological holdout with an ``embargo``
gap avoids this; every test timestamp ends up strictly greater than every train timestamp.
provenance: replaces the random ``train_test_split`` in LCLS_FEL_modeling and
lume-continual-learning (CLAUDE.md 5).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

__all__ = ["TimeBasedSplit", "TimeKFold"]


def _order_by_time(df: pd.DataFrame, time_col: str | None) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``df`` sorted ascending in time plus the aligned time Series.

    ``time_col=None`` uses the ``DatetimeIndex``; otherwise the named column is the time axis.
    """
    if time_col is None:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("time_col=None requires a DatetimeIndex on df")
        ordered = df.sort_index()
        return ordered, pd.Series(ordered.index, index=ordered.index)
    if time_col not in df.columns:
        raise KeyError(f"time_col {time_col!r} not in columns")
    ordered = df.sort_values(time_col)
    return ordered, ordered[time_col]


@dataclass(frozen=True)
class TimeBasedSplit:
    """Chronological holdout: last ``test_fraction`` is test, with an ``embargo`` gap.

    ``embargo`` is any pandas-parseable duration; rows in the gap are dropped so the split leaks
    no near-duplicate.
    """

    test_fraction: float = 0.2
    embargo: str = "0s"

    def __post_init__(self) -> None:
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError(f"test_fraction must be in (0, 1), got {self.test_fraction}")
        pd.Timedelta(self.embargo)  # validate eagerly

    def _order(self, df: pd.DataFrame, time_col: str | None) -> tuple[pd.DataFrame, pd.Series]:
        """Sort ``df`` ascending in time (see :func:`_order_by_time`)."""
        return _order_by_time(df, time_col)

    def split(
        self, df: pd.DataFrame, time_col: str | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split ``df`` into ``(train, test)`` chronologically; raises on an empty test block."""
        if len(df) == 0:
            raise ValueError("cannot split an empty DataFrame")

        ordered, times = self._order(df, time_col)
        n_test = int(round(len(ordered) * self.test_fraction))
        if n_test < 1:
            raise ValueError(
                f"test_fraction={self.test_fraction} yields 0 test rows for {len(ordered)} samples"
            )
        split_at = len(ordered) - n_test

        train = ordered.iloc[:split_at]
        test = ordered.iloc[split_at:]
        train_times = times.iloc[:split_at]

        embargo = pd.Timedelta(self.embargo)
        if embargo > pd.Timedelta(0) and len(test) and len(train):
            test_start = times.iloc[split_at]
            keep = train_times < (test_start - embargo)
            train = train.loc[keep.to_numpy()]

        return train, test


@dataclass(frozen=True)
class TimeKFold:
    """Forward-chaining (expanding-window) time cross-validation into ``n_splits`` folds.

    Yields an error distribution rather than the single holdout's one noisy future-block R^2
    (CLAUDE.md 4). Rows are cut into ``n_splits + 1`` blocks; fold ``i`` trains on the first ``i``,
    tests on block ``i + 1`` (last fold absorbs the remainder), dropping train rows within
    ``embargo`` of its test start.
    """

    n_splits: int = 5
    embargo: str = "0s"

    def __post_init__(self) -> None:
        if self.n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {self.n_splits}")
        pd.Timedelta(self.embargo)  # validate eagerly

    def split(
        self, df: pd.DataFrame, time_col: str | None = None
    ) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
        """Yield ``(train, test)`` per fold; raises if ``len(df) < n_splits + 1``."""
        if len(df) < self.n_splits + 1:
            raise ValueError(
                f"need >= {self.n_splits + 1} rows for {self.n_splits} folds, got {len(df)}"
            )
        ordered, times = _order_by_time(df, time_col)
        n = len(ordered)
        block = n // (self.n_splits + 1)
        embargo = pd.Timedelta(self.embargo)

        for i in range(1, self.n_splits + 1):
            train_end = block * i
            # Final fold's test runs to the end, absorbing the remainder.
            test_end = n if i == self.n_splits else block * (i + 1)
            train = ordered.iloc[:train_end]
            test = ordered.iloc[train_end:test_end]
            if embargo > pd.Timedelta(0) and len(test) and len(train):
                test_start = times.iloc[train_end]
                keep = times.iloc[:train_end] < (test_start - embargo)
                train = train.loc[keep.to_numpy()]
            yield train, test
