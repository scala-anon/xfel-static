"""Leakage-safety tests for the time-based train/test split."""

from __future__ import annotations

import pandas as pd
import pytest

from xfel.preprocess.split import TimeBasedSplit


def _frame(n: int = 100, freq: str = "1min") -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="US/Pacific")
    return pd.DataFrame({"x": range(n), "t": idx}, index=idx)


def test_split_is_leakage_safe_on_index():
    train, test = TimeBasedSplit(test_fraction=0.25).split(_frame(), time_col=None)
    assert train.index.max() < test.index.min()


def test_split_is_leakage_safe_on_time_column():
    df = _frame().reset_index(drop=True)  # drop DatetimeIndex; split on the "t" column
    train, test = TimeBasedSplit(test_fraction=0.25).split(df, time_col="t")
    assert train["t"].max() < test["t"].min()


def test_test_fraction_sizing():
    train, test = TimeBasedSplit(test_fraction=0.2).split(_frame(100), time_col=None)
    assert len(test) == 20
    assert len(train) == 80


def test_embargo_removes_the_gap_rows():
    df = _frame(100, freq="1min")
    no_gap = TimeBasedSplit(test_fraction=0.2, embargo="0s").split(df, time_col=None)
    gapped_train, gapped_test = TimeBasedSplit(test_fraction=0.2, embargo="5min").split(
        df, time_col=None
    )
    # Same test block, but the 5 train rows within 5 min of the boundary are dropped.
    assert len(gapped_test) == len(no_gap[1])
    assert len(gapped_train) == len(no_gap[0]) - 5
    # Embargo strictly widens the gap between train end and test start.
    assert gapped_test.index.min() - gapped_train.index.max() > pd.Timedelta("5min")


def test_unsorted_input_is_ordered_before_splitting():
    df = _frame(50).sample(frac=1.0, random_state=0)  # shuffle rows
    train, test = TimeBasedSplit(test_fraction=0.2).split(df, time_col=None)
    assert train.index.max() < test.index.min()


def test_bad_fraction_and_empty_frame_raise():
    with pytest.raises(ValueError):
        TimeBasedSplit(test_fraction=0.0)
    with pytest.raises(ValueError):
        TimeBasedSplit(test_fraction=0.2).split(_frame(0), time_col=None)
