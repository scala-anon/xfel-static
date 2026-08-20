"""Backward-fill injection of a re-pulled archiver frame onto the feature timeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from xfel.preprocess.label.inject import inject_archiver_pvs

_PV = "XTAL:UNDH:2850:OUT_LMTSW_MPS"


def _base(n: int = 6, freq: str = "min", tz: str = "US/Pacific") -> pd.DataFrame:
    idx = pd.date_range("2024-07-01 00:00", periods=n, freq=freq, tz=tz)
    return pd.DataFrame({"feat": np.arange(n, dtype=float)}, index=idx)


def test_backward_fill_holds_last_value():
    base = _base(4, freq="min")
    # device sample only at t0 and t2 -> t1 holds t0's value, t3 holds t2's value
    extra = pd.DataFrame(
        {_PV: [1.0, 0.0]},
        index=pd.DatetimeIndex([base.index[0], base.index[2]]),
    )
    out = inject_archiver_pvs(base, extra, tolerance="10min")
    assert list(out[_PV]) == [1.0, 1.0, 0.0, 0.0]
    assert list(out["feat"]) == [0.0, 1.0, 2.0, 3.0]  # base columns + order preserved


def test_no_lookahead_before_first_sample_is_nan():
    base = _base(3, freq="min")
    # first device sample lands at t1 -> t0 has no prior sample -> NaN
    extra = pd.DataFrame({_PV: [1.0]}, index=pd.DatetimeIndex([base.index[1]]))
    out = inject_archiver_pvs(base, extra, tolerance="10min")
    assert np.isnan(out[_PV].iloc[0])
    assert list(out[_PV].iloc[1:]) == [1.0, 1.0]


def test_tolerance_bounds_the_carry():
    base = _base(3, freq="h")  # hourly rows
    extra = pd.DataFrame({_PV: [1.0]}, index=pd.DatetimeIndex([base.index[0]]))
    # 30-min tolerance: only the row at t0 gets the value; +1h and +2h exceed it -> NaN
    out = inject_archiver_pvs(base, extra, tolerance="30min")
    assert out[_PV].iloc[0] == 1.0
    assert out[_PV].iloc[1:].isna().all()


def test_tz_naive_repull_is_localized_utc():
    base = _base(2, freq="min", tz="US/Pacific")
    # naive index (as a raw meme pull lands) at the same instants, expressed in UTC
    utc = base.index.tz_convert("UTC").tz_localize(None)
    extra = pd.DataFrame({_PV: [1.0, 0.0]}, index=utc)
    out = inject_archiver_pvs(base, extra, tolerance="1min")
    assert list(out[_PV]) == [1.0, 0.0]


def test_empty_or_none_extra_is_noop():
    base = _base(3)
    assert inject_archiver_pvs(base, None).equals(base)
    empty = pd.DataFrame({_PV: []}, index=pd.DatetimeIndex([], tz="US/Pacific"))
    assert inject_archiver_pvs(base, empty).equals(base)


def test_existing_columns_not_overwritten_by_default():
    base = _base(3)
    extra = pd.DataFrame({"feat": [9.0, 9.0, 9.0]}, index=base.index)
    out = inject_archiver_pvs(base, extra)  # columns=None -> only new cols injected
    assert list(out["feat"]) == [0.0, 1.0, 2.0]
