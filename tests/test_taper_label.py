"""Delivered-mode taper tagging on wide archiver rows + the use_taper fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xfel.preprocess.features import target_for
from xfel.preprocess.label.fuse import label_archiver
from xfel.preprocess.label.taper_label import (
    N_LASING_UND,
    XLEAP_DETECTED,
    add_taper_flag,
    kmatrix_from_frame,
)

# SXR frames -> the delivery gate reads the GMD, not the HXR gas detector.
_TARGET = target_for("SXR")
# SXR undulator segments (native KAct -> deterministic, no gap->K provisional consts).
_SEGS = [3400, 3450, 3500, 3550, 3600, 3650]
_KCOLS = [f"USEG:UNDS:{s}:KAct" for s in _SEGS]


def _frame(n_taper: int = 30, n_flat: int = 30) -> pd.DataFrame:
    """Interleave tapered (K climbing head->tail) and flat rows on an SXR K matrix."""
    taper = np.tile(np.array([1.00, 1.01, 1.02, 1.03, 1.04, 1.05]), (n_taper, 1))
    flat = np.tile(np.full(6, 1.0), (n_flat, 1))
    kmat = np.vstack([taper, flat])
    idx = pd.date_range("2024-07-01 00:00", periods=n_taper + n_flat, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(kmat, columns=_KCOLS, index=idx)
    frame[_TARGET] = 1.0  # above the 0.05 lasing floor everywhere
    return frame


def test_add_taper_flag_detects_taper_and_ignores_flat():
    frame = _frame(n_taper=30, n_flat=30)
    out = add_taper_flag(frame, line="SXR")
    assert out[XLEAP_DETECTED].iloc[:30].all()  # climbing K -> tapered group
    assert not out[XLEAP_DETECTED].iloc[30:].any()  # flat K -> nothing lasing
    # a full 6-undulator climb is one lasing group of 6
    assert out[N_LASING_UND].iloc[0] == 6
    assert out[N_LASING_UND].iloc[-1] == 0


def test_kmatrix_orders_upstream_to_downstream():
    km = kmatrix_from_frame(_frame(1, 0), line="SXR")
    assert list(km.columns) == [str(s) for s in _SEGS]  # ascending segment number


def test_kmatrix_raises_without_undulator_columns():
    bare = pd.DataFrame({"foo": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, tz="UTC"))
    with pytest.raises(ValueError, match="no SXR undulator columns"):
        kmatrix_from_frame(bare, line="SXR")


def test_hxr_gap_path_runs(monkeypatch):
    # HXR archives gap (mm); kmatrix must convert gap->K. Plausible gaps keep Halbach finite.
    segs = [1450, 1500, 1550, 1600, 1650, 1700]
    cols = [f"USEG:UNDH:{s}:GapAct" for s in segs]
    idx = pd.date_range("2024-07-01", periods=4, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(np.full((4, 6), 7.2), columns=cols, index=idx)
    km = kmatrix_from_frame(frame, line="HXR")
    assert km.shape == (4, 6)
    assert np.isfinite(km.to_numpy()).all()


def test_label_archiver_xleap_requires_schedule_and_taper(tmp_path):
    frame = _frame(n_taper=30, n_flat=30)
    # calendar schedules the whole window as XLEAP (desired); only the tapered rows deliver the
    # K-taper -> xleap fires there, the flat (no-taper) rows demote to sase.
    cal = tmp_path / "sxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        "2024-07-01T00:00:00-07:00,2024-07-02T00:00:00-07:00,xleap,SC-TMO\n"
    )
    out = label_archiver(frame, cal, line="SXR", use_taper=True)
    assert (out["primary_class"].iloc[:30] == "xleap").all()  # scheduled xleap + taper delivered
    assert (out["primary_class"].iloc[30:] == "sase").all()  # scheduled xleap, no taper -> sase
    assert (out["scheduled_mode"] == "xleap").all()  # raw calendar tag preserved
    assert XLEAP_DETECTED in out.columns


def test_label_archiver_taper_without_schedule_is_not_xleap(tmp_path):
    frame = _frame(n_taper=30, n_flat=30)
    # calendar says SASE; a K-taper with no xleap on the schedule must NOT become xleap
    # ("unscheduled => didn't happen") -- it stays sase.
    cal = tmp_path / "sxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        "2024-07-01T00:00:00-07:00,2024-07-02T00:00:00-07:00,sase,SC-TMO\n"
    )
    out = label_archiver(frame, cal, line="SXR", use_taper=True)
    assert (out["primary_class"] == "sase").all()  # taper alone, unscheduled -> not xleap
    assert "xleap" not in set(out["primary_class"])


def test_label_archiver_taper_off_by_default(tmp_path):
    frame = _frame(n_taper=30, n_flat=30)
    cal = tmp_path / "sxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        "2024-07-01T00:00:00-07:00,2024-07-02T00:00:00-07:00,sase,SC-TMO\n"
    )
    out = label_archiver(frame, cal, line="SXR")  # use_taper defaults False
    assert (out["primary_class"] == "sase").all()
    assert XLEAP_DETECTED not in out.columns
