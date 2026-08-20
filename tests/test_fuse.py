"""SASE-complement fusion: delivered leftover -> ``sase`` instead of ``unscheduled``.

The complement is what un-degenerates the CL stream on the March pull -- it carries the
delivered-but-not-calendar-scheduled rows into a populated ``sase`` cell. These tests pin the
leftover rule and its interaction with the special detectors (calendar physics modes, the
delivery gate, taper).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xfel.preprocess.features import target_for
from xfel.preprocess.label.fuse import SASE, SPECIAL_MODES, label_archiver

_TARGET = target_for("SXR")
_SEGS = [3400, 3450, 3500, 3550, 3600, 3650]
_KCOLS = [f"USEG:UNDS:{s}:KAct" for s in _SEGS]


def _flat_frame(n: int, *, delivered: bool = True) -> pd.DataFrame:
    """``n`` flat (non-tapered) SXR rows, all delivering (or not)."""
    kmat = np.tile(np.full(6, 1.0), (n, 1))
    idx = pd.date_range("2024-07-01 00:00", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(kmat, columns=_KCOLS, index=idx)
    frame[_TARGET] = 1.0 if delivered else 0.0  # 0.05 lasing floor
    return frame


def _cal(tmp_path, primary_class: str, *, start="2024-07-01T00:00:00-07:00"):
    """A one-row calendar CSV scheduling the whole window as ``primary_class``."""
    cal = tmp_path / "sxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        f"{start},2024-07-02T00:00:00-07:00,{primary_class},SC-TMO\n"
    )
    return cal


def test_unscheduled_delivered_rows_become_sase(tmp_path):
    # No calendar coverage at all -> every delivered row would be ``unscheduled`` without the
    # complement; with it they all become ``sase``.
    frame = _flat_frame(10)
    empty_cal = tmp_path / "sxr_classified_all.csv"
    empty_cal.write_text("start,end,primary_class,calendar\n")
    out = label_archiver(frame, empty_cal, line="SXR")
    assert (out["primary_class"] == SASE).all()
    assert (out["scheduled_mode"] == "unscheduled").all()  # raw calendar tag preserved


def test_complement_off_leaves_unscheduled(tmp_path):
    frame = _flat_frame(10)
    empty_cal = tmp_path / "sxr_classified_all.csv"
    empty_cal.write_text("start,end,primary_class,calendar\n")
    out = label_archiver(frame, empty_cal, line="SXR", sase_complement=False)
    assert (out["primary_class"] == "unscheduled").all()  # the old, stream-collapsing behavior


def test_complement_does_not_resurrect_not_delivering(tmp_path):
    # Undelivered rows are gated to not_delivering; the complement gates on ``delivered`` so it
    # must leave them alone (not sweep them into sase).
    frame = _flat_frame(6, delivered=False)
    out = label_archiver(frame, _cal(tmp_path, "sase"), line="SXR")
    assert (out["primary_class"] == "not_delivering").all()


def test_complement_preserves_special_calendar_modes(tmp_path):
    # A calendar physics-special mode (harmonic) is delivered -> must survive the complement.
    frame = _flat_frame(6)
    out = label_archiver(frame, _cal(tmp_path, "harmonic"), line="SXR")
    assert (out["primary_class"] == "harmonic").all()


def test_complement_folds_operational_calendar_tags(tmp_path):
    # machine_dev / setup_tune are operational, not special: delivered rows fold into sase
    # (the "SASE is the leftover" reading).
    for tag in ("machine_dev", "setup_tune"):
        out = label_archiver(_flat_frame(4), _cal(tmp_path, tag), line="SXR")
        assert (out["primary_class"] == SASE).all(), tag


def test_complement_keeps_xleap_when_taper_on(tmp_path):
    # In a scheduled-xleap shift, taper-confirmed rows are special (the complement must not
    # overwrite them); the flat no-taper rows demote to sase -- both survive the complement.
    taper = np.tile(np.array([1.00, 1.01, 1.02, 1.03, 1.04, 1.05]), (5, 1))
    flat = np.tile(np.full(6, 1.0), (5, 1))
    kmat = np.vstack([taper, flat])
    idx = pd.date_range("2024-07-01 00:00", periods=10, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(kmat, columns=_KCOLS, index=idx)
    frame[_TARGET] = 1.0
    out = label_archiver(frame, _cal(tmp_path, "xleap"), line="SXR", use_taper=True)
    assert (out["primary_class"].iloc[:5] == "xleap").all()  # scheduled xleap + taper delivered
    assert (out["primary_class"].iloc[5:] == SASE).all()  # scheduled xleap, no taper -> sase


def _cal_tagged(tmp_path, calendar_tag: str):
    """A one-row SASE calendar covering the window, tagged ``calendar_tag`` (drives machine)."""
    cal = tmp_path / "sxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        f"2024-07-01T00:00:00-07:00,2024-07-02T00:00:00-07:00,sase,{calendar_tag}\n"
    )
    return cal


def test_pin_machine_overrides_unreliable_calendar_prefix(tmp_path):
    # The 2026 bug: the shift is NC-tagged in the calendar though the line is physically SC.
    # Legacy (machine=None) trusts the prefix -> machine=NC -> select_cell_rows(machine==SC)
    # silently drops every row. Pinning machine="SC" makes the calendar supply MODE only.
    frame = _flat_frame(10)
    cal = _cal_tagged(tmp_path, "NC-TMO")

    legacy = label_archiver(frame, cal, line="SXR")
    assert (legacy["machine"] == "NC").all()  # calendar-derived, would be dropped from the SC cell

    pinned = label_archiver(frame, cal, line="SXR", machine="SC")
    assert (pinned["machine"] == "SC").all()  # corpus identity wins; rows survive
    assert (pinned["primary_class"] == SASE).all()  # mode labeling unaffected


def test_pin_machine_recovers_calendar_gap_rows(tmp_path):
    # Rows past the calendar's coverage are "unknown" under the legacy tag (also dropped); pinning
    # keeps them in the corpus machine so the full span reaches the cell.
    frame = _flat_frame(10)
    empty_cal = tmp_path / "sxr_classified_all.csv"
    empty_cal.write_text("start,end,primary_class,calendar\n")

    legacy = label_archiver(frame, empty_cal, line="SXR")
    assert (legacy["machine"] == "unknown").all()

    pinned = label_archiver(frame, empty_cal, line="SXR", machine="SC")
    assert (pinned["machine"] == "SC").all()


def test_special_modes_membership():
    # Guard the set: the positive detectors + calendar physics modes are special; the
    # operational/uncertain tags are not (so they fold into sase).
    assert {"xleap", "self_seed", "phase_shift"} <= SPECIAL_MODES
    assert {"two_color", "two_bunch", "fresh_slice", "harmonic"} <= SPECIAL_MODES
    assert "not_delivering" in SPECIAL_MODES
    assert not ({"machine_dev", "setup_tune", "unscheduled", "sase"} & SPECIAL_MODES)
