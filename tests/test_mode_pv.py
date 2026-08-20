"""Delivered-mode tagging from the undulator mode-state PV + the use_mode_pv fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xfel.preprocess.features import target_for
from xfel.preprocess.label.fuse import label_archiver
from xfel.preprocess.label.mode_pv import (
    ABSENT,
    MODE_PV_CLASS,
    MODE_PV_STATE,
    SASE_CONFIRMED,
    SEEDING_INSERTED,
    add_mode_pv_flags,
    enum_map_for,
    has_mode_pv,
    mode_pv_for,
)

_TARGET = target_for("SXR")
_SXR_PV = "MPS:UNDS:3500:SXRSS_MODE"


def _frame(codes: list[int], *, delivered: bool = True) -> pd.DataFrame:
    """SXR frame carrying the mode-state enum column and a delivery target."""
    idx = pd.date_range("2024-07-01 00:00", periods=len(codes), freq="min", tz="US/Pacific")
    frame = pd.DataFrame({_SXR_PV: codes}, index=idx)
    frame[_TARGET] = 1.0 if delivered else 0.0  # 0.05 lasing floor
    return frame


def test_mode_pv_name_and_enum_lookup():
    assert mode_pv_for("sxr") == _SXR_PV
    assert mode_pv_for("HXR") == "MPS:UNDH:2850:HXRSS_MODE"
    assert enum_map_for("SXR")[2] == ("Seeded Mode", "self_seed")
    with pytest.raises(KeyError):
        mode_pv_for("FACET")


def test_decode_sxr_enum_to_classes():
    # 0 Undefined, 1 SASE, 2 Seeded, 3 Delay Line, 4 SLIT
    out = add_mode_pv_flags(_frame([0, 1, 2, 3, 4]), line="SXR")
    assert list(out[MODE_PV_CLASS]) == ["undefined", "sase", "self_seed", "self_seed", "self_seed"]
    assert list(out[SEEDING_INSERTED]) == [False, False, True, True, True]
    assert list(out[SASE_CONFIRMED]) == [False, True, False, False, False]
    assert out[MODE_PV_STATE].iloc[4] == "SLIT Mode"


def test_decode_tolerates_float_and_string_and_nan():
    idx = pd.date_range("2024-07-01", periods=3, freq="min", tz="US/Pacific")
    frame = pd.DataFrame({_SXR_PV: [2.0, "Seeded Mode", np.nan]}, index=idx)
    frame[_TARGET] = 1.0
    out = add_mode_pv_flags(frame, line="SXR")
    assert list(out[SEEDING_INSERTED]) == [True, True, False]  # NaN -> undefined
    assert out[MODE_PV_CLASS].iloc[2] == "undefined"


def test_absent_column_is_a_noop():
    idx = pd.date_range("2024-07-01", periods=2, freq="min", tz="US/Pacific")
    bare = pd.DataFrame({_TARGET: [1.0, 1.0]}, index=idx)
    assert not has_mode_pv(bare, "SXR")
    out = add_mode_pv_flags(bare, line="SXR")
    assert (out[MODE_PV_CLASS] == ABSENT).all()
    assert not out[SEEDING_INSERTED].any()


def _cal(tmp_path):
    cal = tmp_path / "sxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        "2024-07-01T00:00:00-07:00,2024-07-02T00:00:00-07:00,sase,SC-TMO\n"
    )
    return cal


def test_label_archiver_mode_pv_promotes_seeding(tmp_path):
    # Calendar says SASE for the whole window; the mode PV says row 2/3/4 are seeded.
    out = label_archiver(_frame([1, 1, 2, 3, 4]), _cal(tmp_path), line="SXR", use_mode_pv=True)
    assert list(out["primary_class"]) == ["sase", "sase", "self_seed", "self_seed", "self_seed"]
    assert (out["scheduled_mode"] == "sase").all()  # calendar tag preserved


def test_label_archiver_mode_pv_confirms_sase_but_not_when_delivered_false(tmp_path):
    # Undelivered rows get gated to not_delivering first; SASE confirm must not resurrect them.
    out = label_archiver(
        _frame([1, 1], delivered=False), _cal(tmp_path), line="SXR", use_mode_pv=True
    )
    assert (out["primary_class"] == "not_delivering").all()


def test_label_archiver_mode_pv_off_by_default(tmp_path):
    out = label_archiver(_frame([2, 2]), _cal(tmp_path), line="SXR")  # use_mode_pv defaults False
    assert (out["primary_class"] == "sase").all()  # untouched by mode PV
    assert MODE_PV_CLASS not in out.columns


# --- device-path reconstruction (the re-pull's MPS limit switches) --------------------------

from xfel.preprocess.label.mode_pv import (  # noqa: E402
    DEVICE_PVS,
    PHASE_SHIFT_CONFIRMED,
    has_mode_devices,
)

_HXR_TARGET = target_for("HXR")


def _hxr_devices(rows: list[dict], *, delivered: bool = True) -> pd.DataFrame:
    """HXR frame carrying the crystal + chicane MPS switches (0/1 per row)."""
    dev = DEVICE_PVS["HXR"]
    idx = pd.date_range("2024-07-01 00:00", periods=len(rows), freq="min", tz="US/Pacific")
    cols = {dev[k]: [float(r.get(k, 0)) for r in rows] for k in dev}
    frame = pd.DataFrame(cols, index=idx)
    frame[_HXR_TARGET] = 1.0 if delivered else 0.0
    return frame


def test_hxr_device_path_splits_sase_from_phase_shift():
    # Seeded: crystal IN + chicane ON.  SASE: crystal OUT + chicane OFF.
    # Phase-shift: crystal OUT + chicane ON  <- the split the mbbi cannot make.
    frame = _hxr_devices(
        [
            {"crystal_in": 1, "chicane_on": 1},  # seeded
            {"crystal_out": 1, "chicane_off": 1},  # sase
            {"crystal_out": 1, "chicane_on": 1},  # phase_shift
            {},  # nothing asserted -> undefined
        ]
    )
    assert has_mode_devices(frame, "HXR")
    out = add_mode_pv_flags(frame, line="HXR")
    assert list(out[MODE_PV_CLASS]) == ["self_seed", "sase", "phase_shift", "undefined"]
    assert list(out[SEEDING_INSERTED]) == [True, False, False, False]
    assert list(out[SASE_CONFIRMED]) == [False, True, False, False]
    assert list(out[PHASE_SHIFT_CONFIRMED]) == [False, False, True, False]


def test_device_path_preferred_over_mbbi_when_both_present():
    # mbbi would call the crystal-out/chicane-on row 'sase' (value 2); the device path
    # recovers 'phase_shift'. Device wins.
    frame = _hxr_devices([{"crystal_out": 1, "chicane_on": 1}])
    frame["MPS:UNDH:2850:HXRSS_MODE"] = 2  # SASE / Phase Shift (conflated)
    out = add_mode_pv_flags(frame, line="HXR")
    assert out[MODE_PV_CLASS].iloc[0] == "phase_shift"


def test_label_archiver_device_path_promotes_phase_shift(tmp_path):
    cal = tmp_path / "hxr_classified_all.csv"
    cal.write_text(
        "start,end,primary_class,calendar\n"
        "2024-07-01T00:00:00-07:00,2024-07-02T00:00:00-07:00,sase,NC-MFX\n"
    )
    frame = _hxr_devices([{"crystal_out": 1, "chicane_on": 1}, {"crystal_in": 1, "chicane_on": 1}])
    out = label_archiver(frame, cal, line="HXR", use_mode_pv=True)
    assert list(out["primary_class"]) == ["phase_shift", "self_seed"]


def test_sxr_device_path_all_optics_out_is_sase():
    dev = DEVICE_PVS["SXR"]
    idx = pd.date_range("2024-07-01", periods=2, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(
        {
            dev["grating_out"]: [1.0, 0.0],
            dev["m2_out"]: [1.0, 0.0],
            dev["m3_out"]: [1.0, 0.0],
            dev["slit_out"]: [1.0, 0.0],
            dev["grating_in"]: [0.0, 1.0],  # row 1: grating inserted -> seeded
            dev["slit_in"]: [0.0, 0.0],
        },
        index=idx,
    )
    frame[target_for("SXR")] = 1.0
    assert has_mode_devices(frame, "SXR")
    out = add_mode_pv_flags(frame, line="SXR")
    assert list(out[MODE_PV_CLASS]) == ["sase", "self_seed"]
