"""Regression: pin the reconstructed weak-label classifier to CLEAN HXR ground truth.

The classifier script was never in the repo, only its output CSVs. Labels are
noisy human weak-labels, so 100% is the wrong bar: require special modes EXACT
(they drive the census/model cells), self_seed full recall, high overall
agreement. SXR is not ground truth here (its original export was corrupted;
integrity now guarded in test_calendar_csv_integrity.py).
"""

from __future__ import annotations

import collections

import pytest

from xfel.core import paths
from xfel.evaluate.census.common import read_rows
from xfel.preprocess.label.calendar import Label, classify, classify_row

_HXR_CSV = paths.calendar_dir() / "hxr_classified_all.csv"

# Documented ground-truth primary_class counts (clean HXR export).
_HXR_EXPECTED = {
    "sase": 1599,
    "not_delivering": 488,
    "setup_tune": 130,
    "machine_dev": 69,
    "self_seed": 57,
    "two_bunch": 20,
    "two_color": 15,
    "xleap": 12,
    "fresh_slice": 4,
    "harmonic": 3,
}
# Special modes we require to be reproduced EXACTLY (count-for-count).
_EXACT_MODES = ("xleap", "two_color", "two_bunch", "fresh_slice", "harmonic", "machine_dev")


# --- unit behaviour (no data needed) -----------------------------------------
def test_sase_is_the_residual_complement():
    assert classify("Deliver to XPP 9.5 keV").primary_class == "sase"
    assert classify("").primary_class == "sase"


def test_sase_explicit_collapses_to_sase_but_keeps_flag():
    label = classify("SASE delivery")
    assert label.primary_class == "sase" and "sase_explicit" in label.flags


def test_priority_collapse_matches_observed_precedence():
    assert classify("setup and XLEAP taper").primary_class == "xleap"  # xleap > setup_tune
    assert classify("MD self-seed study").primary_class == "self_seed"  # self_seed > machine_dev
    assert classify("two color, two bunch").primary_class == "two_color"  # two_color > two_bunch


def test_classify_row_concatenates_fields():
    row = {"program_name": "XLEAP", "description": "", "config": "", "energy_note": "", "tags": ""}
    assert isinstance(classify_row(row), Label)
    assert classify_row(row).primary_class == "xleap"


# --- regression vs ground truth ----------------------------------------------
@pytest.fixture(scope="module")
def hxr_rows():
    if not _HXR_CSV.exists():
        pytest.skip(f"HXR ground-truth CSV not available at {_HXR_CSV}")
    return read_rows(_HXR_CSV)


def _tally(rows):
    correct = 0
    got_total = collections.Counter()
    recall = collections.Counter()
    for row in rows:
        expected = (row.get("primary_class") or "").strip()
        got = classify_row(row).primary_class
        got_total[got] += 1
        if got == expected:
            correct += 1
            recall[expected] += 1
    return correct, got_total, recall


def test_special_modes_are_exact(hxr_rows):
    _, got_total, recall = _tally(hxr_rows)
    for mode in _EXACT_MODES:
        expected = _HXR_EXPECTED[mode]
        assert recall[mode] == expected, f"{mode}: recall {recall[mode]} != {expected}"
        assert got_total[mode] == expected, (
            f"{mode}: got {got_total[mode]} != {expected} (false positives)"
        )


def test_self_seed_full_recall_few_false_positives(hxr_rows):
    _, got_total, recall = _tally(hxr_rows)
    assert recall["self_seed"] == _HXR_EXPECTED["self_seed"]  # 100% recall
    assert got_total["self_seed"] <= _HXR_EXPECTED["self_seed"] + 3  # <=3 extra (SXRSS diagnostics)


def test_overall_agreement_is_high(hxr_rows):
    correct, _, _ = _tally(hxr_rows)
    frac = correct / len(hxr_rows)
    assert frac >= 0.94, f"overall primary_class agreement {frac:.3f} < 0.94"


def test_delivery_and_dev_modes_high_recall(hxr_rows):
    _, _, recall = _tally(hxr_rows)
    assert recall["not_delivering"] / _HXR_EXPECTED["not_delivering"] >= 0.95
    assert recall["machine_dev"] == _HXR_EXPECTED["machine_dev"]
