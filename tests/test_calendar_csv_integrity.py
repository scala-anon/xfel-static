"""Structural-integrity guard for the classified calendar CSVs.

Guards a past corruption: unescaped commas in free-text fields misaligned columns
and silently halved the SXR XLEAP census (220 -> 107). Every classified CSV must
have a uniform column count and only valid mode labels. Regenerate with
``python -m xfel.preprocess.label.export_calendar <line>`` if this fails.
"""

from __future__ import annotations

import csv

import pytest

from xfel.core import paths
from xfel.evaluate.census.common import MODES
from xfel.preprocess.label.export_calendar import COLUMNS

_LINES = ("hxr", "sxr")
# XLEAP counts the corruption destroyed; pinned so a future re-corruption trips.
_EXPECTED_XLEAP = {"hxr": 12, "sxr": 219}


def _csv_path(line: str):
    return paths.calendar_dir() / f"{line}_classified_all.csv"


@pytest.mark.parametrize("line", _LINES)
def test_uniform_column_count(line):
    path = _csv_path(line)
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    widths = {len(row) for row in rows}
    assert widths == {len(COLUMNS)}, f"{path.name}: ragged rows, column counts {widths}"
    assert rows[0] == list(COLUMNS), f"{path.name}: unexpected header {rows[0]}"


@pytest.mark.parametrize("line", _LINES)
def test_primary_class_values_are_valid_modes(line):
    path = _csv_path(line)
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    with open(path, newline="", encoding="utf-8") as handle:
        seen = {row["primary_class"] for row in csv.DictReader(handle)}
    bad = seen - set(MODES)
    assert not bad, f"{path.name}: invalid primary_class values (corruption?): {sorted(bad)}"


@pytest.mark.parametrize("line", _LINES)
def test_xleap_count_matches_expected(line):
    path = _csv_path(line)
    if not path.exists():
        pytest.skip(f"{path.name} not available")
    with open(path, newline="", encoding="utf-8") as handle:
        n = sum(1 for row in csv.DictReader(handle) if row["primary_class"] == "xleap")
    assert n == _EXPECTED_XLEAP[line], f"{path.name}: XLEAP count {n} != {_EXPECTED_XLEAP[line]}"
