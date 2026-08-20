"""The line switch resolves its packaged PV-list CSVs and inverts its patterns."""

from __future__ import annotations

from pathlib import Path

from xfel.core.beamlines import DEFAULT_LINE, HXR, SXR, Beamline


def test_pvs_csv_resolves_to_packaged_file():
    # anchored to the module's config/ dir -> resolves regardless of CWD, and must ship.
    for line in (HXR, SXR):
        path = Path(line.pvs_csv)
        assert path.is_absolute() and path.exists(), f"{line.name} PV list missing: {path}"
        assert path.name == f"pvs_{line.name.lower()}.csv"


def test_patterns_compile_and_capture_undulator():
    assert HXR.kact_pattern.fullmatch("USEG:UNDH:1450:GapAct").group(1) == "1450"
    assert SXR.kact_pattern.fullmatch("USEG:UNDS:2150:KAct").group(1) == "2150"


def test_kact_pv_is_inverse_of_pattern():
    assert HXR.kact_pv(1450) == "USEG:UNDH:1450:GapAct"
    assert SXR.kact_pv(2150) == "USEG:UNDS:2150:KAct"


def test_default_line_is_a_beamline():
    assert isinstance(DEFAULT_LINE, Beamline)
    assert DEFAULT_LINE.name in {"HXR", "SXR"}
