"""Tests for the per-line feature-set data module (stdlib-only, no heavy deps)."""

from __future__ import annotations

import pytest

from xfel.preprocess.features import FEATURE_SETS, TARGET, feature_list, target_for


def test_hxr_feature_set_is_non_empty_str_list():
    hxr = FEATURE_SETS["HXR"]
    assert isinstance(hxr, list)
    assert len(hxr) > 0
    assert all(isinstance(pv, str) for pv in hxr)


def test_sxr_feature_set_is_asserted_and_soft_line_only():
    # Asserted 2026-07-22 from the archiver probe (scripts/probes/probe_sxr_features.py). Locks the
    # shape so a regression can't silently revert it to the old scaffold.
    sxr = feature_list("SXR")
    assert len(sxr) > 200 and all(isinstance(pv, str) for pv in sxr)
    # No hard-line PVs leaked in via a bad copy/paste from the HXR groups.
    assert not any(area in pv for pv in sxr for area in ("UNDH", "DMPH", "LTUH", "BSYH", "CLTH"))
    # Soft-line signal groups + the verified photon-energy readback are present.
    assert sum(pv.startswith("USEG:UNDS") for pv in sxr) == 21  # undulator K (taper)
    assert sum(pv.startswith("PHAS:UNDS") for pv in sxr) == 20  # phase shifters
    assert "BEND:DMPS:400:BACT" in sxr and "SIOC:SYS0:ML00:AO628" in sxr


def test_sxr_rf_and_blen_use_beam_code_two_pvs():
    # Corrected 2026-07-24 (Matt Gibbs): the linac is multiplexed pulse-by-pulse, so the
    # un-suffixed RF/BLEN PVs carry the HXR (beam code 1) value -- uncorrelated with the SXR
    # gas detector. SXR must use its own beam-code variants; HXR must keep the plain names.
    sxr, hxr = feature_list("SXR"), feature_list("HXR")
    for pv in (
        "ACCL:LI21:1:L1S_S_AV2",
        "ACCL:LI21:180:L1X_S_AV2",
        "ACCL:LI21:1:L1S_S_PV2",
        "ACCL:LI21:180:L1X_S_PV2",
        "ACCL:LI22:1:ADES:SETDATA_1",
        "ACCL:LI25:1:ADES:SETDATA_1",
        "ACCL:LI22:1:PDES:SETDATA_1",
        "BLEN:LI21:265:AIMAXCUS1H",
        "BLEN:LI24:886:BIMAXCUS1H",
    ):
        assert pv in sxr, f"SXR is missing the beam-code-2 PV {pv}"
        assert pv not in hxr, f"beam-code-2 PV {pv} leaked into the HXR set"
    # The HXR (beam code 1) names must NOT appear in the SXR set.
    for pv in (
        "ACCL:LI21:1:L1S_S_AV",
        "ACCL:LI21:180:L1X_S_AV",
        "ACCL:LI21:1:L1S_S_PV",
        "ACCL:LI21:180:L1X_S_PV",
        "ACCL:LI22:1:ADES",
        "ACCL:LI25:1:ADES",
        "ACCL:LI22:1:PDES",
        "BLEN:LI21:265:AIMAX1H",
        "BLEN:LI24:886:BIMAX1H",
    ):
        assert pv in hxr, f"HXR lost its beam-code-1 PV {pv}"
        assert pv not in sxr, f"HXR-value PV {pv} is still in the SXR set"
    # L3 phase is the one genuine invariant -- no pulse-by-pulse control, shared by both.
    assert "ACCL:LI25:1:PDES" in sxr and "ACCL:LI25:1:PDES" in hxr


def test_target_is_the_gdet_pv():
    assert TARGET == "GDET:FEE1:241:ENRC"


def test_target_for_is_line_aware():
    assert target_for("HXR") == "GDET:FEE1:241:ENRC"
    assert target_for("SXR") == "EM1K0:GMD:HPS:milliJoulesPerPulse"
    assert target_for("HXR") == TARGET  # back-compat default


def test_target_for_unknown_line_raises():
    with pytest.raises(KeyError):
        target_for("NOPE")


def test_no_duplicates_in_each_feature_set():
    for line, pvs in FEATURE_SETS.items():
        assert len(pvs) == len(set(pvs)), f"duplicate PV in FEATURE_SETS[{line!r}]"


def test_target_is_not_an_input_feature():
    for line, pvs in FEATURE_SETS.items():
        assert TARGET not in pvs, f"target leaked into inputs for {line!r}"


def test_feature_list_returns_a_copy():
    a = feature_list("HXR")
    a.append("MUTATED")
    assert "MUTATED" not in FEATURE_SETS["HXR"]


def test_feature_list_unknown_line_raises():
    with pytest.raises(KeyError):
        feature_list("NOPE")
