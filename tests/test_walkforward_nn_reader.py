"""The reader must implement the sbatch header's PRE-STATED READING, not a paraphrase of it.

This is the regression suite for C-6: on the 2026-08-11 runs, three readers evaluated something
other than what their job header pre-stated, and each changed an emitted verdict. Those defects were
invisible because nothing tested the verdict logic against the stated thresholds. These tests drive
:func:`verdict` with synthetic legs sitting exactly on and around each boundary.
"""

from __future__ import annotations

import pytest
from conftest import load_script

rd = load_script("plot_walkforward_nn", module_name="_wfr_plot_walkforward_nn")


def leg(name, mean, sd, *, lo, hi):
    """A leg whose CI is [lo, hi] at every block size the reading requires."""
    return rd.Leg(name, mean, sd, {b: {"lo": lo, "hi": hi, "delta": mean} for b in rd.BLOCKS})


def test_confirms_needs_both_legs():
    v, _ = rd.verdict(
        d_cad=leg("D_cad", 1.5, 0.1, lo=1.2, hi=1.8),
        d_fresh=leg("D_fresh", 0.20, 0.02, lo=0.1, hi=0.3),
        wf_r2=0.4,
    )
    assert v == "CONFIRMS"


def test_partial_when_cadence_clears_but_freshness_fails():
    """The E-006 failure mode: a big cadence gain that is only fresher labels."""
    v, why = rd.verdict(
        d_cad=leg("D_cad", 1.5, 0.1, lo=1.2, hi=1.8),
        d_fresh=leg("D_fresh", 0.01, 0.001, lo=0.005, hi=0.02),
        wf_r2=0.4,
    )
    assert v == "PARTIAL"
    assert "FRESHNESS, NOT SKILL" in why and "E-006" in why


def test_refutes_on_low_cadence_delta():
    v, _ = rd.verdict(
        d_cad=leg("D_cad", 0.15, 0.01, lo=0.10, hi=0.20),
        d_fresh=leg("D_fresh", 0.5, 0.01, lo=0.4, hi=0.6),
        wf_r2=0.4,
    )
    assert v == "REFUTES"


def test_refutes_on_negative_r2_even_when_delta_is_huge():
    """A big delta over a terrible anchor is not a usable model. The header says R^2 >= 0."""
    v, why = rd.verdict(
        d_cad=leg("D_cad", 5.0, 0.1, lo=4.5, hi=5.5),
        d_fresh=leg("D_fresh", 1.0, 0.1, lo=0.8, hi=1.2),
        wf_r2=-0.3,
    )
    assert v == "REFUTES"
    assert "R^2" in why


def test_unmeasurable_when_seed_spread_swamps_the_effect():
    """C-7 / E-027: a delta smaller than 2x its own seed spread is not a number to quote."""
    v, _ = rd.verdict(
        d_cad=leg("D_cad", 1.5, 0.9, lo=1.0, hi=2.0),  # sd >= 0.5*|mean|
        d_fresh=leg("D_fresh", 0.5, 0.01, lo=0.4, hi=0.6),
        wf_r2=0.4,
    )
    assert v == "UNMEASURABLE"


def test_unmeasurable_when_any_ci_spans_zero():
    """'Must hold at ALL THREE block sizes' -- one straddling CI is enough to disqualify."""
    cis = {200: {"lo": 1.0, "hi": 2.0, "delta": 1.5}, 500: {"lo": 1.1, "hi": 1.9, "delta": 1.5}}
    cis[1000] = {"lo": -0.2, "hi": 3.0, "delta": 1.5}  # spans zero at the largest block
    v, _ = rd.verdict(
        d_cad=rd.Leg("D_cad", 1.5, 0.05, cis),
        d_fresh=leg("D_fresh", 0.5, 0.01, lo=0.4, hi=0.6),
        wf_r2=0.4,
    )
    assert v == "UNMEASURABLE"


def test_inconclusive_between_the_two_bars():
    """The reading claims nothing between +0.2 and +1.0 -- it must not round to either."""
    v, _ = rd.verdict(
        d_cad=leg("D_cad", 0.6, 0.02, lo=0.5, hi=0.7),
        d_fresh=leg("D_fresh", 0.5, 0.01, lo=0.4, hi=0.6),
        wf_r2=0.4,
    )
    assert v == "INCONCLUSIVE"


@pytest.mark.parametrize(
    "n_refits,fires", [({42: 1494}, False), ({42: 1493}, False), ({42: 900}, True)]
)
def test_t1_schedule_tripwire(n_refits, fires):
    """T1: a refit count that is not the GBT's schedule voids the comparison to E-008."""
    per_cell = {
        "sase_SXR_SC": {
            "n_refits": n_refits,
            "era0_r2": {"nn_walkforward": 0.5, "nn_frozen": 0.1},
            "cold_start_ok": True,
        }
    }
    fired = rd.tripwires(per_cell=per_cell, expected_refits={"sase_SXR_SC": 1494})
    assert bool([f for f in fired if f.startswith("T1")]) is fires


def test_t2_leak_tripwire_fires_at_the_stated_threshold():
    per_cell = {
        "sase_SXR_SC": {
            "n_refits": {42: 1494},
            "era0_r2": {"nn_walkforward": 0.95, "nn_frozen": 0.1},
            "cold_start_ok": True,
        }
    }
    fired = rd.tripwires(per_cell=per_cell, expected_refits={"sase_SXR_SC": 1494})
    assert any(f.startswith("T2 LEAK") for f in fired)


def test_reading_text_and_constants_cannot_drift_apart():
    """The printed reading must quote the SAME numbers the verdict function branches on.

    This is the C-6 defect in miniature: text saying one thing while the code does another. If a
    threshold is edited, this fails until the reading text is edited to match.
    """
    assert f"+{rd.D_CAD_CONFIRM}" in rd.READING
    assert f"+{rd.D_CAD_REFUTE}" in rd.READING
    assert f"+{rd.D_FRESH_CONFIRM}" in rd.READING
    assert str(rd.SD_FRACTION) in rd.READING
    for b in rd.BLOCKS:
        assert str(b) in rd.READING
