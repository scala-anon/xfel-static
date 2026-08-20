"""Label-vs-physics consistency: can the machine tag and the beam both be true?

THE CLASS OF DEFECT THIS EXISTS FOR. `pin_machine` stamps every SXR v2 row `SC`, while archived
final-beam momentum says the corpus runs Cu -> SC -> Cu (2022 copper, 2024-2025 superconducting,
2026 copper again). 390 tests, a byte-identical golden and a clean linter all passed throughout,
because every one of them checks NUMERICS. Nothing asked whether a LABEL agrees with a MEASUREMENT.

These tests pin the missing invariant on synthetic frames shaped like the corpus, plus the
one-sidedness that makes it trustworthy: the check can prove a tag wrong and can never prove one
right, so it has no false positives and never has to adjudicate the momentum band where the two
machines genuinely overlap.
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from xfel.preprocess.label.machine_check import (  # noqa: E402
    SC_MAX_GEV,
    UNKNOWN,
    assert_machine_consistent,
    infer_machine,
    machine_consistency,
)

MOM = "BEND:DMPS:400:BACT"


def _frame(momenta, machine="SC", start="2025-10-01"):
    idx = pd.date_range(start, periods=len(momenta), freq="h", tz="US/Pacific")
    return pd.DataFrame({MOM: list(momenta), "machine": machine}, index=idx)


# --- the one-sided inference -------------------------------------------------
def test_high_momentum_is_unambiguously_copper():
    np.testing.assert_array_equal(infer_machine(np.array([8.0, 10.0])), ["Cu", "Cu"])


def test_the_overlap_band_is_unknown_never_sc():
    """Below the ceiling BOTH machines are possible -- the check must not guess."""
    got = infer_machine(np.array([3.5, 3.8, 4.0, SC_MAX_GEV]))
    assert set(got.tolist()) == {UNKNOWN}
    assert "SC" not in got.tolist(), "inference must never assert SC; it can only refute it"


def test_non_finite_momentum_is_unknown():
    assert infer_machine(np.array([np.nan, np.inf]))[0] == UNKNOWN


# --- the invariant -----------------------------------------------------------
def test_sc_era_is_consistent():
    """2024-2025 shape: tightly unimodal at 3.5-3.8 GeV, tagged SC. No conflict."""
    rep = machine_consistency(_frame([3.5, 3.8, 3.75, 3.7]), momentum_pv=MOM)
    assert rep["n_conflict"] == 0
    assert rep["frac_conflict"] == 0.0
    assert_machine_consistent(_frame([3.5, 3.8, 3.75]), momentum_pv=MOM)  # does not raise


def test_copper_rows_tagged_sc_are_flagged():
    """2026 shape: 8-10 GeV, still tagged SC by pin_machine. Physically impossible."""
    rep = machine_consistency(_frame([8.0, 10.0, 9.0, 3.8]), momentum_pv=MOM)
    assert rep["n_conflict"] == 3
    assert rep["frac_conflict"] == pytest.approx(0.75)


def test_assert_raises_and_names_the_worst_periods():
    """An unactionable percentage is not enough -- the error must point at a time span."""
    clean = _frame([3.8] * 24, start="2025-11-01")
    dirty = _frame([9.0] * 24, start="2026-05-01")
    with pytest.raises(ValueError, match=r"2026-05") as exc:
        assert_machine_consistent(pd.concat([clean, dirty]), momentum_pv=MOM)
    msg = str(exc.value)
    assert "provenance" in msg, "must route to the provenance question, not to a threshold tweak"
    assert "do not" in msg.lower()


def test_default_tolerance_is_zero():
    """One 10 GeV row tagged SC is a mislabel, not a rounding artefact."""
    frame = _frame([3.8] * 999 + [10.0])
    with pytest.raises(ValueError):
        assert_machine_consistent(frame, momentum_pv=MOM)
    # ...but an explicit, recorded tolerance can accept it.
    assert_machine_consistent(frame, momentum_pv=MOM, tolerance=0.01)


def test_per_period_breakdown_locates_the_violation_in_time():
    """The real corpus signature: an SC stretch, then a copper stretch, same tag throughout."""
    frame = pd.concat(
        [_frame([3.8] * 24, start="2025-11-01"), _frame([9.0] * 24, start="2026-05-01")]
    )
    rep = machine_consistency(frame, momentum_pv=MOM)
    assert rep["by_period"]["2025-11"]["frac_conflict"] == 0.0
    assert rep["by_period"]["2026-05"]["frac_conflict"] == 1.0


def test_non_sc_tags_are_not_flagged():
    """A row correctly tagged Cu at 9 GeV is consistent -- the check targets the FALSE claim only."""
    rep = machine_consistency(_frame([9.0, 10.0], machine="NC"), momentum_pv=MOM)
    assert rep["n_conflict"] == 0


# --- degradation -------------------------------------------------------------
def test_missing_columns_degrade_rather_than_crash_the_report():
    rep = machine_consistency(_frame([3.8]).drop(columns=[MOM]), momentum_pv=MOM)
    assert rep["n_conflict"] == 0 and "error" in rep


def test_assert_raises_loudly_when_the_check_cannot_run():
    """Silently skipping is the failure mode this whole file exists to prevent."""
    with pytest.raises(KeyError):
        assert_machine_consistent(_frame([3.8]).drop(columns=[MOM]), momentum_pv=MOM)


def test_tz_aware_index_is_handled():
    """The corpus index is US/Pacific; period bucketing must not trip on it (cf. job 34607522)."""
    rep = machine_consistency(_frame([9.0] * 5), momentum_pv=MOM)
    assert rep["by_period"], "tz-aware index must still produce a per-period breakdown"


# --- the real corpus, documented as a known violation -------------------------
@pytest.mark.xfail(
    strict=True,
    reason=(
        "audit finding L2: pin_machine=true tags the whole SXR v2 corpus 'SC', but measured "
        "momentum says 2022-02..05 and 2026-05..06 are COPPER (46-100% of rows above 5 GeV). "
        "~87,000 copper rows from 2022 sit inside the TRAINING block. Human-confirmed 2026-08-10 "
        "that SC was off for May-June 2026. Fixing it is a relabel -- a new experiment -- so this "
        "records the violation instead of silencing it."
    ),
)
def test_sxr_v2_corpus_machine_tags_are_consistent():
    """Stands in for the corpus check until a relabel decision is made.

    The corpus is S3DF-only, so this asserts against the measured per-month momentum recorded by
    ``scripts/probes/probe_taper_coverage.py`` (job 34627566) rather than re-reading 2.5M rows.
    """
    measured_frac_above_5gev = {
        "2022-02": 0.620,
        "2022-03": 0.975,
        "2022-04": 0.519,
        "2022-05": 0.456,
        "2024-05": 0.0,
        "2024-11": 0.0,
        "2025-10": 0.0,
        "2025-11": 0.0,
        "2025-12": 0.0,
        "2026-05": 1.000,
        "2026-06": 0.854,
    }
    # pin_machine tags every one of these months "SC".
    assert all(frac == 0.0 for frac in measured_frac_above_5gev.values()), (
        "months with rows above 5 GeV cannot be SC"
    )
