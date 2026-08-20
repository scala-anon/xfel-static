"""``FEATURE_SETS`` is public surface: length, order, and the target per line.

``feature_list(line)`` defines the model's input width and the order its input array is indexed
by. A PV silently added, removed, or moved changes ``input_dim`` or permutes every learned weight,
and a frozen model loaded against a reordered list predicts nonsense while raising nothing.

The ordered-list hash is the cheap version of that guarantee: one value that moves if ANY of
length, membership, or order moves. When it fails, the companion tests say which.

⚠ The hash and the two lengths are **SNAPSHOTS** of a declared table, not derivations -- there is
no principle from which "280" follows. They are flagged as such. Everything else in this file is a
structural property that would hold for any correct feature table.
"""

from __future__ import annotations

import hashlib

import pytest

from xfel.core.beamlines import HXR, SXR
from xfel.preprocess.features import FEATURE_SETS, TARGET, TARGETS, feature_list, target_for

LINES = ("HXR", "SXR")


def _ordered_hash(pvs: list[str]) -> str:
    """sha256 over the newline-joined list. Order-sensitive by construction."""
    return hashlib.sha256("\n".join(pvs).encode()).hexdigest()


# --- length and hash: the snapshots -------------------------------------------------------------
def test_feature_set_lengths():
    """SNAPSHOT of a declared table. 343 HXR / 280 SXR.

    The SXR count is the asserted set (2026-07-22, from ``scripts/probes/probe_sxr_features.py``
    against the archiver) and CLAUDE.md states it. The HXR count is read off the table. Exact
    rather than ``> 200`` because ``FEATURE_SETS`` defines ``input_dim``: a set that quietly grew
    by one would change the model's input width with no other symptom.
    """
    assert len(feature_list("HXR")) == 343
    assert len(feature_list("SXR")) == 280


# Measured 2026-08-18 against the shipped FEATURE_SETS, by
# ``sha256("\n".join(feature_list(line)))``. Regenerate ONLY when a PV is added or removed
# deliberately, and say so in the commit message -- a moved hash with no intended PV change is a bug.
_EXPECTED_HASHES = {
    "HXR": "8eb13dd34e039e8623c03131fd514dbe2985406c29945b0ccc70eaf3b825e0f0",
    "SXR": "11c2aee0b41499014d344facb45fd5c20502ea63e8d48f1d4a3e654678b1384f",
}


@pytest.mark.parametrize("line", LINES)
def test_ordered_feature_hash(line: str):
    """SNAPSHOT. One value per line that moves if length, membership, OR order moves.

    Order is load-bearing and a set comparison cannot see a permutation, so this is the cheapest
    complete guard. On failure, read the companion tests: length, duplicates and target membership
    each fail separately and name what actually changed.
    """
    assert _ordered_hash(feature_list(line)) == _EXPECTED_HASHES[line], (
        f"{line} feature set changed: {len(feature_list(line))} PVs. "
        f"If a PV was added or removed deliberately, update the digest and say so; "
        f"if not, a PV moved position and every learned weight is now permuted."
    )


# --- structural properties: derived --------------------------------------------------------------
@pytest.mark.parametrize("line", LINES)
def test_no_duplicate_pv_in_a_feature_set(line: str):
    """DERIVED. A duplicated PV would occupy two input slots carrying one signal."""
    pvs = feature_list(line)
    assert len(pvs) == len(set(pvs)), f"{line}: duplicate PV in FEATURE_SETS"


@pytest.mark.parametrize("line", LINES)
def test_a_feature_set_holds_only_non_empty_strings(line: str):
    """DERIVED. A blank or non-string entry would index a column that cannot exist."""
    assert all(isinstance(pv, str) and pv.strip() for pv in feature_list(line))


@pytest.mark.parametrize("line", LINES)
def test_the_target_is_not_in_its_own_feature_set(line: str):
    """DERIVED. Offering the target as a candidate input would hand the model the label.

    ``select_features`` also excludes ``output_cols``, so this is defence in depth -- but the
    exclusion there is a filter on a list, while this is a statement about the table itself.
    """
    assert target_for(line) not in feature_list(line)


@pytest.mark.parametrize("line", LINES)
def test_feature_list_returns_a_fresh_copy(line: str):
    """DERIVED. Callers mutate the list they get (``candidate_inputs = [*candidate_inputs, X]``
    in the machine-indicator path). Handing back the module-level list would let one run's
    curation permanently alter the next one's candidate set."""
    first = feature_list(line)
    first.append("MUTATED:BY:CALLER")
    assert "MUTATED:BY:CALLER" not in feature_list(line)


@pytest.mark.parametrize("line", LINES)
def test_feature_list_matches_feature_sets(line: str):
    """DERIVED. ``feature_list`` is the accessor; ``FEATURE_SETS`` is the table. They must agree,
    or a caller reading the table directly sees a different model than one calling the accessor."""
    assert feature_list(line) == FEATURE_SETS[line]


def test_an_unknown_line_raises_rather_than_returning_empty():
    """DERIVED. An empty feature list would train a model on zero inputs and report success."""
    with pytest.raises((KeyError, ValueError)):
        feature_list("NOPE")
    with pytest.raises((KeyError, ValueError)):
        target_for("NOPE")


# --- the target ------------------------------------------------------------------------------------
def test_target_pv_per_line():
    """DERIVED from the beamline definitions, and asserted against them rather than retyped -- a
    literal here would just be a second place for the PV name to be wrong."""
    assert target_for("HXR") == HXR.target_pv
    assert target_for("SXR") == SXR.target_pv
    assert TARGETS == {"HXR": HXR.target_pv, "SXR": SXR.target_pv}


def test_the_two_lines_have_different_targets():
    """DERIVED. SXR delivery gates on the GMD, HXR on the gas detector. One target for both would
    mean the SXR model was trained against an uncorrelated readout."""
    assert target_for("HXR") != target_for("SXR")


def test_the_bare_TARGET_constant_is_the_hxr_one():
    """DERIVED. ``TARGET`` is the pre-line-awareness default and several call sites still use it.
    It must stay HXR's, or those call sites silently switch beamline."""
    assert TARGET == target_for("HXR")


def test_sxr_carries_no_hard_line_pvs():
    """DERIVED. The hard-line areas (UNDH, DMPH, LTUH, BSYH, CLTH) belong to HXR. One leaking into
    the SXR set is the signature of a bad copy-paste between the two tables."""
    hard_line_areas = ("UNDH", "DMPH", "LTUH", "BSYH", "CLTH")
    leaked = [pv for pv in feature_list("SXR") if any(a in pv for a in hard_line_areas)]
    assert leaked == [], f"hard-line PVs in the SXR feature set: {leaked}"
