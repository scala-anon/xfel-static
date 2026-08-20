"""Arm-list dispatch for ``probe_class_vs_cadence.py``: the taper mode, and what it must not touch.

WHY THIS EXISTS. ``--arms taper`` was ADDED TO AN EXISTING DISPATCH that already served the D-11
2x2 (``d11``) and the job spec's 1-D sections (``full``). Both of those define runs that are on
disk, cited by name in the project notes, and read by scripts that key on the arm filenames -- so a
new branch that perturbs either one silently invalidates comparisons against dumps nobody is going
to refit. The registered names (``gbt_rolling``, ``mlp_once``, ...) are the interface.

The taper subset itself is a deliberate THREE arms, not seventeen: window/dose/seed were answered
by the raw rerun, and re-asking them on a cell with half the era-0 rows adds noise, not power. It
carries the rolling arm under test, the fit-once anchor that makes the cadence axis readable, and
the TUNED MLP (the untuned one was misconfigured rather than losing, which is what killed the class
effect). Pinning the count is how "just add one more arm while we're in there" gets caught.

⚠ w=500 only. Confirmed xleap era 0 is 3,648 rows, so w=2000 leaves 1,648 usable and w=10000 leaves
ZERO -- an unpruned sweep produces an EMPTY era-0 arm rather than failing, which is the quiet kind
of wrong.

Pure list construction: no fitting, no corpus, no cluster.
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import load_script


def _load_probe() -> Any:
    return load_script("probe_class_vs_cadence", module_name="_cvc_arms")


def _arms(probe: Any, mode: str, *, sparse: bool, seed: int = 42) -> list[Any]:
    """Exactly the call main() makes, so the test cannot pass a combination main() never does."""
    return probe.build_arms(sparse=sparse, full=mode == "full", seed=seed, mode=mode)


def _names(probe: Any, mode: str, *, sparse: bool, seed: int = 42) -> list[str]:
    return [arm.name for arm in _arms(probe, mode, sparse=sparse, seed=seed)]


# --- the mode -> cell mapping main() uses ------------------------------------
def test_only_xleap_is_treated_as_sparse() -> None:
    """``sparse`` is not a free parameter: main() sets it from ``cell.mode in SPARSE_CELLS``.

    Pinned because every 'sase 17 / xleap 15' statement below depends on this mapping and nothing
    else records it.
    """
    probe = _load_probe()
    assert probe.SPARSE_CELLS == ("xleap",)


# --- --arms taper -------------------------------------------------------------
def test_taper_returns_exactly_three_arms_per_cell() -> None:
    """Three, on BOTH cells. The relabel moves rows into sase too, so it is not an xleap-only run."""
    probe = _load_probe()
    for sparse in (False, True):
        assert len(_arms(probe, "taper", sparse=sparse)) == 3


def test_taper_arms_are_the_rolling_arm_its_anchor_and_the_tuned_mlp() -> None:
    """The identities, not just the count -- a swapped kind is the failure that still runs green."""
    probe = _load_probe()
    assert _names(probe, "taper", sparse=True) == [
        "gbt_once_s42",
        "gbt_w500_r200_s42",
        "mlp_tuned_w500_r200_s42",
    ]


def test_taper_arms_carry_the_registered_cadence_at_window_500() -> None:
    """w=500 / r=200 exactly: the margin under test is gbt_rolling minus ITS matched blocked level,
    and the reader rebuilds that reference from these two numbers."""
    probe = _load_probe()
    arms = {arm.name: arm for arm in _arms(probe, "taper", sparse=True)}
    assert probe.TAPER_WINDOW == 500
    for arm in arms.values():
        assert (arm.window, arm.refit_every) == (500, 200)
    assert arms["gbt_once_s42"].cadence == "once"
    assert arms["gbt_w500_r200_s42"].cadence == "rolling"
    assert arms["mlp_tuned_w500_r200_s42"].cadence == "rolling"


def test_taper_never_widens_the_window_on_the_sparse_cell() -> None:
    """A w=2000 arm would leave 1,648 usable era-0 rows and w=10000 would leave ZERO -- and would
    dump an empty era-0 arm rather than failing. The subset must not inherit the window sweep."""
    probe = _load_probe()
    for sparse in (False, True):
        assert {arm.window for arm in _arms(probe, "taper", sparse=sparse)} == {500}


def test_taper_uses_the_tuned_mlp_not_the_stock_one() -> None:
    """The stock 400-iter Adam MLP was MISCONFIGURED at n=500 (within-block deviation R2 = -0.505),
    so shipping it again would re-measure a configuration error and call it a class effect."""
    probe = _load_probe()
    kinds = {arm.kind for arm in _arms(probe, "taper", sparse=True)}
    assert kinds == {"gbt", "mlp_tuned"}
    assert "mlp" not in kinds
    assert set(kinds) <= set(probe.FACTORIES), "an arm names a model factory that does not exist"


def test_taper_sections_are_the_ones_the_reader_keys_on() -> None:
    """The reader groups sweeps by ``section``; an unknown section makes an arm invisible to it."""
    probe = _load_probe()
    sections = {arm.name: arm.section for arm in _arms(probe, "taper", sparse=True)}
    assert sections == {
        "gbt_once_s42": "cadence_baseline",
        "gbt_w500_r200_s42": "window",
        "mlp_tuned_w500_r200_s42": "tuned",
    }


def test_taper_arm_names_follow_the_seed_carrying_convention() -> None:
    """Not the ``d11`` short names: a taper dump must never overwrite a D-11 dump of the same name."""
    probe = _load_probe()
    d11 = set(_names(probe, "d11", sparse=True))
    assert not (set(_names(probe, "taper", sparse=True)) & d11)
    assert _names(probe, "taper", sparse=True, seed=43) == [
        "gbt_once_s43",
        "gbt_w500_r200_s43",
        "mlp_tuned_w500_r200_s43",
    ]


# --- the modes taper must not have perturbed ---------------------------------
def test_d11_is_unchanged() -> None:
    """``plots/class_vs_cadence/`` and the CLAUDE.md reproduce line depend on these four names.

    They are the original 2x2 and they carry NO seed suffix, so a rename orphans the dumps on disk.
    """
    probe = _load_probe()
    expected = ["gbt_once", "gbt_rolling", "mlp_once", "mlp_rolling"]
    assert _names(probe, "d11", sparse=False) == expected
    assert _names(probe, "d11", sparse=True) == expected


def test_d11_is_the_2x2_it_claims_to_be() -> None:
    probe = _load_probe()
    arms = _arms(probe, "d11", sparse=False)
    assert {(a.kind, a.cadence) for a in arms} == {
        ("gbt", "once"),
        ("gbt", "rolling"),
        ("mlp", "once"),
        ("mlp", "rolling"),
    }
    assert all(a.section == "d11" for a in arms)
    assert all((a.window, a.refit_every) == (probe.WINDOW, probe.REFIT_EVERY) for a in arms)


def test_d11_does_not_leak_the_taper_only_arm() -> None:
    """``mlp_tuned`` belongs to ``full`` and ``taper``; in ``d11`` it would change the 2x2."""
    probe = _load_probe()
    assert all(a.kind != "mlp_tuned" for a in _arms(probe, "d11", sparse=False))


def test_full_is_unchanged_at_seventeen_sase_and_fifteen_xleap() -> None:
    """The job-spec sections dedup at the registered point, which is why it is 17 and not the
    product of the sweeps. Both counts are quoted in the run inventory."""
    probe = _load_probe()
    assert len(_arms(probe, "full", sparse=False)) == 17
    assert len(_arms(probe, "full", sparse=True)) == 15


def test_full_prunes_only_the_window_sweep_on_a_sparse_cell() -> None:
    """The two dropped arms are exactly the w=10000 rolling pair -- nothing else may be pruned."""
    probe = _load_probe()
    dense = set(_names(probe, "full", sparse=False))
    sparse = set(_names(probe, "full", sparse=True))
    assert dense - sparse == {"gbt_w10000_r200_s42", "mlp_w10000_r200_s42"}
    assert sparse <= dense
    assert probe.WINDOW_SWEEP == (500, 2000, 10000)
    assert probe.WINDOW_SWEEP_SPARSE == (500, 2000)


def test_full_still_dedups_the_shared_registered_point() -> None:
    """window/dose/seed sections intersect at (w=500, r=200, seed 42); it is fitted ONCE.

    A duplicate would not just waste a fit -- it would write the same npz twice and make the arm
    count meaningless as an integrity check on a finished run.
    """
    probe = _load_probe()
    for sparse in (False, True):
        names = _names(probe, "full", sparse=sparse)
        assert len(names) == len(set(names))
        keys = [a.key for a in _arms(probe, "full", sparse=sparse)]
        assert len(keys) == len(set(keys))


@pytest.mark.parametrize("mode", ["d11", "full", "taper"])
def test_every_arm_names_a_real_factory_and_a_real_cadence(mode: str) -> None:
    """Cheap total check: an unrunnable arm should fail here, not after the corpus load."""
    probe = _load_probe()
    for sparse in (False, True):
        for arm in _arms(probe, mode, sparse=sparse):
            assert arm.kind in probe.FACTORIES
            assert arm.cadence in ("once", "rolling")
            assert arm.window > 0 and arm.refit_every > 0
