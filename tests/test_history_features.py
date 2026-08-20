"""The causal recent-energy feature block -- and above all, that it is CAUSAL.

WHY THESE TESTS ARE THE LOAD-BEARING PART OF THE CEILING EXPERIMENT. Every arm in
``scripts/probes/probe_history_ceiling.py`` that carries a history block consumes recently measured pulse
energy. If a single column read the current row -- or if a training row's features could contain a
holdout label -- the run would produce a spectacular R^2 that looked exactly like the result it was
built to find. There is no downstream check that would catch it: the numbers would simply be very
good. So the guarantee is pinned here, mechanically, on synthetic data where the answer is known.

Two distinct guarantees, and the second is NOT implied by the first:
  1. no column at row t reads row t or later (plain causality);
  2. no HOLDOUT label reaches a TRAINING row's features -- which matters because the per-cell time
     split cuts each cell at its own row-count boundary, so on SXR the xleap holdout opens ~5 weeks
     before the sase one and a sase training row is genuinely LATER IN TIME than many xleap holdout
     rows. A single union-wide build would leak while remaining perfectly causal.
"""

from __future__ import annotations

import numpy as np
import pytest
from conftest import load_script

from xfel.evaluate.history import (
    ARM_BLOCKS,
    CORROBORATING_PAIR,
    PRIMARY_PAIR,
    HistorySpec,
    assemble_features,
    build_history_features,
    build_split_history,
    history_feature_names,
    history_warmup_rows,
    mode_onehot,
)

SPEC = HistorySpec(lags=(1, 2), windows=(3, 5), include_dt=True)
SECOND = 1_000_000_000


def _ts(n: int, step_s: int = 5) -> np.ndarray:
    return np.arange(n, dtype="int64") * step_s * SECOND


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(np.nan_to_num(a, nan=-12345.0), np.nan_to_num(b, nan=-12345.0)))


# --- causality: the whole correctness argument -------------------------------
def test_perturbing_a_label_changes_nothing_at_or_before_that_row():
    """The definitive leakage test: y[t] must not be visible to any feature at a row <= t."""
    rng = np.random.default_rng(0)
    n, t = 60, 30
    ts, y = _ts(n), rng.normal(size=n)
    base = build_history_features(ts, y, spec=SPEC)

    bumped = y.copy()
    bumped[t] += 999.0
    after = build_history_features(ts, bumped, spec=SPEC)

    assert _same(base[: t + 1], after[: t + 1]), "a feature at a row <= t saw y[t] -- LEAK"
    assert not _same(base[t + 1], after[t + 1]), "y[t] never became visible; the lag is broken"


def test_every_column_is_a_backward_shift_of_the_label_or_the_clock():
    """Column-by-column, against hand-computed values -- no library trust."""
    ts = _ts(6)
    y = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    spec = HistorySpec(lags=(1,), windows=(2,), include_dt=True)
    feats = build_history_features(ts, y, spec=spec)
    names = history_feature_names(spec)
    assert names == ("y_lag1", "y_rollmean2", "dt_prev_min")

    lag1 = feats[:, 0]
    assert np.isnan(lag1[0])
    np.testing.assert_allclose(lag1[1:], y[:-1])

    roll2 = feats[:, 1]  # mean of the PREVIOUS two labels, current row excluded
    assert np.all(np.isnan(roll2[:2]))
    np.testing.assert_allclose(roll2[2:], [(1 + 2) / 2, (2 + 4) / 2, (4 + 8) / 2, (8 + 16) / 2])

    dt = feats[:, 2]
    assert np.isnan(dt[0])
    np.testing.assert_allclose(dt[1:], 5.0 / 60.0)  # 5 s steps, reported in minutes


def test_the_warmup_head_is_nan_exactly_as_advertised():
    ts, y = _ts(40), np.arange(40, dtype=float)
    feats = build_history_features(ts, y, spec=SPEC)
    warmup = history_warmup_rows(SPEC)
    assert warmup == 5
    assert np.isnan(feats[:warmup]).any(axis=1).all(), "a warmup row is fully finite"
    assert np.isfinite(feats[warmup:]).all(), "a post-warmup row still has NaN"


def test_duplicate_timestamps_are_rejected_not_tolerated():
    """A tie means two rows claim the same instant; a positional lag across it reads SIMULTANEOUS
    data. That is leakage wearing the costume of a lag, so it must fail loudly."""
    ts = np.array([0, SECOND, SECOND, 2 * SECOND], dtype="int64")
    with pytest.raises(ValueError, match="strictly increasing"):
        build_history_features(ts, np.arange(4, dtype=float), spec=SPEC)


def test_unsorted_timestamps_are_rejected():
    ts = np.array([0, 2 * SECOND, SECOND], dtype="int64")
    with pytest.raises(ValueError, match="strictly increasing"):
        build_history_features(ts, np.arange(3, dtype=float), spec=SPEC)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        build_history_features(_ts(5), np.zeros(4), spec=SPEC)


# --- scope: pooled vs per-cell ------------------------------------------------
def test_grouped_history_reads_only_that_groups_rows():
    """Per-cell scope must not let one mode's pulse energy appear in the other's features."""
    ts = _ts(8)
    y = np.array([0.0, 100.0, 1.0, 200.0, 2.0, 300.0, 3.0, 400.0])
    group = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    spec = HistorySpec(lags=(1,), windows=(), include_dt=False)
    feats = build_history_features(ts, y, spec=spec, group=group)
    lag1 = feats[:, 0]
    # group 0 rows are indices 0,2,4,6 -> lags are NaN, 0, 1, 2 (never 100/200/300)
    np.testing.assert_allclose(lag1[[2, 4, 6]], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(lag1[[3, 5, 7]], [100.0, 200.0, 300.0])
    assert np.isnan(lag1[0]) and np.isnan(lag1[1])


def test_pooled_and_grouped_scopes_actually_differ():
    """If they ever coincide, the scope control in the ceiling run is measuring nothing."""
    ts = _ts(20)
    y = np.tile([0.1, 5.0], 10)
    group = np.tile([0, 1], 10)
    pooled = build_history_features(ts, y, spec=SPEC)
    per_cell = build_history_features(ts, y, spec=SPEC, group=group)
    assert not _same(pooled, per_cell)


# --- the train/holdout guarantee ---------------------------------------------
def _interleaved_split(n: int = 60) -> np.ndarray:
    """A train mask with training rows LATER IN TIME than some holdout rows -- the SXR shape."""
    is_train = np.zeros(n, dtype=bool)
    is_train[: n // 2] = True
    is_train[n // 2 + 5 : n // 2 + 12] = True  # a late training block, after holdout rows opened
    return is_train


def test_no_holdout_label_reaches_a_training_rows_features():
    rng = np.random.default_rng(1)
    n = 60
    ts, y = _ts(n), rng.normal(size=n)
    is_train = _interleaved_split(n)
    holdout_idx = int(np.flatnonzero(~is_train)[0])
    assert holdout_idx < int(np.flatnonzero(is_train)[-1]), "fixture must interleave to be a test"

    base = build_split_history(ts, y, is_train=is_train, spec=SPEC)
    bumped = y.copy()
    bumped[holdout_idx] += 999.0
    after = build_split_history(ts, bumped, is_train=is_train, spec=SPEC)

    assert _same(base[is_train], after[is_train]), "a holdout label reached a training row -- LEAK"


def test_a_union_wide_build_would_have_leaked_which_is_why_the_split_build_exists():
    """The negative control for the test above: prove the naive construction really does leak."""
    rng = np.random.default_rng(2)
    n = 60
    ts, y = _ts(n), rng.normal(size=n)
    is_train = _interleaved_split(n)
    holdout_idx = int(np.flatnonzero(~is_train)[0])
    bumped = y.copy()
    bumped[holdout_idx] += 999.0

    naive_a = build_history_features(ts, y, spec=SPEC)
    naive_b = build_history_features(ts, bumped, spec=SPEC)
    assert not _same(naive_a[is_train], naive_b[is_train])


def test_holdout_rows_may_still_reach_back_into_the_training_block():
    """The guarantee is one-directional: a monitor at deployment does have the training history."""
    rng = np.random.default_rng(3)
    n = 60
    ts, y = _ts(n), rng.normal(size=n)
    is_train = np.zeros(n, dtype=bool)
    is_train[: n // 2] = True
    train_idx = n // 2 - 1

    base = build_split_history(ts, y, is_train=is_train, spec=SPEC)
    bumped = y.copy()
    bumped[train_idx] += 999.0
    after = build_split_history(ts, bumped, is_train=is_train, spec=SPEC)
    assert not _same(base[~is_train][:3], after[~is_train][:3])


def test_split_history_is_still_causal_within_the_holdout():
    rng = np.random.default_rng(4)
    n, t = 60, 45
    ts, y = _ts(n), rng.normal(size=n)
    is_train = _interleaved_split(n)
    base = build_split_history(ts, y, is_train=is_train, spec=SPEC)
    bumped = y.copy()
    bumped[t] += 999.0
    after = build_split_history(ts, bumped, is_train=is_train, spec=SPEC)
    assert _same(base[: t + 1], after[: t + 1])


# --- the arm set: the control that makes the mode question answerable ---------
def test_the_primary_pair_differs_in_exactly_the_mode_block():
    """4 vs 3 is the whole experiment. If the pair ever differed in more than the mode block, the
    margin would answer a different question than the one the run was built to ask."""
    hi, lo = PRIMARY_PAIR
    assert set(ARM_BLOCKS[hi]) - set(ARM_BLOCKS[lo]) == {"mode"}
    assert set(ARM_BLOCKS[lo]) - set(ARM_BLOCKS[hi]) == set()


def test_the_corroborating_pair_also_differs_in_exactly_the_mode_block():
    hi, lo = CORROBORATING_PAIR
    assert set(ARM_BLOCKS[hi]) - set(ARM_BLOCKS[lo]) == {"mode"}
    assert set(ARM_BLOCKS[lo]) - set(ARM_BLOCKS[hi]) == set()


def test_the_five_requested_information_sets_are_all_present():
    for arm in (
        "controls",
        "history",
        "history_controls",
        "history_controls_mode",
        "history_mode",
    ):
        assert arm in ARM_BLOCKS


def test_assemble_stacks_blocks_in_the_declared_order():
    blocks = {
        "history": np.array([[1.0], [2.0]]),
        "controls": np.array([[10.0, 11.0], [20.0, 21.0]]),
        "mode": np.array([[1.0, 0.0], [0.0, 1.0]]),
    }
    x = assemble_features(blocks, "history_controls_mode")
    np.testing.assert_allclose(x, [[1, 10, 11, 1, 0], [2, 20, 21, 0, 1]])
    # and the pair really is a prefix: dropping mode leaves the same columns in the same places
    np.testing.assert_allclose(assemble_features(blocks, "history_controls"), x[:, :3])


def test_assemble_rejects_a_missing_block_and_an_unknown_arm():
    with pytest.raises(ValueError, match="needs blocks"):
        assemble_features({"history": np.zeros((2, 1))}, "history_controls")
    with pytest.raises(ValueError, match="unknown arm"):
        assemble_features({"controls": np.zeros((2, 1))}, "nonsense")


def test_assemble_rejects_blocks_that_disagree_on_row_count():
    with pytest.raises(ValueError, match="row count"):
        assemble_features(
            {"history": np.zeros((3, 1)), "controls": np.zeros((2, 1))}, "history_controls"
        )


# --- the mode flag itself -----------------------------------------------------
def test_mode_onehot_is_sorted_and_exhaustive():
    hot = mode_onehot(["xleap", "sase", "sase"], ["sase", "xleap"])
    np.testing.assert_allclose(hot, [[0, 1], [1, 0], [1, 0]])  # columns sorted: sase, xleap
    assert hot.sum() == 3


def test_mode_onehot_rejects_an_unlisted_mode():
    with pytest.raises(ValueError, match="not in all_modes"):
        mode_onehot(["seeded"], ["sase", "xleap"])


# --- spec validation ----------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs",
    [
        {"lags": (0,)},
        {"lags": (-1,)},
        {"windows": (0,)},
        {"lags": (1, 1)},
        {"windows": (5, 5)},
    ],
)
def test_bad_specs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        HistorySpec(**kwargs)


def test_an_empty_spec_is_rejected():
    with pytest.raises(ValueError, match="no columns"):
        HistorySpec(lags=(), windows=(), include_dt=False)


# --- the probe's arm list -----------------------------------------------------
def _load_probe():
    return load_script("probe_history_ceiling", module_name="probe_history_ceiling_undertest")


def test_probe_arm_list_pairs_4_and_3_at_every_scope_and_cadence():
    probe = _load_probe()
    arms = probe.build_arms(scopes=("hpool", "hcell"), cadences=("once", "rolling"), with_mlp=True)
    names = {a.name for a in arms}
    assert len(names) == len(arms), "duplicate arm names would collide on the npz filenames"
    for scope in ("hpool", "hcell"):
        for cadence in ("once", "rolling"):
            assert f"gbt_{cadence}_history_controls_{scope}" in names
            assert f"gbt_{cadence}_history_controls_mode_{scope}" in names
    # the controls-only baseline carries no history, so it is fitted once, not once per scope
    assert sum(a.features == "controls" and a.cadence == "rolling" for a in arms) == 1


def test_probe_arm_names_are_filesystem_safe():
    probe = _load_probe()
    arms = probe.build_arms(scopes=("hpool", "hcell"), cadences=("once", "rolling"), with_mlp=True)
    for arm in arms:
        assert "__" not in arm.name, "'__' is the arm/cell separator in the dump filename"
        assert arm.name.replace("_", "").isalnum()
