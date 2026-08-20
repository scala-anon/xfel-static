"""Matched-freshness baselines, slicing, and the block bootstrap.

These pin the REFERENCES, not a model. That is the point: the 2026-08-09 audit killed a headline
claim because a baseline was untuned and its window mislabelled in time, so the baseline family now
has tests of its own -- especially the schedule alignment between ``blocked_level`` and the rolling
refit it is supposed to match. If those two ever drift apart, the "matched information" claim
silently becomes false while every number still looks plausible.
"""

from __future__ import annotations

import numpy as np
import pytest

from xfel.evaluate.freshness import (
    LCLS_RUNS,
    blocked_level,
    bootstrap_delta_r2,
    cap_arrays,
    common_mask,
    era_labels,
    era_windows,
    format_era_windows,
    metric_set,
    persistence,
    rolling_mean,
    run_labels,
    window_span_minutes,
)


# --- metrics -----------------------------------------------------------------
def test_metric_set_is_exact_on_a_known_case():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    p = np.array([0.0, 1.0, 2.0, 4.0])  # one unit of error on the last row
    m = metric_set(y, p)
    assert m["n"] == 4
    assert m["rmse"] == pytest.approx(0.5)
    assert m["mae"] == pytest.approx(0.25)
    assert m["medae"] == pytest.approx(0.0)  # robust pair diverges from the tail-sensitive pair
    assert m["r2"] == pytest.approx(1.0 - 0.25 / np.var(y))


def test_metric_set_scores_only_rows_finite_in_both():
    y = np.array([1.0, 2.0, np.nan, 4.0])
    p = np.array([1.0, np.nan, 3.0, 4.0])
    assert metric_set(y, p)["n"] == 2


def test_metric_set_survives_an_empty_overlap():
    m = metric_set(np.array([1.0, 2.0]), np.array([np.nan, np.nan]))
    assert m["n"] == 0 and np.isnan(m["rmse"])


# --- the fair-comparison mask ------------------------------------------------
def test_common_mask_intersects_cold_starts():
    a = np.array([np.nan, 1.0, 1.0, 1.0])
    b = np.array([np.nan, np.nan, 2.0, 2.0])
    assert common_mask(a, b).tolist() == [False, False, True, True]


def test_common_mask_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        common_mask(np.zeros(3), np.zeros(4))


# --- the matched-freshness reference -----------------------------------------
def test_blocked_level_matches_the_rolling_refit_schedule_exactly():
    """The whole claim rests on this alignment: same starts, same horizon, same cold start.

    Replicates ``fit_rolling``'s block loop and asserts the coverage is identical, so "the mean of
    the same labels the refit consumed" is literally true rather than approximately true.
    """
    y = np.arange(100, dtype=float)
    window, refit_every = 20, 7
    got = blocked_level(y, window=window, refit_every=refit_every)

    expected = np.full(len(y), np.nan)
    for t in range(window, len(y), refit_every):
        stop = min(t + refit_every, len(y))
        expected[t:stop] = y[t - window : t].mean()

    np.testing.assert_allclose(got, expected, equal_nan=True)
    assert np.isnan(got[:window]).all(), "cold start must mirror fit_rolling's [0, window) NaN"
    assert np.isfinite(got[window:]).all(), "every post-cold-start row must be covered"


def test_blocked_level_holds_one_value_across_a_block():
    y = np.arange(50, dtype=float)
    out = blocked_level(y, window=10, refit_every=5)
    assert len(set(out[10:15])) == 1, "the level is HELD for refit_every rows, not recomputed"
    assert out[10] != out[15], "and it refreshes at the next block start"


def test_blocked_level_rejects_nonpositive_schedule():
    with pytest.raises(ValueError, match="must be positive"):
        blocked_level(np.zeros(10), window=0, refit_every=5)


# --- the tuned baseline family ----------------------------------------------
def test_rolling_mean_is_causal_and_trailing():
    y = np.arange(10, dtype=float)
    out = rolling_mean(y, 3)
    assert np.isnan(out[:3]).all()
    assert out[3] == pytest.approx(1.0)  # mean(y[0:3]) -- strictly PAST rows
    assert out[9] == pytest.approx(7.0)  # mean(y[6:9])


def test_rolling_mean_ignores_nan_labels():
    y = np.array([1.0, np.nan, 3.0, 5.0])
    assert rolling_mean(y, 3)[3] == pytest.approx(2.0)  # mean of the 2 finite entries


def test_rolling_mean_returns_all_nan_when_shorter_than_its_window():
    assert np.isnan(rolling_mean(np.arange(5, dtype=float), 10)).all()


def test_persistence_carries_the_last_label_forward():
    y = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(persistence(y), [np.nan, 1.0, 2.0], equal_nan=True)


# --- what a window means in TIME (the check that would have caught claim D) ---
def test_window_span_reports_wall_clock_not_row_count():
    minute = 60_000_000_000
    dense = np.arange(0, 100 * minute, minute, dtype="int64")  # 1 row/min
    sparse = np.arange(0, 100 * 60 * minute, 60 * minute, dtype="int64")  # 1 row/hour
    assert window_span_minutes(dense, 10)["median_min"] == pytest.approx(10.0)
    assert window_span_minutes(sparse, 10)["median_min"] == pytest.approx(600.0)


def test_window_span_is_nan_when_the_window_exceeds_the_data():
    ts = np.arange(5, dtype="int64") * 60_000_000_000
    assert np.isnan(window_span_minutes(ts, 10)["median_min"])


# --- slicing -----------------------------------------------------------------
def _ts(*iso: str) -> np.ndarray:
    return np.array([np.datetime64(s, "ns") for s in iso]).astype("int64")


def test_era_labels_cut_at_the_delivery_gap():
    ts = _ts("2025-12-01", "2025-12-02", "2026-05-01", "2026-05-02")
    assert era_labels(ts, 30.0).tolist() == [0, 0, 1, 1]


def test_era_cut_is_invariant_across_the_14_to_45_day_band():
    ts = _ts("2025-12-01", "2025-12-02", "2026-05-01", "2026-05-02")
    assert {len(set(era_labels(ts, t).tolist())) for t in (14.0, 21.0, 30.0, 45.0)} == {2}


def test_era_windows_state_dates_duration_and_rows_per_era():
    # S1a: the split is per-cell by row count, so "era 0" is a different calendar period on each
    # cell -- these windows are what every side-by-side era table must print.
    ts = _ts("2025-12-01", "2025-12-02", "2026-05-01", "2026-05-02", "2026-05-03")
    wins = era_windows(ts, 30.0)
    assert [w["era"] for w in wins] == [0, 1]
    assert (wins[0]["start"], wins[0]["end"], wins[0]["n"]) == ("2025-12-01", "2025-12-02", 2)
    assert wins[0]["days"] == pytest.approx(1.0)
    assert (wins[1]["start"], wins[1]["end"], wins[1]["n"]) == ("2026-05-01", "2026-05-03", 3)
    assert wins[1]["days"] == pytest.approx(2.0)


def test_format_era_windows_is_one_readable_line():
    ts = _ts("2025-12-01", "2025-12-02", "2026-05-01", "2026-05-02")
    line = format_era_windows(ts, 30.0)
    assert "era 0: 2025-12-01..2025-12-02 (1.0 d, 2 rows)" in line
    assert "era 1: 2026-05-01..2026-05-02 (1.0 d, 2 rows)" in line


def test_run_labels_split_the_holdout_at_the_run_25_26_boundary():
    ts = _ts("2025-12-04", "2026-05-20", "2026-06-01")
    assert run_labels(ts).tolist() == ["Run 25", "Run 26", "Run 26"]


def test_run_boundary_agrees_with_the_gap_cut_on_holdout_shaped_data():
    """Both cuts must agree HERE -- the corpus has no rows between 2026-01 and 2026-04.

    Asserted rather than assumed, because the two disagree in general: a machine change without a
    delivery gap is invisible to the gap heuristic, which is precisely the corpus-walk-forward case.
    """
    # Era 0 delivers roughly weekly through Nov-Dec (Run 25); the restart block is Run 26.
    ts = _ts(
        "2025-11-01",
        "2025-11-08",
        "2025-11-15",
        "2025-11-22",
        "2025-12-04",
        "2026-05-20",
        "2026-05-27",
        "2026-06-01",
    )
    by_gap = era_labels(ts, 30.0)
    by_run = run_labels(ts)
    same_era = [bool(v == by_gap[0]) for v in by_gap]
    same_run = [bool(v == by_run[0]) for v in by_run]
    assert same_era == same_run == [True] * 5 + [False] * 3


def test_no_run_period_claims_a_machine_without_provenance():
    assert {r.machine for r in LCLS_RUNS} <= {"SC", "Cu", "SC+Cu"}
    assert all(r.start < r.end for r in LCLS_RUNS)


# --- cap sensitivity ---------------------------------------------------------
def test_cap_clips_truth_and_prediction_alike():
    y, p = cap_arrays(np.array([0.5, 12.0]), np.array([0.4, 20.0]), 10.0)
    np.testing.assert_allclose(y, [0.5, 10.0])
    np.testing.assert_allclose(p, [0.4, 10.0])


def test_cap_none_is_a_no_op():
    y0, p0 = np.array([0.5, 12.0]), np.array([0.4, 20.0])
    y, p = cap_arrays(y0, p0, None)
    np.testing.assert_allclose(y, y0)
    np.testing.assert_allclose(p, p0)


def test_capping_hands_a_level_tracker_exact_zero_error_above_the_cap():
    """The mechanism that makes censored numbers untrustworthy, pinned as an executable fact.

    Both truth and a flat prediction collapse onto the ceiling, so error there vanishes -- which
    is why a winsorized holdout inflates level-tracking arms specifically.
    """
    y = np.array([5.0, 20.0, 30.0])
    flat = np.full(3, 10.0)
    assert metric_set(*cap_arrays(y, flat, 10.0))["mae"] == pytest.approx(5.0 / 3)
    assert metric_set(y, flat)["mae"] == pytest.approx((5.0 + 10.0 + 20.0) / 3)


# --- significance ------------------------------------------------------------
def test_bootstrap_detects_a_clear_win():
    rng = np.random.default_rng(0)
    y = np.cumsum(rng.normal(size=3000))
    good = y + rng.normal(scale=0.1, size=3000)
    bad = y + rng.normal(scale=3.0, size=3000)
    out = bootstrap_delta_r2(y, good, bad, block=200, n_boot=200, seed=1)
    assert out["delta"] > 0 and out["p_le_zero"] < 0.05 and out["lo"] > 0


def test_bootstrap_reports_no_difference_for_identical_arms():
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.normal(size=2000))
    p = y + rng.normal(scale=0.5, size=2000)
    out = bootstrap_delta_r2(y, p, p.copy(), block=200, n_boot=100, seed=3)
    assert out["delta"] == pytest.approx(0.0)
    assert out["lo"] == pytest.approx(0.0) and out["hi"] == pytest.approx(0.0)


def test_bootstrap_scores_both_arms_on_the_shared_rows_only():
    rng = np.random.default_rng(4)
    y = np.cumsum(rng.normal(size=1500))
    a = y + rng.normal(scale=0.2, size=1500)
    b = y + rng.normal(scale=0.2, size=1500)
    b[:400] = np.nan  # a later cold start must not be scored against a's full coverage
    assert bootstrap_delta_r2(y, a, b, block=100, n_boot=50, seed=5)["n"] == 1100


def test_bootstrap_declines_when_the_block_exceeds_the_sample():
    out = bootstrap_delta_r2(np.arange(50.0), np.arange(50.0), np.arange(50.0), block=100)
    assert out["n"] == 50 and np.isnan(out["delta"])
