"""Unit tests for the distributional scoring core (:mod:`xfel.evaluate.dist_metrics`)."""

from __future__ import annotations

import numpy as np

from xfel.evaluate.dist_metrics import (
    central_interval,
    crps_from_quantiles,
    pit_ks,
    rolling_climatology_quantiles,
    skill_score,
    sliced_pit,
    winkler_score,
)


def _fine_taus() -> np.ndarray:
    return np.linspace(0.01, 0.99, 99)


def test_crps_deterministic_forecast_is_mae() -> None:
    # All quantile columns equal a constant c -> the pinball integrand is linear in tau, so with the
    # linear endpoint extrapolation CRPS reduces to |y - c| to MACHINE PRECISION (the degenerate
    # limit). Locked tight so the endpoint handling can never silently regress to truncation.
    taus = _fine_taus()
    y = np.array([1.0, 2.0, 3.0])
    c = 2.0
    q = np.full((3, taus.size), c)
    crps = crps_from_quantiles(q, y, taus, per_obs=True)
    np.testing.assert_allclose(crps, np.abs(y - c), rtol=1e-12, atol=1e-12)
    # grid-independence of the degenerate limit: a coarse grid must give the same exact answer.
    coarse = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    crps_coarse = crps_from_quantiles(np.full((3, 5), c), y, coarse, per_obs=True)
    np.testing.assert_allclose(crps_coarse, np.abs(y - c), rtol=1e-12, atol=1e-12)


def test_crps_sharper_calibrated_forecast_scores_lower() -> None:
    # Two calibrated forecasts for N(0,sigma) data; the sharper (correct-width) one wins on CRPS.
    rng = np.random.default_rng(0)
    taus = _fine_taus()
    y = rng.normal(0.0, 1.0, size=5000)
    from scipy.stats import norm

    tight = norm.ppf(taus, loc=0.0, scale=1.0)[None, :].repeat(y.size, axis=0)
    wide = norm.ppf(taus, loc=0.0, scale=3.0)[None, :].repeat(y.size, axis=0)
    assert crps_from_quantiles(tight, y, taus) < crps_from_quantiles(wide, y, taus)


def test_winkler_inside_is_width_outside_penalized() -> None:
    lower = np.array([0.0, 0.0])
    upper = np.array([1.0, 1.0])
    inside = winkler_score(lower[:1], upper[:1], np.array([0.5]), alpha=0.2)
    assert inside == 1.0  # width only
    below = winkler_score(lower[:1], upper[:1], np.array([-1.0]), alpha=0.2)
    assert below == 1.0 + (2.0 / 0.2) * 1.0  # width + penalty for missing low


def test_central_interval_picks_right_columns() -> None:
    taus = np.array([0.1, 0.5, 0.9])
    q = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    lo, hi = central_interval(q, taus, alpha=0.2)
    np.testing.assert_array_equal(lo, [1.0, 4.0])
    np.testing.assert_array_equal(hi, [3.0, 6.0])


def test_pit_ks_uniform_is_small_skewed_is_large() -> None:
    rng = np.random.default_rng(1)
    uni = rng.uniform(0.0, 1.0, size=10000)
    skew = rng.uniform(0.0, 1.0, size=10000) ** 3  # piled toward 0
    assert pit_ks(uni) < 0.03
    assert pit_ks(skew) > 0.2


def test_sliced_pit_localizes_miscalibration() -> None:
    rng = np.random.default_rng(2)
    good = rng.uniform(0.0, 1.0, size=5000)
    bad = rng.uniform(0.0, 1.0, size=5000) ** 2
    pit = np.concatenate([good, bad])
    labels = np.array(["good"] * 5000 + ["bad"] * 5000)
    rep = sliced_pit(pit, labels)
    assert rep["good"]["ks"] < 0.03 < rep["bad"]["ks"]
    assert rep["good"]["n"] == 5000


def test_skill_score_signs() -> None:
    assert skill_score(0.5, 1.0) == 0.5  # halves the baseline error
    assert skill_score(1.0, 1.0) == 0.0  # tie
    assert skill_score(2.0, 1.0) == -1.0  # worse than baseline
    assert np.isnan(skill_score(0.5, 0.0))  # nothing to beat


def test_rolling_climatology_is_causal_and_masks_cold_start() -> None:
    y = np.arange(10.0)
    taus = np.array([0.25, 0.5, 0.75])
    q, valid = rolling_climatology_quantiles(y, taus, window=4, min_history=4)
    # first 4 positions lack 4 priors -> invalid; position 4 uses y[0:4]
    assert not valid[:4].any() and valid[4:].all()
    np.testing.assert_allclose(q[4], np.quantile(y[0:4], taus))
    # causal: position t never uses y[t] or later
    assert q[5][1] == np.quantile(y[1:5], 0.5)


def test_crps_skill_of_model_beats_climatology() -> None:
    # A feature-informed forecast should have positive CRPS-skill vs rolling climatology.
    from scipy.stats import norm

    rng = np.random.default_rng(3)
    taus = _fine_taus()
    n = 4000
    signal = rng.normal(0.0, 1.0, size=n)
    y = signal + rng.normal(0.0, 0.3, size=n)  # tight around a moving signal
    model_q = norm.ppf(taus, loc=signal[:, None], scale=0.3)  # sharp, signal-aware
    clim_q, valid = rolling_climatology_quantiles(y, taus, window=200)
    crps_model = crps_from_quantiles(model_q[valid], y[valid], taus)
    crps_clim = crps_from_quantiles(clim_q[valid], y[valid], taus)
    assert skill_score(crps_model, crps_clim) > 0.3
