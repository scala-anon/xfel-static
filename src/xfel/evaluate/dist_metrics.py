"""Distributional scoring for the gamma surrogate: CRPS, Winkler, sliced-PIT, and skill scores.

STEP 3 of the distributional build. These are *proper scores* on a probabilistic forecast, kept
representation-agnostic: a forecast enters as a quantile matrix ``Q [N, K]`` at levels ``taus`` (from
the gamma head's analytic quantiles, or from a feature-blind baseline's empirical quantiles), so the
same functions score the model, the rolling climatology, and the GBT yardstick with no special-casing.

- **CRPS** via the quantile decomposition ``CRPS = 2 integral_0^1 pinball_tau dtau`` (Gneiting &
  Ranjan): the trapezoidal rule over ``taus``, with the integrand linearly extrapolated to the
  ``tau = 0`` / ``tau = 1`` endpoints (exact for a deterministic forecast -> CRPS = MAE). The headline
  metric is **CRPS-skill vs rolling per-cell climatology** = ``1 - CRPS_model / CRPS_clim`` (>0 beats
  feature-blind; a degenerate model scores ~0).
- **Winkler / interval score** for the central ``(1 - alpha)`` band -- sharpness plus a miss penalty.
- **PIT** calibration: a KS-style deviation-from-uniform statistic, sliceable per cell / time-block /
  intensity-bin (miscalibration localized to a regime is what a pooled number hides).

Pure numpy -- no torch, no config, no I/O. The model's PIT/quantiles are produced upstream (the gamma
core) and handed in as arrays, so this module stays on the light path.
"""

from __future__ import annotations

import numpy as np

# np.trapz was renamed np.trapezoid in NumPy 2.0 (trapz removed). Bind whichever exists so the module
# works across the pinned range without a hard version floor.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # type: ignore[attr-defined]

__all__ = [
    "pinball_curve",
    "crps_from_quantiles",
    "winkler_score",
    "central_interval",
    "pit_ks",
    "sliced_pit",
    "skill_score",
    "rolling_climatology_quantiles",
]


def _check_quantiles(quantiles: np.ndarray, taus: np.ndarray) -> None:
    if quantiles.ndim != 2:
        raise ValueError(f"quantiles must be [N, K]; got shape {quantiles.shape}")
    if quantiles.shape[1] != taus.shape[0]:
        raise ValueError(f"K mismatch: quantiles K={quantiles.shape[1]} vs taus {taus.shape[0]}")
    if taus.ndim != 1 or np.any(np.diff(taus) <= 0):
        raise ValueError("taus must be 1-D strictly increasing")
    if np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError("taus must lie in (0, 1)")


def pinball_curve(quantiles: np.ndarray, y: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Per-level mean pinball loss ``[K]`` -- the integrand of the CRPS decomposition.

    ``rho_tau(y, q) = (tau - 1{y < q}) (y - q)``, averaged over the ``N`` observations at each level.
    """
    quantiles = np.asarray(quantiles, dtype="float64")
    y = np.asarray(y, dtype="float64").reshape(-1, 1)
    taus = np.asarray(taus, dtype="float64")
    _check_quantiles(quantiles, taus)
    if y.shape[0] != quantiles.shape[0]:
        raise ValueError(f"N mismatch: quantiles {quantiles.shape[0]} vs y {y.shape[0]}")
    u = y - quantiles  # [N, K]
    loss = np.where(u >= 0.0, taus * u, (taus - 1.0) * u)  # pinball, [N, K]
    return loss.mean(axis=0)


def crps_from_quantiles(
    quantiles: np.ndarray, y: np.ndarray, taus: np.ndarray, *, per_obs: bool = False
) -> np.ndarray | float:
    """CRPS via ``2 * integral pinball_tau dtau`` (trapezoid over ``taus``).

    Returns the mean CRPS (float) or, with ``per_obs``, the per-observation CRPS ``[N]``. The integrand
    is integrated over the full ``[0, 1]`` by **linearly extrapolating** it to the ``tau = 0`` and
    ``tau = 1`` endpoints from the two nearest grid points (rather than truncating at the grid edges).
    This is exact for a deterministic forecast (all columns equal -> the integrand is linear in tau ->
    CRPS = MAE, the degenerate limit) and removes the ~``(1 - (tau_max - tau_min))`` truncation bias
    from the absolute score in general. Pass a reasonably fine interior ``taus`` grid; accuracy
    improves with grid density.
    """
    quantiles = np.asarray(quantiles, dtype="float64")
    y = np.asarray(y, dtype="float64").reshape(-1, 1)
    taus = np.asarray(taus, dtype="float64")
    _check_quantiles(quantiles, taus)
    u = y - quantiles
    loss = np.where(u >= 0.0, taus * u, (taus - 1.0) * u)  # [N, K]
    if per_obs:
        return 2.0 * _crps_integral(loss, taus)
    return float(2.0 * _crps_integral(loss.mean(axis=0), taus))


def _crps_integral(loss: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Integrate the pinball curve over ``[0, 1]`` along the last axis, linear-extrapolating endpoints.

    ``loss`` is ``[..., K]`` at levels ``taus [K]``. The integrand's tau=0 / tau=1 values are recovered
    by linear extrapolation from the two nearest grid points -- exact when the integrand is linear in
    tau (the constant-forecast case), a small correction otherwise.
    """
    g_left = loss[..., 0] - taus[0] * (loss[..., 1] - loss[..., 0]) / (taus[1] - taus[0])
    g_right = loss[..., -1] + (1.0 - taus[-1]) * (loss[..., -1] - loss[..., -2]) / (
        taus[-1] - taus[-2]
    )
    grid = np.concatenate(([0.0], taus, [1.0]))
    padded = np.concatenate([g_left[..., None], loss, g_right[..., None]], axis=-1)
    return _trapezoid(padded, grid, axis=-1)


def central_interval(
    quantiles: np.ndarray, taus: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the central ``(1 - alpha)`` band ``(lower, upper)`` from a quantile matrix.

    Picks the columns nearest ``alpha/2`` and ``1 - alpha/2``; raises if the grid does not bracket
    them within a small tolerance (the caller must supply those levels).
    """
    taus = np.asarray(taus, dtype="float64")
    lo_t, hi_t = alpha / 2.0, 1.0 - alpha / 2.0
    lo_i = int(np.argmin(np.abs(taus - lo_t)))
    hi_i = int(np.argmin(np.abs(taus - hi_t)))
    if abs(taus[lo_i] - lo_t) > 1e-6 or abs(taus[hi_i] - hi_t) > 1e-6:
        raise ValueError(f"taus must include {lo_t} and {hi_t} for a {1 - alpha:g} interval")
    q = np.asarray(quantiles, dtype="float64")
    return q[:, lo_i], q[:, hi_i]


def winkler_score(lower: np.ndarray, upper: np.ndarray, y: np.ndarray, alpha: float) -> float:
    """Mean Winkler (interval) score for a central ``(1 - alpha)`` band -- lower is better.

    ``IS = (u - l) + (2/alpha)(l - y) 1{y < l} + (2/alpha)(y - u) 1{y > u}``: the band width plus a
    ``2/alpha`` penalty for each miss. Rewards a sharp band that still covers.
    """
    lower = np.asarray(lower, dtype="float64")
    upper = np.asarray(upper, dtype="float64")
    y = np.asarray(y, dtype="float64")
    if not (lower.shape == upper.shape == y.shape):
        raise ValueError(f"shape mismatch: lower {lower.shape}, upper {upper.shape}, y {y.shape}")
    width = upper - lower
    below = np.where(y < lower, (2.0 / alpha) * (lower - y), 0.0)
    above = np.where(y > upper, (2.0 / alpha) * (y - upper), 0.0)
    return float(np.mean(width + below + above))


def pit_ks(pit: np.ndarray) -> float:
    """Kolmogorov statistic of the PIT against ``Uniform(0, 1)`` -- 0 is perfectly calibrated.

    ``max_p |F_emp(p) - p|`` over the sorted PIT values. A pure, dependency-free calibration scalar
    (no scipy) that is sliceable; smaller = better calibrated.
    """
    p = np.sort(np.asarray(pit, dtype="float64"))
    n = p.size
    if n == 0:
        return float("nan")
    ecdf_hi = np.arange(1, n + 1) / n
    ecdf_lo = np.arange(0, n) / n
    return float(np.max(np.maximum(np.abs(ecdf_hi - p), np.abs(p - ecdf_lo))))


def sliced_pit(pit: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
    """Per-slice PIT calibration ``{label: {n, ks, mean}}`` -- localizes miscalibration.

    ``labels`` assigns each PIT value to a slice (cell key, time-block id, intensity-bin id). A
    calibrated slice has ``ks ~ 0`` and ``mean ~ 0.5``; a pooled number can hide a regime that is
    badly off, which is the whole point of slicing (per the design, per cell / time / intensity).
    """
    pit = np.asarray(pit, dtype="float64")
    labels = np.asarray(labels)
    if pit.shape[0] != labels.shape[0]:
        raise ValueError(f"pit N={pit.shape[0]} vs labels N={labels.shape[0]}")
    out: dict[str, dict[str, float]] = {}
    for lab in np.unique(labels):
        mask = labels == lab
        sub = pit[mask]
        out[str(lab)] = {"n": int(sub.size), "ks": pit_ks(sub), "mean": float(sub.mean())}
    return out


def skill_score(model_score: float, baseline_score: float) -> float:
    """``1 - model_score / baseline_score`` -- fraction of the baseline's error the model removes.

    ``> 0`` means the model beats the baseline (rolling climatology for CRPS); ``0`` is a degenerate
    tie; negative is worse than feature-blind. NaN if the baseline score is ~0 (nothing to beat).
    """
    if not np.isfinite(baseline_score) or abs(baseline_score) < 1e-12:
        return float("nan")
    return 1.0 - model_score / baseline_score


def rolling_climatology_quantiles(
    y: np.ndarray, taus: np.ndarray, *, window: int, min_history: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Feature-blind rolling-climatology quantile forecast for a per-cell target stream.

    For each position ``t`` returns the empirical ``taus``-quantiles of the preceding ``window``
    targets (a causal, leakage-free predictor -- the skill denominator for CRPS). Positions with
    fewer than ``min_history`` (default = ``window``) prior points are marked invalid via the returned
    boolean mask so the caller can score model and climatology on the same valid subset.

    Returns ``(clim_quantiles [N, K], valid [N] bool)``.
    """
    y = np.asarray(y, dtype="float64").reshape(-1)
    taus = np.asarray(taus, dtype="float64")
    if taus.ndim != 1 or np.any(np.diff(taus) <= 0):
        raise ValueError("taus must be 1-D strictly increasing")
    n = y.shape[0]
    k = taus.shape[0]
    min_hist = window if min_history is None else min_history
    if min_hist < 1:
        raise ValueError("min_history must be >= 1")
    q = np.full((n, k), np.nan, dtype="float64")
    valid = np.zeros(n, dtype=bool)
    for t in range(n):
        lo = max(0, t - window)
        hist = y[lo:t]
        if hist.size >= min_hist:
            q[t] = np.quantile(hist, taus)
            valid[t] = True
    return q, valid
