"""GBT yardstick: a feature-aware, causally-refit rolling quantile baseline (optional ``[baselines]``).

A gradient-boosted quantile regressor is the honest feature-aware companion to the feature-blind
rolling climatology. The NN is mandated by the serving contract, so the GBT is a **yardstick, not a
deliverable-threat**: it answers "how much of the model's CRPS-skill is just a strong tabular learner
on the same inputs?" without threatening the deliverable.

Registered discipline (see ``paper/preregistration-distributional.md``), enforced here:
- **Same raw input features the NN receives** -- the caller passes the model's own ``x`` batches,
  never trunk features (that would make it a probe of our representation, not an independent yardstick).
- **Per-cell GBTs** -- one regressor per cell, scored against that cell's climatology (the caller
  drives this by passing one cell's holdout at a time).
- **Causal rolling refit** -- each fit uses only the preceding ``window`` rows (strictly before the
  evaluation row); refit at a fixed ``refit_every`` row cadence; the first ``window`` rows are
  cold-start (NaN) so they mask out on the same subset climatology masks.
- **``HistGradientBoostingRegressor(loss="quantile")``**, one model per quantile level, on the exact
  tau grid the CRPS integrates over (identical scoring code path). Independent per-level fits can
  cross, so the returned vector is sorted per row.

Requires scikit-learn >= 1.1 (the ``quantile`` loss on the histogram booster). ``gbt_available()`` is
False when the extra is absent, and callers must then report a LOUD null (never a silent gap).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "gbt_available",
    "GBT_UNAVAILABLE_MSG",
    "rolling_gbt_quantiles",
    "gbt_skill_vs_climatology",
]

GBT_UNAVAILABLE_MSG = (
    "baselines extra not installed (pip install -e '.[baselines]'); GBT yardstick skipped"
)


def gbt_available() -> bool:
    """Whether the optional ``[baselines]`` extra (scikit-learn >= 1.1) is importable."""
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401
    except Exception:
        return False
    return True


def _fit_predict_block(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_pred: np.ndarray,
    taus: np.ndarray,
    max_iter: int,
    random_state: int,
) -> np.ndarray:
    """Fit the per-tau model set on one trailing window and predict its block ``[B, K]`` (sorted)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    preds = np.stack(
        [
            HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(tau),
                max_iter=max_iter,
                random_state=random_state,
            )
            .fit(x_tr, y_tr)
            .predict(x_pred)
            for tau in taus
        ],
        axis=1,
    )
    return np.sort(preds, axis=1)  # enforce monotone across independent per-level fits


def rolling_gbt_quantiles(
    x: np.ndarray,
    y: np.ndarray,
    taus: np.ndarray,
    *,
    window: int,
    refit_every: int,
    max_iter: int = 150,
    random_state: int = 0,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Causal rolling GBT quantile forecast ``[N, K]`` over a time-ordered ``(x, y)`` (NaN cold-start).

    For each row ``t >= window`` the model set is (re)fit every ``refit_every`` rows on the strictly
    preceding block ``x[t-window:t], y[t-window:t]`` -- never row ``t`` or later -- then predicts the
    ``taus`` quantiles at ``x[t]``. Rows ``t < window`` (cold start) are left NaN so they drop out on
    the same subset climatology masks. Per-row predictions are sorted so independent per-level fits
    never cross. Raises if scikit-learn is unavailable (guard with :func:`gbt_available`).

    Performance-only parallelism (results bit-identical to the serial loop): each refit block --
    fit at ``t`` on ``x[t-window:t]``, predict rows ``[t, t+refit_every)`` -- depends ONLY on its own
    trailing window, so blocks run concurrently via joblib (ships with scikit-learn). ``n_jobs``
    defaults to ``$SLURM_CPUS_PER_TASK`` when set, else all cores. The registered design constants
    (window, refit cadence, tau grid, max_iter, random_state) are untouched.
    """
    import os

    from joblib import Parallel, delayed

    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64").reshape(-1)
    taus = np.asarray(taus, dtype="float64")
    if x.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"x must be [N, F] aligned with y [N]; got {x.shape}, {y.shape}")
    if window < 2 or refit_every < 1:
        raise ValueError("window >= 2 and refit_every >= 1 required")
    if n_jobs is None:
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or -1
    n, k = y.shape[0], taus.shape[0]
    q = np.full((n, k), np.nan, dtype="float64")
    # Same refit schedule as the serial loop: first fit at t=window, then every refit_every rows;
    # the models fit at ``s`` serve rows [s, s+refit_every).
    starts = list(range(window, n, refit_every))
    blocks = Parallel(
        n_jobs=n_jobs
    )(
        delayed(_fit_predict_block)(
            x[s - window : s],  # strictly past -> causal
            y[s - window : s],
            x[s : min(s + refit_every, n)],
            taus,
            max_iter,
            random_state,
        )
        for s in starts
    )
    for s, block in zip(starts, blocks):
        q[s : s + block.shape[0]] = block
    return q


def gbt_skill_vs_climatology(
    x: np.ndarray,
    y: np.ndarray,
    taus: np.ndarray,
    clim_q: np.ndarray,
    valid: np.ndarray,
    *,
    window: int,
    refit_every: int,
) -> float | None:
    """GBT CRPS-skill vs the SAME rolling climatology on the SAME masked subset -- or None if absent.

    ``clim_q``/``valid`` come from :func:`xfel.evaluate.dist_metrics.rolling_climatology_quantiles`
    on the identical holdout, so the GBT yardstick and the model share one climatology denominator and
    one cold-start-masked evaluation subset (the registered fair-yardstick discipline). Returns None
    when the ``[baselines]`` extra is absent (the caller reports a LOUD null) or no rows survive the
    mask. Model-independent -- callers may compute it once per holdout and reuse.
    """
    from xfel.evaluate.dist_metrics import crps_from_quantiles, skill_score

    if not gbt_available():
        return None
    q_gbt = rolling_gbt_quantiles(x, y, taus, window=window, refit_every=refit_every)
    gmask = np.asarray(valid) & np.isfinite(q_gbt).all(axis=1)
    if not gmask.any():
        return None
    crps_gbt = crps_from_quantiles(q_gbt[gmask], y[gmask], taus)
    crps_clim = crps_from_quantiles(np.asarray(clim_q)[gmask], y[gmask], taus)
    return float(skill_score(crps_gbt, crps_clim))
