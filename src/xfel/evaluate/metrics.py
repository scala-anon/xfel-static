"""Per-mode evaluation metrics + the cross-cell forgetting check.

:func:`forgetting_matrix` scores every head against every cell's data; the off-diagonal
degradation is what justifies mode-aware CL. Behind the ``[model]`` extra (torch).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader

from xfel.core.cell import Cell
from xfel.evaluate.freshness import metric_set
from xfel.model.net import MultiTaskFELNet

__all__ = [
    "regression_metrics",
    "predict_arrays",
    "evaluate_model",
    "per_cell_metrics",
    "predict_quantile_arrays",
    "quantile_cell_metrics",
    "per_cell_quantile_metrics",
    "predict_gamma_arrays",
    "gamma_cell_metrics",
    "forgetting_row",
    "forgetting_matrix",
]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return ``{mae, medae, mse, rmse, r2, log_mae}`` for a pair of arrays.

    The shared core (``mae``/``medae``/``rmse``/``r2``) is
    :func:`xfel.evaluate.freshness.metric_set` -- one implementation project-wide, so the two
    metric paths cannot drift apart (E3). ``r2`` is NaN on zero-variance truth: a degenerate
    slice must fail visibly, not silently score "ties the mean" (E1). ``log_mae`` guards the
    intensity target spanning orders of magnitude (raw MAE is dominated by the high tail).
    """
    true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if true.shape != pred.shape:
        raise ValueError(f"shape mismatch: y_true {true.shape} vs y_pred {pred.shape}")

    core = metric_set(true, pred)
    err = pred - true
    return {
        "mae": core["mae"],
        "medae": core["medae"],
        "mse": float(np.mean(err**2)),
        "rmse": core["rmse"],
        "r2": core["r2"],
        "log_mae": float(np.mean(np.abs(np.log1p(pred) - np.log1p(true)))),
    }


@torch.no_grad()
def predict_arrays(
    model: MultiTaskFELNet, loader: DataLoader, cell: Cell | str
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_pred)`` 1-D arrays over ``loader`` in loader order.

    Loader order == frame order when the loader is unshuffled (the eval loaders are), so a
    time-sorted holdout frame's index aligns row-for-row with these arrays -- that alignment
    is what lets the caller plot prediction vs truth against real timestamps.
    """
    model.eval()
    device = next(model.parameters()).device
    preds: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for x, y in loader:
        preds.append(model(x.to(device), cell).cpu().numpy())
        targets.append(y.cpu().numpy())
    y_pred = np.concatenate(preds).reshape(-1) if preds else np.empty((0,), dtype=np.float64)
    y_true = np.concatenate(targets).reshape(-1) if targets else np.empty((0,), dtype=np.float64)
    return y_true, y_pred


def evaluate_model(
    model: MultiTaskFELNet, loader: DataLoader, cell: Cell | str
) -> dict[str, float]:
    """Score ``model``'s ``cell`` head over every batch in ``loader``."""
    y_true, y_pred = predict_arrays(model, loader, cell)
    return regression_metrics(y_true, y_pred)


def per_cell_metrics(
    model: MultiTaskFELNet, loaders: Mapping[Cell, DataLoader]
) -> dict[str, dict[str, float]]:
    """Metrics for each cell's own head on its own data, keyed by ``cell.key``.

    The diagonal of :func:`forgetting_matrix`, broken out as the first thing to report.
    """
    return {cell.key: evaluate_model(model, loader, cell) for cell, loader in loaders.items()}


@torch.no_grad()
def predict_quantile_arrays(
    model: MultiTaskFELNet, loader: DataLoader, cell: Cell | str
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true [N], quantiles [N, K])`` over ``loader`` in order (distributional mode only).

    Loader order == frame order for the unshuffled eval loaders, so the arrays align row-for-row
    with the holdout timestamps -- what lets the caller draw a quantile band against real time.
    """
    if getattr(model, "quantile_spec", None) is None:
        raise RuntimeError("predict_quantile_arrays requires a distributional (quantile) model")
    model.eval()
    device = next(model.parameters()).device
    qs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for x, y in loader:
        qs.append(model.forward_quantiles(x.to(device), cell).cpu().numpy())
        ys.append(y.cpu().numpy())
    k = model.quantile_spec.k
    quantiles = np.concatenate(qs) if qs else np.empty((0, k), dtype=np.float64)
    y_true = np.concatenate(ys).reshape(-1) if ys else np.empty((0,), dtype=np.float64)
    return y_true, quantiles


@torch.no_grad()
def predict_gamma_arrays(
    model: MultiTaskFELNet, loader: DataLoader, cell: Cell | str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(y_true [N], mu [N], phi [N])`` over ``loader`` in order (gamma mode only).

    ``mu`` is the gamma mean, ``phi`` the relative dispersion; analytic quantiles/PIT follow from the
    pair. Loader order == frame order, so the arrays align with the holdout timestamps for plotting.
    """
    if getattr(model, "distribution", None) != "gamma":
        raise RuntimeError("predict_gamma_arrays requires a gamma model")
    model.eval()
    device = next(model.parameters()).device
    mus, phis, ys = [], [], []
    for x, y in loader:
        mu, phi = model.forward_gamma(x.to(device), cell)
        mus.append(mu.reshape(-1).cpu().numpy())
        phis.append(phi.reshape(-1).cpu().numpy())
        ys.append(y.reshape(-1).cpu().numpy())
    if not ys:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty
    return np.concatenate(ys), np.concatenate(mus), np.concatenate(phis)


# Fine quantile grid for the CRPS integral + calibration; includes the 0.1/0.9 Winkler-80 band
# endpoints so central_interval can pull them exactly.
_CRPS_TAUS = tuple(sorted(set(np.round(np.linspace(0.02, 0.98, 49), 4).tolist()) | {0.1, 0.9}))
# Rolling-climatology window (holdout rows) = the feature-blind CRPS skill denominator.
_CLIM_WINDOW = 500
# Registered GBT-yardstick refit cadence (rows): each fit uses the preceding _CLIM_WINDOW rows and is
# refreshed every _GBT_REFIT_EVERY rows (fixed across all grid cells; see the preregistration).
_GBT_REFIT_EVERY = 200


@torch.no_grad()
def gamma_cell_metrics(
    model: MultiTaskFELNet,
    loader: DataLoader,
    cell: Cell | str,
    *,
    alpha: float = 0.2,
    clim_window: int = _CLIM_WINDOW,
    gbt: bool = False,
    gbt_refit_every: int = _GBT_REFIT_EVERY,
) -> dict[str, object]:
    """Distributional metrics for ``cell``'s gamma head on ``loader`` (gamma mode only).

    Point/calibration: ``mean_nll``, per-decile ``coverage``, ``p50_rmse``, ``mean_rmse``,
    ``pit_mean``, ``pit_ks`` (deviation-from-uniform; 0 = calibrated). Proper scores (STEP 3):
    ``crps`` and ``crps_skill`` (= ``1 - crps/crps_clim`` vs a causal rolling-climatology denominator,
    scored on the same cold-start-masked subset), ``winkler80`` (central 80% interval score), and
    ``pit_ks_by_intensity`` (sliced PIT KS per target decile -- where miscalibration localizes).
    Everything is derived from one ordered pass (``predict_gamma_arrays``), so the holdout time order
    is preserved for the causal climatology.

    Scoring path: CRPS and Winkler score the RAW analytic gamma quantiles (``gamma_quantiles``);
    per-cell online conformal adjusts the ISSUED bands only and never enters these metrics.
    """
    from scipy.stats import gamma as scipy_gamma

    from xfel.evaluate.dist_metrics import (
        central_interval,
        crps_from_quantiles,
        pit_ks,
        rolling_climatology_quantiles,
        skill_score,
        sliced_pit,
        winkler_score,
    )
    from xfel.model.gamma import gamma_pit, gamma_quantiles

    if getattr(model, "distribution", None) != "gamma":
        raise RuntimeError("gamma_cell_metrics requires a gamma model")
    y, mu, phi = predict_gamma_arrays(model, loader, cell)
    levels = tuple(round(0.1 * i, 2) for i in range(1, 10))
    if y.size == 0:
        return {"levels": list(levels), "mean_nll": float("nan"), "p50_rmse": float("nan")}

    k_shape = 1.0 / phi
    theta = mu * phi
    mean_nll = float(-scipy_gamma.logpdf(np.clip(y, 1e-8, None), a=k_shape, scale=theta).mean())

    # Decile coverage + median RMSE from analytic quantiles.
    mu_t = torch.as_tensor(mu)
    phi_t = torch.as_tensor(phi)
    dec = gamma_quantiles(mu_t, phi_t, levels).cpu().numpy()  # [N, 9]
    coverage = [float((y <= dec[:, j]).mean()) for j in range(len(levels))]
    p50_rmse = float(np.sqrt(np.mean((dec[:, levels.index(0.5)] - y) ** 2)))

    # PIT (torch cdf) -> mean, KS, and sliced by target-intensity decile.
    pit = gamma_pit(mu_t, phi_t, torch.as_tensor(y)).cpu().numpy()
    edges = np.quantile(y, np.linspace(0.0, 1.0, 11))
    bins = np.clip(np.digitize(y, edges[1:-1]), 0, 9)
    pit_by_intensity = {k: v["ks"] for k, v in sliced_pit(pit, bins).items()}

    # Proper scores: CRPS (+ skill vs causal rolling climatology) and Winkler-80.
    taus = np.asarray(_CRPS_TAUS)
    model_q = gamma_quantiles(mu_t, phi_t, tuple(_CRPS_TAUS)).cpu().numpy()  # [N, K]
    clim_q, valid = rolling_climatology_quantiles(y, taus, window=clim_window)
    crps = crps_from_quantiles(model_q, y, taus)
    if valid.any():
        crps_v = crps_from_quantiles(model_q[valid], y[valid], taus)
        crps_clim = crps_from_quantiles(clim_q[valid], y[valid], taus)
        crps_skill = skill_score(crps_v, crps_clim)
        # Robust (median) companion: heavy-tailed per-window CRPS can let one extreme obs flip a
        # mean-based skill; a median-based skill of the same sign is the log-scale sanity signal.
        po_model = crps_from_quantiles(model_q[valid], y[valid], taus, per_obs=True)
        po_clim = crps_from_quantiles(clim_q[valid], y[valid], taus, per_obs=True)
        crps_skill_median = skill_score(float(np.median(po_model)), float(np.median(po_clim)))
    else:
        crps_clim = crps_skill = crps_skill_median = float("nan")
    lower, upper = central_interval(model_q, taus, alpha)
    winkler80 = winkler_score(lower, upper, y, alpha)

    # Per-holdout-time-block CRPS-skill (REPORTING-ONLY diagnostic, never criterion): quartiles of the
    # FIXED holdout by time order, so era sensitivity is diagnosed within the registered design (the
    # holdout is fixed across the grid; start varies adaptation era, not evaluation era).
    n_h = y.shape[0]
    tb_edges = [int(round(q * n_h)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)]
    crps_skill_by_timeblock: list[float] = []
    for a, b in zip(tb_edges[:-1], tb_edges[1:]):
        blk = np.zeros(n_h, dtype=bool)
        blk[a:b] = True
        m = blk & valid
        if m.any():
            s = skill_score(
                crps_from_quantiles(model_q[m], y[m], taus),
                crps_from_quantiles(clim_q[m], y[m], taus),
            )
        else:
            s = float("nan")
        crps_skill_by_timeblock.append(float(s))

    # GBT yardstick (optional [baselines]; model-INDEPENDENT). Off by default (lcl.gbt_yardstick) --
    # the grid tasks skip it and the aggregator computes it ONCE on the fixed holdout, since it is
    # constant across the grid. Per-cell, causal rolling refit on the SAME raw NN features, scored
    # against the SAME climatology denominator on the SAME cold-start-masked subset. LOUD null when
    # the extra is absent -- never a silently missing key.
    gbt_crps_skill: float | None = None
    gbt_note: str | None = None
    if gbt:
        from xfel.evaluate.gbt_baseline import (
            GBT_UNAVAILABLE_MSG,
            gbt_available,
            gbt_skill_vs_climatology,
        )

        if not gbt_available():
            gbt_note = GBT_UNAVAILABLE_MSG
        elif valid.any():
            xs = [xb.reshape(xb.shape[0], -1).cpu().numpy() for xb, _ in loader]
            x_all = np.concatenate(xs) if xs else np.empty((0, 0))
            if x_all.shape[0] == y.shape[0]:
                gbt_crps_skill = gbt_skill_vs_climatology(
                    x_all, y, taus, clim_q, valid, window=clim_window, refit_every=gbt_refit_every
                )

    return {
        "levels": list(levels),
        "mean_nll": mean_nll,
        "coverage": coverage,
        "p50_rmse": p50_rmse,
        "mean_rmse": evaluate_model(model, loader, cell)["rmse"],
        "pit_mean": float(pit.mean()),
        "pit_ks": pit_ks(pit),
        "crps": float(crps),
        "crps_clim": float(crps_clim),
        "crps_skill": float(crps_skill),
        "crps_skill_median": float(crps_skill_median),
        "winkler80": float(winkler80),
        "pit_ks_by_intensity": pit_by_intensity,
        "crps_skill_by_timeblock": crps_skill_by_timeblock,
        "gbt_crps_skill": gbt_crps_skill,
        "gbt_note": gbt_note,
    }


@torch.no_grad()
def quantile_cell_metrics(
    model: MultiTaskFELNet, loader: DataLoader, cell: Cell | str
) -> dict[str, object]:
    """Distributional metrics for ``cell``'s quantile head on ``loader`` (distributional mode only).

    Returns :func:`~xfel.model.quantile.quantile_metrics` (mean_pinball, per-level pinball,
    coverage, p50_rmse) plus ``mean_rmse`` -- the mean head's RMSE on the same data, so the
    p50-vs-mean point comparison (C12) is right there in the record.
    """
    from xfel.model.quantile import quantile_metrics

    spec = getattr(model, "quantile_spec", None)
    if spec is None:
        raise RuntimeError("quantile_cell_metrics requires a distributional (quantile) model")
    model.eval()
    device = next(model.parameters()).device
    qs, ys = [], []
    for x, y in loader:
        qs.append(model.forward_quantiles(x.to(device), cell).cpu())
        ys.append(y.cpu())
    if not qs:
        return {"levels": list(spec.levels), "mean_pinball": float("nan"), "p50_rmse": float("nan")}
    metrics = quantile_metrics(torch.cat(qs), torch.cat(ys), spec)
    metrics["mean_rmse"] = evaluate_model(model, loader, cell)["rmse"]
    return metrics


def per_cell_quantile_metrics(
    model: MultiTaskFELNet, loaders: Mapping[Cell, DataLoader]
) -> dict[str, dict[str, object]]:
    """Distributional diagonal: each cell's quantile head on its own holdout, keyed by ``cell.key``."""
    return {
        cell.key: quantile_cell_metrics(model, loader, cell) for cell, loader in loaders.items()
    }


def forgetting_row(
    model: MultiTaskFELNet, head: Cell, loaders: Mapping[Cell, DataLoader]
) -> dict[str, float]:
    """One forgetting-matrix row: ``head`` evaluated (RMSE) on every cell's data.

    Returns ``{data_cell.key: rmse}``. The shared inner computation of both the
    loaders-keyed :func:`forgetting_matrix` and the model-head-keyed matrix the continual
    regimes build (which iterate the heads a single-head regime actually owns).
    """
    return {
        data_cell.key: evaluate_model(model, loader, head)["rmse"]
        for data_cell, loader in loaders.items()
    }


def forgetting_matrix(
    model: MultiTaskFELNet, loaders: Mapping[Cell, DataLoader]
) -> dict[str, dict[str, float]]:
    """Cross-cell RMSE: every head evaluated on every cell's data.

    Returns ``{eval_cell.key: {data_cell.key: rmse}}`` (``eval_cell`` = predicting head,
    ``data_cell`` = source loader). Off-diagonal degradation is the forgetting check that
    justifies mode-aware CL. RMSE only, for a readable table.
    """
    return {eval_cell.key: forgetting_row(model, eval_cell, loaders) for eval_cell in loaders}
