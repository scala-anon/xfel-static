"""Quantile-regression core for the mode-aware surrogate: monotone heads + pinball loss.

The point surrogate (``MultiTaskFELNet`` Softplus heads, MSE) discards the shot-to-shot energy
spread. This module supplies the primitives to predict a *distribution* per cell instead: a
monotone, strictly-positive vector of quantiles, the pinball (quantile) loss that trains it, a
constant-quantile baseline + pinball-skill gate (the quantile analog of the ``MSE < ratio*Var``
warm-start convergence gate), and calibration/pinball metrics.

Design decisions (see the open-decisions record, group C):
- **Monotone by construction (C10).** A head emits ``K`` raw values; :func:`raw_to_quantiles`
  maps them to a non-decreasing, non-negative quantile vector via a positive anchor + cumulative
  non-negative Softplus increments. Crossing is structurally impossible and every quantile stays
  >= 0 (physical for a pulse-intensity target -- the p50 +/- delta form would let the lower tail go
  negative, so the vector is anchored at the LOWEST quantile and built upward instead).
- **Two grids, run separately (C8):** :data:`DECILE` and :data:`TAIL_WEIGHTED`; each also carries a
  mean head elsewhere (C12), so median-vs-mean stays a measured comparison, not an assumption.

Pure numeric core -- no I/O, no config. Torch-only so it composes with the net and autograd.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "QuantileSpec",
    "DECILE",
    "TAIL_WEIGHTED",
    "GRIDS",
    "raw_to_quantiles",
    "pinball_loss",
    "constant_quantile_baseline",
    "quantile_metrics",
    "pinball_skill",
]


@dataclass(frozen=True)
class QuantileSpec:
    """An ordered quantile grid to predict (e.g. deciles). ``levels`` are strictly increasing in (0,1).

    ``0.5`` must be present: the median is the point estimate compared against the mean head, and
    :func:`raw_to_quantiles` reports it by index.
    """

    name: str
    levels: tuple[float, ...]

    def __post_init__(self) -> None:
        lv = self.levels
        if len(lv) < 2:
            raise ValueError(f"quantile grid {self.name!r} needs >= 2 levels, got {lv}")
        if any(not (0.0 < q < 1.0) for q in lv):
            raise ValueError(f"quantile levels must lie in (0, 1); got {lv}")
        if any(b <= a for a, b in zip(lv, lv[1:])):
            raise ValueError(f"quantile levels must be strictly increasing; got {lv}")
        if 0.5 not in lv:
            raise ValueError(f"quantile grid {self.name!r} must include the median 0.5; got {lv}")

    @property
    def k(self) -> int:
        """Number of quantiles (= head output width)."""
        return len(self.levels)

    @property
    def median_index(self) -> int:
        """Index of the 0.5 level in :attr:`levels` (the point-estimate quantile)."""
        return self.levels.index(0.5)

    def taus(
        self, *, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """The levels as a 1-D tensor ``[K]`` for broadcasting in the pinball loss."""
        return torch.tensor(self.levels, device=device, dtype=dtype or torch.get_default_dtype())


# The two grids compared head-to-head (C8). DECILE = even spread; TAIL_WEIGHTED = extra detail in
# the tails where the stability/jitter story lives.
DECILE = QuantileSpec("decile", tuple(round(0.1 * i, 2) for i in range(1, 10)))
TAIL_WEIGHTED = QuantileSpec("tail_weighted", (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95))
GRIDS: dict[str, QuantileSpec] = {g.name: g for g in (DECILE, TAIL_WEIGHTED)}


def raw_to_quantiles(raw: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Map a head's raw ``[B, K]`` output to a non-decreasing, non-negative quantile vector.

    ``q[:, 0] = softplus(raw[:, 0])`` (>= 0); ``q[:, i] = q[:, i-1] + softplus(raw[:, i]) + eps``.
    The ``+eps`` keeps the sequence *strictly* increasing so the grid never degenerates to ties.
    Non-crossing and positivity both hold by construction, for any real ``raw`` (C10).
    """
    if raw.dim() != 2:
        raise ValueError(f"expected raw of shape [B, K], got {tuple(raw.shape)}")
    steps = torch.nn.functional.softplus(raw)
    # First column is the (non-negative) anchor; later columns add a strictly-positive increment.
    increments = steps.clone()
    increments[:, 1:] = increments[:, 1:] + eps
    return torch.cumsum(increments, dim=1)


def pinball_loss(quantiles: torch.Tensor, target: torch.Tensor, spec: QuantileSpec) -> torch.Tensor:
    """Mean pinball (quantile) loss of ``quantiles`` ``[B, K]`` against ``target`` ``[B]``/``[B, 1]``.

    ``L_tau(u) = max(tau*u, (tau-1)*u)`` with ``u = y - q_tau``, averaged over the batch and the
    grid. Minimised (per level) at the conditional ``tau``-quantile of ``y``.
    """
    if quantiles.dim() != 2:
        raise ValueError(f"expected quantiles [B, K], got {tuple(quantiles.shape)}")
    y = target.reshape(-1, 1)
    if y.shape[0] != quantiles.shape[0]:
        raise ValueError(f"batch mismatch: quantiles {quantiles.shape[0]} vs target {y.shape[0]}")
    if quantiles.shape[1] != spec.k:
        raise ValueError(
            f"grid width mismatch: quantiles K={quantiles.shape[1]} vs spec K={spec.k}"
        )
    taus = spec.taus(device=quantiles.device, dtype=quantiles.dtype).reshape(1, -1)
    u = y - quantiles  # [B, K]
    return torch.maximum(taus * u, (taus - 1.0) * u).mean()


@torch.no_grad()
def constant_quantile_baseline(target: torch.Tensor, spec: QuantileSpec) -> torch.Tensor:
    """The unconditional empirical quantiles of ``target`` -- the ``[K]`` constant-prediction baseline.

    The quantile analog of "predict the mean": a feature-blind model that always emits the training
    set's own quantiles. :func:`pinball_skill` scores a real model against it.
    """
    y = target.reshape(-1)
    taus = spec.taus(device=y.device, dtype=y.dtype)
    return torch.quantile(y, taus)


@torch.no_grad()
def quantile_metrics(
    quantiles: torch.Tensor, target: torch.Tensor, spec: QuantileSpec
) -> dict[str, object]:
    """Calibration + accuracy summary for a quantile prediction.

    Returns ``mean_pinball`` (scalar), ``pinball_per_level`` / ``coverage`` / ``levels`` (``[K]``
    lists), and ``p50_rmse`` (median-vs-truth point error, comparable to the mean head's RMSE).
    ``coverage[k]`` is the empirical ``P(y <= q_tau)``; a calibrated grid has ``coverage ~= levels``.
    """
    if quantiles.dim() != 2 or quantiles.shape[1] != spec.k:
        raise ValueError(f"expected quantiles [B, {spec.k}], got {tuple(quantiles.shape)}")
    y = target.reshape(-1, 1)
    taus = spec.taus(device=quantiles.device, dtype=quantiles.dtype).reshape(1, -1)
    u = y - quantiles
    per_level = torch.maximum(taus * u, (taus - 1.0) * u).mean(dim=0)  # [K]
    coverage = (y <= quantiles).to(quantiles.dtype).mean(dim=0)  # [K]
    med = quantiles[:, spec.median_index : spec.median_index + 1]
    p50_rmse = torch.sqrt(torch.mean((med - y) ** 2))
    return {
        "levels": list(spec.levels),
        "mean_pinball": float(per_level.mean()),
        "pinball_per_level": [float(v) for v in per_level],
        "coverage": [float(v) for v in coverage],
        "p50_rmse": float(p50_rmse),
    }


@torch.no_grad()
def pinball_skill(
    quantiles: torch.Tensor, target: torch.Tensor, baseline: torch.Tensor, spec: QuantileSpec
) -> float:
    """Skill score ``1 - pinball(model) / pinball(baseline)`` on the same ``target``.

    ``baseline`` is the ``[K]`` constant-quantile vector from :func:`constant_quantile_baseline`
    (fit on the train block). ``> 0`` means the model beats the feature-blind quantiles; this is the
    warm-start convergence gate's quantity, the analog of ``1 - MSE/Var`` for the point model.
    """
    y = target.reshape(-1, 1)
    base = baseline.reshape(1, -1).to(quantiles.dtype)
    model_pb = float(pinball_loss(quantiles, target, spec))
    taus = spec.taus(device=quantiles.device, dtype=quantiles.dtype).reshape(1, -1)
    u_base = y - base
    base_pb = float(torch.maximum(taus * u_base, (taus - 1.0) * u_base).mean())
    if base_pb <= 0.0:
        return float("nan")
    return 1.0 - model_pb / base_pb
