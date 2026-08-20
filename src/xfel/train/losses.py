"""Mode-aware training loss for the surrogate -- one home for point vs quantile.

Point mode is plain MSE on the scalar head (unchanged). Distributional mode (the net carries a
``quantile_spec``) trains BOTH the mean head (MSE) and the quantile head (pinball) so median-vs-mean
stays a measured comparison (C12). Every training call site routes through here so the two modes
cannot drift apart.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from xfel.model.gamma import gamma_nll
from xfel.model.quantile import pinball_loss

__all__ = ["cell_training_loss", "mean_scalar_loss"]

# Guards the divide in the pinball<->MSE rescale (below); pinball is >= 0 and only ~0 when the head
# already predicts the target's quantiles, so this floor never bites in practice.
_SCALE_EPS = 1e-8


def cell_training_loss(model: Any, x: torch.Tensor, y: torch.Tensor, cell: Any) -> torch.Tensor:
    """The per-batch training loss for ``cell``: MSE (point) or pinball + mean-MSE (distributional).

    In distributional mode the two terms live on different scales even with a ``[0, 1]`` target
    (MSE ~ error^2, pinball ~ tau*|error|), so a raw 1:1 sum lets MSE dominate and the quantile head
    undertrains -> bands collapse (under-calibration). We rescale pinball to the mean-head MSE's
    magnitude each batch (detached, so it reweights but does not redirect the gradient) and apply the
    configured ``quantile_pinball_weight`` tilt. The mean head's gradient is left exactly as before,
    so its (already good) fit is unchanged.
    """
    mean_pred = model(x, cell)
    mse = F.mse_loss(mean_pred, y)
    # Gamma mode: the point (mean) head trains on MSE exactly as in point mode -- protecting the
    # deliverable -- and the gamma heads add a pure NLL over the detached trunk. One likelihood, so
    # there is no pinball<->MSE tug-of-war to rebalance. The two terms sum: the MSE gradient touches
    # only the mean head + trunk, the NLL gradient only the (detached-trunk) gamma heads.
    if getattr(model, "distribution", None) == "gamma":
        mu, phi = model.forward_gamma(x, cell)
        return mse + gamma_nll(mu, phi, y)
    spec = getattr(model, "quantile_spec", None)
    if spec is None:
        return mse
    quantiles = model.forward_quantiles(x, cell)
    pinball = pinball_loss(quantiles, y, spec)
    weight = float(getattr(model, "quantile_pinball_weight", 1.0))
    scale = mse.detach() / (pinball.detach() + _SCALE_EPS)
    return mse + weight * scale * pinball


@torch.no_grad()
def mean_scalar_loss(model: Any, loader: Any, cell: Any, *, device: Any) -> float:
    """Mean :func:`cell_training_loss` over ``loader`` -- the scalar the drift detector watches."""
    was_training = model.training
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        total += float(cell_training_loss(model, x.to(device), y.to(device), cell))
        n += 1
    if was_training:
        model.train()
    return total / max(1, n)
