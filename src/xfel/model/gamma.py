"""Gamma-likelihood core for the mode-aware surrogate: (mean, dispersion) NLL + analytic quantiles.

The point surrogate (``MultiTaskFELNet`` Softplus heads, MSE) discards the shot-to-shot energy
spread; the quantile path (:mod:`xfel.model.quantile`) predicts a free monotone grid. This module
supplies the primitives for the *converged* distributional design: a per-cell **gamma** predictive
head emitting two parameters -- a location ``mu`` (the mean) and a dispersion ``phi`` -- so the mean
AND every quantile fall out of ONE fitted density (no mean-vs-quantile tug-of-war).

Parameterization (see the STEP 2 spec, ``gamma-nll-convergence``):
- ``mu = softplus(raw_mu) + eps`` -- the gamma **mean**, strictly positive (physical for a
  pulse-intensity target).
- ``phi = softplus(raw_phi) + eps`` -- the **relative dispersion**: ``Var = mu**2 * phi`` and the
  coefficient of variation is ``sqrt(phi)``. In shape/rate terms ``k = 1/phi`` is the gamma shape and
  ``theta = mu * phi`` the scale, so ``phi -> 1`` gives ``k -> 1`` (the exponential limit seen near
  the lasing threshold) and ``phi -> 0`` a concentrated peak. ``phi`` is thus the direct handle on
  the operating-point-dependent shape trend the family gate measured (M ~ 1 -> 4.5, low -> high).

Both parameters are feature-conditioned (emitted by MLP heads over the trunk). The likelihood is a
gamma, so the family is closed under the SCALE-ONLY target normalization used in distributional mode
(support stays anchored at 0); it is NOT closed under the point path's min-max affine shift.

Pure numeric core -- no I/O, no config. Torch for the differentiable NLL/PIT; the analytic quantile
inverse-CDF uses SciPy (eval-only, no gradient), imported lazily so the light path stays torch-only.
"""

from __future__ import annotations

import torch

__all__ = [
    "raw_to_gamma_params",
    "gamma_concentration_rate",
    "gamma_nll",
    "gamma_mean",
    "gamma_quantiles",
    "gamma_pit",
]

# Positivity floor for the emitted parameters and the target: keeps mu, phi, y strictly inside the
# gamma's open support (0, inf) so log_prob / cdf stay finite. The delivery gate (GMD > 0) already
# removes beam-off upstream, so this floor is a numerical guard, not a modelling choice.
_PARAM_EPS = 1e-6
_TARGET_EPS = 1e-8


def raw_to_gamma_params(
    raw_mu: torch.Tensor, raw_phi: torch.Tensor, *, eps: float = _PARAM_EPS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map raw head outputs to strictly-positive ``(mu, phi)`` via ``softplus(.) + eps``.

    ``mu`` is the gamma mean; ``phi`` the relative dispersion (``Var = mu**2 * phi``). Both are
    positive for any real input, so the gamma is always well defined. ``raw_mu`` may already carry a
    Softplus final activation (the location head does) -- ``softplus`` is idempotent-in-sign, so
    applying it again is harmless; the dispersion head emits a raw linear output and relies on it.
    """
    mu = torch.nn.functional.softplus(raw_mu) + eps
    phi = torch.nn.functional.softplus(raw_phi) + eps
    return mu, phi


def gamma_concentration_rate(
    mu: torch.Tensor, phi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert ``(mu, phi)`` to torch-distribution ``(concentration=k, rate=1/theta)``.

    ``k = 1/phi`` (shape), ``theta = mu * phi`` (scale), ``rate = 1/theta = 1/(mu*phi)``. Both are
    positive whenever ``mu, phi > 0`` (guaranteed by :func:`raw_to_gamma_params`).
    """
    k = 1.0 / phi
    rate = 1.0 / (mu * phi)
    return k, rate


def _gamma_dist(mu: torch.Tensor, phi: torch.Tensor) -> torch.distributions.Gamma:
    k, rate = gamma_concentration_rate(mu, phi)
    return torch.distributions.Gamma(concentration=k, rate=rate)


def gamma_nll(mu: torch.Tensor, phi: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean gamma negative log-likelihood of ``target`` under ``Gamma(mu, phi)`` (autograd-safe).

    ``mu``/``phi`` are ``[B]`` or ``[B, 1]`` (the head outputs); ``target`` ``[B]``/``[B, 1]``. The
    target is floored to ``_TARGET_EPS`` so an exact-zero row (should not occur past the delivery
    gate) cannot send the log-density to ``-inf``. Averaged over the batch -- the per-batch training
    loss and the drift-detector quantity.
    """
    m = mu.reshape(-1)
    p = phi.reshape(-1)
    y = target.reshape(-1)
    if not (m.shape[0] == p.shape[0] == y.shape[0]):
        raise ValueError(f"batch mismatch: mu {m.shape[0]}, phi {p.shape[0]}, target {y.shape[0]}")
    y = torch.clamp(y, min=_TARGET_EPS)
    return -_gamma_dist(m, p).log_prob(y).mean()


def gamma_mean(mu: torch.Tensor) -> torch.Tensor:
    """The analytic gamma mean -- identically ``mu`` (the location parameter is the mean).

    Kept as a named function so call sites read as "the distribution's mean" rather than reaching
    into the parameterization, and so the point-predictor swap (mean head vs gamma mean) is explicit.
    """
    return mu


@torch.no_grad()
def gamma_quantiles(mu: torch.Tensor, phi: torch.Tensor, levels: tuple[float, ...]) -> torch.Tensor:
    """Analytic per-sample quantile vector ``[B, K]`` at ``levels`` (eval-only, no gradient).

    Uses the gamma inverse-CDF ``scipy.stats.gamma.ppf(level, a=k, scale=theta)`` per sample (torch's
    ``Gamma`` has no ``icdf``). Columns follow ``levels`` order and are non-decreasing in the level
    (the ppf is monotone), so the returned band never crosses. SciPy is imported lazily -- callers on
    the light path never reach here.
    """
    from scipy.stats import gamma as _scipy_gamma

    if any(not (0.0 < q < 1.0) for q in levels):
        raise ValueError(f"levels must lie in (0, 1); got {levels}")
    m = mu.reshape(-1).detach().cpu().numpy()
    p = phi.reshape(-1).detach().cpu().numpy()
    k = 1.0 / p
    theta = m * p
    # ppf broadcasts levels [1, K] against the per-sample [B, 1] shape/scale -> [B, K].
    import numpy as np

    lv = np.asarray(levels, dtype="float64").reshape(1, -1)
    q = _scipy_gamma.ppf(lv, a=k.reshape(-1, 1), scale=theta.reshape(-1, 1))
    return torch.as_tensor(q, dtype=mu.dtype, device=mu.device)


@torch.no_grad()
def gamma_pit(mu: torch.Tensor, phi: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Probability integral transform ``F(y) = Gamma(mu, phi).cdf(y)`` per sample, ``[B]``.

    A calibrated head yields PIT values uniform on ``[0, 1]``; systematic departure is
    miscalibration, which (the converged design) doubles as a drift signal on the streaming half.
    """
    m = mu.reshape(-1)
    p = phi.reshape(-1)
    y = torch.clamp(target.reshape(-1), min=_TARGET_EPS)
    return _gamma_dist(m, p).cdf(y)
