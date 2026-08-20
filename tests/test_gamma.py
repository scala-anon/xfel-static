"""Unit tests for the gamma-likelihood core (:mod:`xfel.model.gamma`)."""

from __future__ import annotations

import math

import torch

from xfel.model.gamma import (
    gamma_concentration_rate,
    gamma_mean,
    gamma_nll,
    gamma_pit,
    gamma_quantiles,
    raw_to_gamma_params,
)


def test_raw_to_gamma_params_strictly_positive() -> None:
    raw_mu = torch.tensor([[-50.0], [0.0], [50.0]])
    raw_phi = torch.tensor([[-50.0], [0.0], [50.0]])
    mu, phi = raw_to_gamma_params(raw_mu, raw_phi)
    assert torch.all(mu > 0.0)
    assert torch.all(phi > 0.0)
    assert torch.isfinite(mu).all() and torch.isfinite(phi).all()


def test_concentration_rate_matches_shape_scale() -> None:
    mu = torch.tensor([2.0, 5.0])
    phi = torch.tensor([0.5, 0.25])
    k, rate = gamma_concentration_rate(mu, phi)
    # k = 1/phi ; theta = mu*phi ; rate = 1/theta ; mean = k/rate must equal mu.
    torch.testing.assert_close(k, 1.0 / phi)
    torch.testing.assert_close(k / rate, mu)


def test_gamma_nll_matches_torch_distribution() -> None:
    mu = torch.tensor([2.0, 3.0, 1.5])
    phi = torch.tensor([0.4, 0.9, 0.2])
    y = torch.tensor([1.8, 3.2, 1.4])
    k, rate = gamma_concentration_rate(mu, phi)
    expected = -torch.distributions.Gamma(k, rate).log_prob(y).mean()
    got = gamma_nll(mu, phi, y)
    torch.testing.assert_close(got, expected)
    assert torch.isfinite(got)


def test_gamma_nll_accepts_column_vectors_and_floors_zero() -> None:
    mu = torch.tensor([[2.0], [3.0]])
    phi = torch.tensor([[0.5], [0.5]])
    y = torch.tensor([[0.0], [3.0]])  # a hard zero must not blow up the loss
    loss = gamma_nll(mu, phi, y)
    assert torch.isfinite(loss)


def test_gamma_mean_is_mu() -> None:
    mu = torch.tensor([1.0, 7.0])
    assert torch.equal(gamma_mean(mu), mu)


def test_gamma_quantiles_monotone_and_nonnegative() -> None:
    mu = torch.tensor([2.0, 5.0, 0.5])
    phi = torch.tensor([0.5, 0.3, 0.9])
    levels = (0.1, 0.25, 0.5, 0.75, 0.9)
    q = gamma_quantiles(mu, phi, levels)
    assert q.shape == (3, len(levels))
    assert torch.all(q >= 0.0)
    # non-decreasing across the level axis (the ppf is monotone in the level)
    assert torch.all(q[:, 1:] - q[:, :-1] >= -1e-9)


def test_gamma_quantiles_median_matches_scipy_and_brackets_mean() -> None:
    from scipy.stats import gamma as scipy_gamma

    mu = torch.tensor([4.0])
    phi = torch.tensor([0.5])
    q = gamma_quantiles(mu, phi, (0.5,))
    k = 1.0 / 0.5
    theta = 4.0 * 0.5
    expected_med = scipy_gamma.ppf(0.5, a=k, scale=theta)
    assert math.isclose(float(q[0, 0]), float(expected_med), rel_tol=1e-6)
    # gamma is right-skewed -> median < mean
    assert float(q[0, 0]) < 4.0


def test_gamma_pit_uniform_on_own_samples() -> None:
    torch.manual_seed(0)
    mu = torch.full((20000,), 3.0)
    phi = torch.full((20000,), 0.5)
    k, rate = gamma_concentration_rate(mu, phi)
    y = torch.distributions.Gamma(k, rate).sample()
    pit = gamma_pit(mu, phi, y)
    assert torch.all((pit >= 0.0) & (pit <= 1.0))
    # PIT of samples from the model is ~ Uniform(0,1): mean ~ 0.5, and quartile mass ~ 0.25 each.
    assert abs(float(pit.mean()) - 0.5) < 0.02
    assert abs(float((pit < 0.25).float().mean()) - 0.25) < 0.02


def test_cross_backend_convention_agreement() -> None:
    """All three gamma backends must agree on the (mu, phi) convention.

    torch.distributions.Gamma (concentration/rate) draws the samples + gives log_prob for the NLL;
    torch's cdf gives the PIT; scipy (a, scale) gives the quantiles. A mixed convention (phi as 1/k
    vs shape, rate vs scale) is a silent bug that passes every within-one-backend test. The killing
    check: sample from the torch Gamma, PIT them, and require the PIT ~ Uniform(0,1) by KS; also
    require the scipy-ppf median to bracket the empirical sample median.
    """
    from scipy.stats import kstest

    torch.manual_seed(0)
    mu_val, phi_val = 2.5, 0.7  # deliberately non-trivial (k = 1/0.7 ~ 1.43, right-skewed)
    n = 100_000
    mu = torch.full((n,), mu_val)
    phi = torch.full((n,), phi_val)
    k, rate = gamma_concentration_rate(mu, phi)
    y = torch.distributions.Gamma(k, rate).sample()

    # (a) PIT through torch cdf is uniform -> torch sampling + torch cdf share the convention.
    pit = gamma_pit(mu, phi, y).numpy()
    ks_p = kstest(pit, "uniform").pvalue
    assert ks_p > 0.01, f"PIT not uniform (KS p={ks_p:.3g}) -> backend convention mismatch"

    # (b) the scipy-ppf median brackets the empirical median -> scipy ppf shares the convention.
    med = float(gamma_quantiles(mu[:1], phi[:1], (0.5,))[0, 0])
    emp_med = float(y.median())
    assert abs(med - emp_med) / emp_med < 0.02, f"ppf median {med} vs empirical {emp_med}"

    # (c) empirical mean matches mu (the location parameter IS the gamma mean).
    assert abs(float(y.mean()) - mu_val) / mu_val < 0.02
