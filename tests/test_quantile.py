"""Quantile-regression core: monotone parameterization, pinball loss, skill gate, calibration.

Pins the novel numeric contract before it is wired into the net/trainer so the model change can
build on a fixed reference. Torch-only, CPU, deterministic.
"""

from __future__ import annotations

import math

import pytest
import torch

from xfel.model.quantile import (
    DECILE,
    GRIDS,
    TAIL_WEIGHTED,
    QuantileSpec,
    constant_quantile_baseline,
    pinball_loss,
    pinball_skill,
    quantile_metrics,
    raw_to_quantiles,
)


def test_grid_presets_wellformed():
    assert DECILE.k == 9 and DECILE.levels[DECILE.median_index] == 0.5
    assert TAIL_WEIGHTED.k == 7 and TAIL_WEIGHTED.median_index == 3
    assert set(GRIDS) == {"decile", "tail_weighted"}


@pytest.mark.parametrize(
    "levels",
    [
        (0.5,),  # too few
        (0.1, 0.9),  # missing median
        (0.1, 0.1, 0.5),  # not strictly increasing
        (0.5, 0.2),  # decreasing
        (0.0, 0.5, 1.0),  # endpoints out of (0,1)
    ],
)
def test_grid_validation_rejects_bad_levels(levels):
    with pytest.raises(ValueError):
        QuantileSpec("bad", levels)


def test_raw_to_quantiles_monotone_and_positive():
    # Arbitrary (incl. negative) raw values must still yield a strictly increasing, >= 0 vector.
    torch.manual_seed(0)
    raw = torch.randn(64, DECILE.k) * 5.0
    q = raw_to_quantiles(raw)
    assert q.shape == (64, DECILE.k)
    assert (q >= 0).all()
    diffs = q[:, 1:] - q[:, :-1]
    assert (diffs > 0).all()  # strictly increasing (the +eps guards ties)


def test_raw_to_quantiles_rejects_bad_shape():
    with pytest.raises(ValueError):
        raw_to_quantiles(torch.zeros(5))


def test_pinball_matches_manual_formula():
    # One sample, one over- and one under-prediction: check against max(tau*u, (tau-1)*u).
    spec = QuantileSpec("pair", (0.5, 0.9))
    q = torch.tensor([[1.0, 3.0]])
    y = torch.tensor([2.0])
    # tau=0.5, u=+1 -> 0.5 ; tau=0.9, u=-1 -> max(-0.9, 0.1)=0.1 ; mean=0.3
    assert pinball_loss(q, y, spec).item() == pytest.approx(0.3)


def test_pinball_minimized_at_true_quantiles():
    # For a fixed sample, predicting the empirical quantiles beats a shifted prediction.
    torch.manual_seed(1)
    y = torch.randn(2000).abs()
    base = constant_quantile_baseline(y, DECILE)
    q_true = base.reshape(1, -1).expand(y.numel(), -1)
    q_shift = q_true + 0.5
    assert pinball_loss(q_true, y, DECILE) < pinball_loss(q_shift, y, DECILE)


def test_constant_baseline_is_empirical_quantiles():
    y = torch.arange(0.0, 101.0)  # 0..100
    base = constant_quantile_baseline(y, TAIL_WEIGHTED)
    # torch.quantile(linear) -> level * 100 for this ramp.
    expected = [round(lv * 100, 4) for lv in TAIL_WEIGHTED.levels]
    assert [round(float(v), 4) for v in base] == expected


def test_calibration_of_perfect_quantiles():
    # Draw y ~ U(0,1); constant true quantiles are the levels themselves -> coverage ~= levels.
    torch.manual_seed(2)
    y = torch.rand(20000)
    q = constant_quantile_baseline(y, DECILE).reshape(1, -1).expand(y.numel(), -1)
    m = quantile_metrics(q, y, DECILE)
    assert m["levels"] == list(DECILE.levels)
    for cov, lv in zip(m["coverage"], DECILE.levels):
        assert abs(cov - lv) < 0.02
    # p50 of U(0,1) ~= 0.5, RMSE vs uniform ~ 1/sqrt(12) ~= 0.289.
    assert m["p50_rmse"] == pytest.approx(1.0 / math.sqrt(12.0), abs=0.02)


def test_skill_zero_for_baseline_negative_for_worse():
    torch.manual_seed(3)
    y = torch.randn(4000).abs()
    base = constant_quantile_baseline(y, DECILE)
    q_base = base.reshape(1, -1).expand(y.numel(), -1)
    assert pinball_skill(q_base, y, base, DECILE) == pytest.approx(0.0, abs=1e-6)
    q_worse = q_base + 1.0
    assert pinball_skill(q_worse, y, base, DECILE) < 0.0


def test_pinball_loss_is_differentiable():
    raw = torch.randn(32, TAIL_WEIGHTED.k, requires_grad=True)
    loss = pinball_loss(raw_to_quantiles(raw), torch.randn(32).abs(), TAIL_WEIGHTED)
    loss.backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()


def test_shape_mismatches_raise():
    with pytest.raises(ValueError):
        pinball_loss(torch.zeros(4, DECILE.k), torch.zeros(5), DECILE)  # batch mismatch
    with pytest.raises(ValueError):
        pinball_loss(torch.zeros(4, 3), torch.zeros(4), DECILE)  # grid width mismatch
