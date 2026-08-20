"""Quantile wiring: net heads, combined loss training, warm-start gate -- end to end.

Complements test_quantile.py (pure math) by exercising the net/trainer plumbing in distributional
mode on a tiny synthetic cell. CPU, deterministic.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from xfel.core.cell import Cell
from xfel.model.net import MultiTaskFELNet
from xfel.model.quantile import DECILE
from xfel.train.losses import cell_training_loss
from xfel.train.trainer import train_cell

_CELL = Cell("sase", "SXR", "SC")
_DIM = 4


def _loader(n: int, *, offset: float, seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, _DIM, generator=g)
    # target depends on a feature so a real head can beat the constant-quantile baseline.
    y = (offset + 0.5 * x[:, :1] + 0.1 * torch.randn(n, 1, generator=g)).clamp(min=0.0)
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)


def _net() -> MultiTaskFELNet:
    torch.manual_seed(0)
    return MultiTaskFELNet(_DIM, [_CELL], trunk_dims=(8, 4), head_dims=(4,), quantile_spec=DECILE)


def test_point_net_has_no_quantile_heads():
    net = MultiTaskFELNet(_DIM, [_CELL], trunk_dims=(8, 4), head_dims=(4,))
    assert net.quantile_spec is None
    assert len(net.quantile_heads) == 0
    try:
        net.forward_quantiles(torch.randn(2, _DIM), _CELL)
    except RuntimeError:
        pass
    else:
        raise AssertionError("point-mode net must refuse forward_quantiles")


def test_quantile_net_shapes_and_monotone():
    net = _net()
    x = torch.randn(7, _DIM)
    assert net(x, _CELL).shape == (7, 1)  # mean head unchanged
    q = net.forward_quantiles(x, _CELL)
    assert q.shape == (7, DECILE.k)
    assert (q[:, 1:] - q[:, :-1] > 0).all() and (q >= 0).all()


def test_train_cell_reduces_combined_loss():
    net = _net()
    loader = _loader(256, offset=1.0, seed=1)
    before = _mean_loss(net, loader)
    train_cell(net, loader, _CELL, epochs=40, lr=0.02, device="cpu", log_every=0)
    after = _mean_loss(net, loader)
    assert after < before * 0.9  # the pinball + mean-MSE objective actually descends


def test_pinball_weight_scales_quantile_head_gradient():
    """The pinball<->MSE rescale makes the quantile head's gradient scale with the weight, while the
    mean head's gradient is left untouched (only the quantile term is reweighted)."""
    x = torch.randn(32, _DIM)
    y = (1.0 + 0.5 * x[:, :1]).clamp(min=0.0)

    def head_grad_norms(weight: float) -> tuple[float, float]:
        torch.manual_seed(0)
        net = MultiTaskFELNet(
            _DIM, [_CELL], trunk_dims=(8, 4), head_dims=(4,), quantile_spec=DECILE
        )
        net.quantile_pinball_weight = weight
        net.zero_grad()
        cell_training_loss(net, x, y, _CELL).backward()
        qname = next(n for n in net.quantile_heads)
        q = sum(float(p.grad.norm()) for p in net.quantile_heads[qname].parameters())
        m = sum(float(p.grad.norm()) for p in net.heads[next(iter(net.heads))].parameters())
        return q, m

    q1, m1 = head_grad_norms(1.0)
    q5, m5 = head_grad_norms(5.0)
    assert q5 > q1 * 4.5  # quantile-head gradient scales ~linearly with the weight
    assert abs(m5 - m1) < 1e-6  # mean-head gradient is unchanged by the tilt


def test_detach_trunk_blocks_pinball_gradient_into_trunk():
    """With quantile_detach_trunk=True the pinball loss must not push the shared trunk (only the mean
    head's MSE does), so the point/deliverable path is protected. False = trunk sees pinball again."""
    from xfel.model.quantile import pinball_loss

    x = torch.randn(16, _DIM)
    y = (1.0 + 0.5 * x[:, :1]).clamp(min=0.0)

    def trunk_grad(detach: bool) -> float:
        torch.manual_seed(0)
        net = MultiTaskFELNet(
            _DIM,
            [_CELL],
            trunk_dims=(8, 4),
            head_dims=(4,),
            quantile_spec=DECILE,
            quantile_detach_trunk=detach,
        )
        net.zero_grad()
        # ONLY the pinball term -- isolate what the quantile heads push into the trunk.
        pinball_loss(net.forward_quantiles(x, _CELL), y, DECILE).backward()
        return sum(float(p.grad.norm()) for p in net.trunk.parameters() if p.grad is not None)

    assert trunk_grad(detach=True) == 0.0  # decoupled: trunk untouched by pinball
    assert trunk_grad(detach=False) > 0.0  # coupled: trunk sees pinball (the old tug-of-war)
    # The quantile head itself still trains either way.
    torch.manual_seed(0)
    net = MultiTaskFELNet(_DIM, [_CELL], trunk_dims=(8, 4), head_dims=(4,), quantile_spec=DECILE)
    net.zero_grad()
    pinball_loss(net.forward_quantiles(x, _CELL), y, DECILE).backward()
    qname = next(iter(net.quantile_heads))
    assert sum(float(p.grad.norm()) for p in net.quantile_heads[qname].parameters()) > 0.0


def test_grad_clip_gated_to_quantile_mode():
    """``grad_clip_norm`` bounds the update in distributional mode but is a no-op in point mode
    (so the golden / v1 point path stays byte-identical)."""
    from xfel.train.trainer import train_cell as _tc

    def max_grad_after_backward(net: MultiTaskFELNet, clip: float | None) -> float:
        loader = _loader(64, offset=1.0, seed=7)
        captured: list[float] = []
        orig = torch.nn.utils.clip_grad_norm_

        def spy(params, max_norm, *a, **k):
            captured.append(float(max_norm))
            return orig(params, max_norm, *a, **k)

        torch.nn.utils.clip_grad_norm_ = spy
        try:
            _tc(
                net,
                loader,
                _CELL,
                epochs=1,
                lr=0.02,
                device="cpu",
                log_every=0,
                grad_clip_norm=clip,
            )
        finally:
            torch.nn.utils.clip_grad_norm_ = orig
        return len(captured)

    # Quantile mode with a clip -> clip_grad_norm_ is invoked.
    assert max_grad_after_backward(_net(), 1.0) > 0
    # Point mode -> never clips even when a norm is passed.
    point = MultiTaskFELNet(_DIM, [_CELL], trunk_dims=(8, 4), head_dims=(4,))
    assert max_grad_after_backward(point, 1.0) == 0


def test_quantile_cell_metrics_shape_and_keys():
    from xfel.evaluate.metrics import quantile_cell_metrics

    net = _net()
    loader = _loader(128, offset=1.0, seed=5)
    m = quantile_cell_metrics(net, loader, _CELL)
    assert {"mean_pinball", "p50_rmse", "mean_rmse", "coverage", "levels"} <= set(m)
    assert len(m["coverage"]) == DECILE.k and len(m["levels"]) == DECILE.k


def _mean_loss(net: MultiTaskFELNet, loader: DataLoader) -> float:
    net.eval()
    with torch.no_grad():
        vals = [float(cell_training_loss(net, x, y, _CELL)) for x, y in loader]
    return sum(vals) / len(vals)
