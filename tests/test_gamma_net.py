"""Gamma-mode wiring: net heads, NLL loss training -- end to end.

Complements test_gamma.py (pure math) by exercising the net/trainer plumbing in gamma mode on a tiny
synthetic cell. CPU, deterministic.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from xfel.core.cell import Cell
from xfel.model.net import MultiTaskFELNet
from xfel.train.losses import cell_training_loss
from xfel.train.trainer import train_cell

_CELL_A = Cell("sase", "SXR", "SC")
_CELL_B = Cell("xleap", "SXR", "SC")
_DIM = 4


def _loader(n: int, *, offset: float, seed: int) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, _DIM, generator=g)
    # positive, feature-dependent target so a real head can beat the constant-gamma baseline.
    y = (offset + 0.5 * x[:, :1] + 0.1 * torch.randn(n, 1, generator=g)).clamp(min=0.05)
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)


def _net(cells=(_CELL_A,)) -> MultiTaskFELNet:
    torch.manual_seed(0)
    return MultiTaskFELNet(
        _DIM, list(cells), trunk_dims=(8, 4), head_dims=(4,), distribution="gamma"
    )


def _mean_loss(net: MultiTaskFELNet, loader: DataLoader, cell: Cell) -> float:
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            tot += float(cell_training_loss(net, x, y, cell))
            n += 1
    return tot / n


def test_point_net_has_no_gamma_heads() -> None:
    net = MultiTaskFELNet(_DIM, [_CELL_A], trunk_dims=(8, 4), head_dims=(4,))
    assert net.distribution is None
    assert len(net.gamma_loc_heads) == 0
    assert net.dispersion_head is None
    assert net.dispersion_param_names() == set()
    try:
        net.forward_gamma(torch.randn(2, _DIM), _CELL_A)
    except RuntimeError:
        pass
    else:
        raise AssertionError("point-mode net must refuse forward_gamma")


def test_cannot_set_both_distributional_modes() -> None:
    from xfel.model.quantile import DECILE

    try:
        MultiTaskFELNet(_DIM, [_CELL_A], quantile_spec=DECILE, distribution="gamma")
    except ValueError:
        pass
    else:
        raise AssertionError("must reject both quantile_spec and distribution")


def test_gamma_net_shapes_and_shared_dispersion() -> None:
    net = _net(cells=(_CELL_A, _CELL_B))
    net.eval()
    x = torch.randn(7, _DIM)
    assert net(x, _CELL_A).shape == (7, 1)  # point (mean) head unchanged
    mu_a, phi_a = net.forward_gamma(x, _CELL_A)
    mu_b, phi_b = net.forward_gamma(x, _CELL_B)
    assert mu_a.shape == (7, 1) and phi_a.shape == (7, 1)
    assert torch.all(mu_a > 0) and torch.all(phi_a > 0)
    # dispersion head is shared -> phi identical across cells for the same input (eval, no dropout)
    assert torch.equal(phi_a, phi_b)
    # location head is per-cell -> mu differs
    assert not torch.equal(mu_a, mu_b)


def test_train_cell_reduces_gamma_loss() -> None:
    net = _net()
    loader = _loader(256, offset=1.0, seed=1)
    before = _mean_loss(net, loader, _CELL_A)
    train_cell(net, loader, _CELL_A, epochs=40, lr=1e-2, device="cpu", log_every=0)
    after = _mean_loss(net, loader, _CELL_A)
    assert after < before


def test_graft_copies_mean_head_into_gamma_loc() -> None:
    # After grafting, the gamma-mu head must reproduce the MSE mean head exactly (same detached-trunk
    # input + identical architecture), so gamma mu == mean-head output in eval mode.
    net = _net(cells=(_CELL_A, _CELL_B))
    net.eval()
    # perturb the mean head so it differs from the (independently-init) gamma-loc head
    with torch.no_grad():
        for p in net.heads["sase__SXR__SC"].parameters():
            p.add_(0.5)
    x = torch.randn(6, _DIM)
    mean_out = net(x, _CELL_A)  # mean head over trunk(x)
    mu_before, _ = net.forward_gamma(x, _CELL_A)
    assert not torch.allclose(mu_before, mean_out)  # differ before graft
    mu_b_before, _ = net.forward_gamma(x, _CELL_B)
    net.graft_mean_into_gamma_loc(_CELL_A)
    mu_after, _ = net.forward_gamma(x, _CELL_A)
    # gamma mu now equals the mean head's output (both consume the same detached trunk features)
    assert torch.allclose(mu_after, mean_out, atol=1e-6)
    # grafting cell A leaves cell B's gamma-loc head untouched (per-cell heads)
    assert torch.equal(net.forward_gamma(x, _CELL_B)[0], mu_b_before)


def test_freeze_gamma_loc_pins_mu() -> None:
    # Freezing the gamma-location head keeps mu fixed under NLL training (only the dispersion head
    # moves), so mu can be pinned to the MSE mean head during streaming.
    net = _net()
    name = "sase__SXR__SC"
    loc_before = [p.detach().clone() for p in net.gamma_loc_heads[name].parameters()]
    assert net.dispersion_head is not None
    disp_before = [p.detach().clone() for p in net.dispersion_head.parameters()]
    net.freeze_gamma_loc(_CELL_A, True)
    assert all(not p.requires_grad for p in net.gamma_loc_heads[name].parameters())
    train_cell(
        net,
        _loader(128, offset=1.0, seed=3),
        _CELL_A,
        epochs=20,
        lr=1e-2,
        device="cpu",
        log_every=0,
    )
    for p, b in zip(net.gamma_loc_heads[name].parameters(), loc_before):
        assert torch.equal(p, b)  # mu head frozen -> unchanged
    assert any(
        not torch.equal(p, b) for p, b in zip(net.dispersion_head.parameters(), disp_before)
    )  # dispersion still trains
    net.freeze_gamma_loc(_CELL_A, False)
    assert all(p.requires_grad for p in net.gamma_loc_heads[name].parameters())


def test_graft_rejects_point_mode() -> None:
    net = MultiTaskFELNet(_DIM, [_CELL_A], trunk_dims=(8, 4), head_dims=(4,))  # point mode
    try:
        net.graft_mean_into_gamma_loc(_CELL_A)
    except RuntimeError:
        pass
    else:
        raise AssertionError("graft must refuse point-mode nets")


def test_grad_clip_active_only_in_distributional_mode() -> None:
    # gamma net: clip engages; point net: clip stays None (byte-identical golden path). Smoke via a
    # single train_cell call that must run without error under a finite clip.
    net = _net()
    loader = _loader(64, offset=1.0, seed=3)
    hist = train_cell(
        net, loader, _CELL_A, epochs=3, lr=1e-2, device="cpu", log_every=0, grad_clip_norm=1.0
    )
    assert len(hist) == 3 and all(torch.isfinite(torch.tensor(h)) for h in hist)
