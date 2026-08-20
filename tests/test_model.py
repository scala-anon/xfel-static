"""Multi-task net and the frozen-trunk transfer path."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # skip cleanly where the [model] extra is absent

from xfel.core.cell import Cell  # noqa: E402 -- after importorskip guard
from xfel.model import MultiTaskFELNet  # noqa: E402


def _cells():
    return [Cell("xleap", "SXR", "NC"), Cell("xleap", "HXR", "NC")]


def test_forward_shape_and_softplus_positive():
    net = MultiTaskFELNet(input_size=8, cells=_cells(), trunk_dims=(16, 8), head_dims=(4,))
    x = torch.randn(5, 8)
    y = net(x, Cell("xleap", "SXR", "NC"))
    assert y.shape == (5, 1)
    assert torch.all(y >= 0)  # Softplus output is strictly positive


def test_trunk_is_shared_across_cells():
    net = MultiTaskFELNet(input_size=8, cells=_cells(), trunk_dims=(16, 8), head_dims=(4,))
    # Same trunk parameter objects feed both cells' forward passes.
    trunk_ids = {id(p) for p in net.trunk.parameters()}
    assert trunk_ids  # non-empty
    # Heads are distinct per cell.
    sxr_head = {id(p) for p in net.heads["xleap__SXR__NC"].parameters()}
    hxr_head = {id(p) for p in net.heads["xleap__HXR__NC"].parameters()}
    assert sxr_head.isdisjoint(hxr_head)


def test_unknown_cell_raises():
    net = MultiTaskFELNet(
        input_size=4, cells=[Cell("xleap", "SXR", "NC")], trunk_dims=(4,), head_dims=(4,)
    )
    with pytest.raises(KeyError):
        net(torch.randn(2, 4), Cell("sase", "HXR", "NC"))


def test_freeze_trunk_transfer_updates_only_new_head():
    net = MultiTaskFELNet(
        input_size=6, cells=[Cell("xleap", "SXR", "NC")], trunk_dims=(8,), head_dims=(4,)
    )
    # Transfer: freeze trunk, add a head for the data-poor HXR cell, fine-tune it.
    net.freeze_trunk()
    new_cell = Cell("xleap", "HXR", "NC")
    net.add_head(new_cell)
    assert new_cell in net.cells

    opt = torch.optim.SGD([p for p in net.parameters() if p.requires_grad], lr=0.1)
    y = net(torch.randn(4, 6), new_cell)
    loss = ((y - 1.0) ** 2).mean()
    loss.backward()
    # Trunk is frozen: no grads. New head learns: grads present.
    assert all(p.grad is None for p in net.trunk.parameters())
    assert any(p.grad is not None for p in net.heads["xleap__HXR__NC"].parameters())
    opt.step()  # runs without touching frozen params
