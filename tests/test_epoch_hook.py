"""``train_cell``'s ``on_epoch`` hook must not perturb training.

The hook exists so a long run can score the holdout DURING training instead of only at the end --
at a 10,000-epoch budget the endpoint alone cannot tell "still improving" from "converged 6,000
epochs ago" from "overfitting since epoch 800".

That is only worth having if turning it on does not change what is being measured. Two ways it
could: the callback could take a draw from the global RNG (shifting every subsequent dropout mask),
or it could leave the model in ``eval()`` (silently disabling dropout for the rest of the run).
Both are tested here against a real training loop, not asserted in a docstring.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from xfel.core.cell import Cell  # noqa: E402
from xfel.model import MultiTaskFELNet  # noqa: E402
from xfel.train.trainer import train_cell  # noqa: E402

_CELL = Cell("sase", "HXR", "NC")
_EPOCHS = 6


# ⚠ These widths are not arbitrary. ``net._DROPOUT_WIDTHS`` is {128, 64, 16}, so a Dropout layer is
# inserted ONLY after a layer of one of those widths -- the golden's (8, 4) / (4,) net contains no
# dropout at all. A fixture built on those dims would make every test below vacuous: with no
# dropout there is no RNG draw during training, so nothing could perturb the stream. Caught by
# ``test_a_hook_that_leaves_the_model_in_eval_mode_DOES_perturb_training`` on 2026-08-18.
_TRUNK_DIMS = (128, 64)
_HEAD_DIMS = (16,)


def _net(seed: int = 0, in_dim: int = 6):
    torch.manual_seed(seed)
    return MultiTaskFELNet(
        input_size=in_dim,
        cells=[_CELL],
        trunk_dims=_TRUNK_DIMS,
        head_dims=_HEAD_DIMS,
        dropout=0.5,
    )


def test_the_fixture_actually_contains_dropout():
    """The precondition every other test in this file rests on, asserted rather than assumed."""
    assert any(isinstance(m, torch.nn.Dropout) for m in _net().modules()), (
        f"no Dropout in a net with trunk={_TRUNK_DIMS} head={_HEAD_DIMS}; "
        "check net._DROPOUT_WIDTHS -- every perturbation test here is vacuous without it"
    )


def _loader(n: int = 32, in_dim: int = 6, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=gen)
    y = torch.rand(n, 1, generator=gen)
    return DataLoader(TensorDataset(x, y), batch_size=8)


def _train(on_epoch=None, *, seed: int = 0) -> list[float]:
    torch.manual_seed(seed)
    net = _net(seed)
    torch.manual_seed(seed)  # same stream at the first batch either way
    return train_cell(
        net, _loader(seed=seed), _CELL, epochs=_EPOCHS, lr=1e-2, log_every=0, on_epoch=on_epoch
    )


def test_no_hook_is_the_historical_path():
    """``on_epoch=None`` must be byte-identical to before the parameter existed.

    Dropout is 0.5 here on purpose: a shifted RNG stream shows up immediately, where a
    dropout-free net would hide it.
    """
    assert _train() == _train()


def test_an_observing_hook_does_not_change_the_loss_trajectory():
    """A callback that only READS must leave training bit-for-bit identical.

    Exact equality, not a tolerance: the callback performs no arithmetic on the model, so any
    difference at all is a perturbation, and a tolerance would hide exactly the class of defect
    this test exists to catch.
    """
    seen: list[tuple[int, float]] = []
    without = _train()
    with_hook = _train(on_epoch=lambda e, loss: seen.append((e, loss)))

    assert with_hook == without
    assert [e for e, _loss in seen] == list(range(_EPOCHS))
    assert [loss for _e, loss in seen] == without


def test_an_eval_mode_hook_that_restores_train_mode_does_not_perturb_training():
    """The realistic case: the hook flips to ``eval()``, does a forward pass, flips back.

    Under ``eval()`` dropout is a no-op and takes NO draw from the global generator, so the
    training stream is untouched. This is the guarantee ``run_training``'s ``eval_every`` path
    relies on -- and it is the caller's to keep, so it is pinned at the caller's shape.
    """
    net_holder: dict[str, object] = {}

    def hook(_epoch: int, _loss: float) -> None:
        net = net_holder["net"]
        net.eval()
        try:
            with torch.no_grad():
                net(torch.zeros(4, 6), _CELL)
        finally:
            net.train()

    torch.manual_seed(0)
    net = _net(0)
    net_holder["net"] = net
    torch.manual_seed(0)
    with_eval = train_cell(
        net, _loader(seed=0), _CELL, epochs=_EPOCHS, lr=1e-2, log_every=0, on_epoch=hook
    )

    assert with_eval == _train()


def test_a_hook_that_leaves_the_model_in_eval_mode_DOES_perturb_training():
    """The control, and the reason the ``finally: net.train()`` above is load-bearing.

    If this ever stops differing, dropout has stopped mattering in the fixture and the three tests
    above have gone vacuous -- they would pass whether or not the hook perturbs anything.
    """
    net_holder: dict[str, object] = {}

    def bad_hook(_epoch: int, _loss: float) -> None:
        net_holder["net"].eval()  # no restore -- dropout stays off for every later epoch

    torch.manual_seed(0)
    net = _net(0)
    net_holder["net"] = net
    torch.manual_seed(0)
    leaked = train_cell(
        net, _loader(seed=0), _CELL, epochs=_EPOCHS, lr=1e-2, log_every=0, on_epoch=bad_hook
    )

    assert leaked != _train(), (
        "leaving the model in eval() no longer changes training -- the fixture's dropout has "
        "stopped biting and the perturbation tests above are now vacuous"
    )
