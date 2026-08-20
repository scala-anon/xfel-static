"""End-to-end smoke: curate -> model -> evaluate, incl. the transfer path.

Behavioural golden, not bit-exact (torch training is nondeterministic across
builds): asserts the pipeline wires together and yields finite, positive outputs.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402 -- after importorskip guard
import pandas as pd  # noqa: E402

from xfel.core.cell import Cell  # noqa: E402
from xfel.preprocess.features import TARGET  # noqa: E402
from xfel.preprocess.split import TimeBasedSplit  # noqa: E402
from xfel.evaluate.metrics import (  # noqa: E402
    evaluate_model,
    forgetting_matrix,
    per_cell_metrics,
    regression_metrics,
)
from xfel.model import MultiTaskFELNet, create_dataloaders  # noqa: E402
from xfel.train.trainer import train_cell  # noqa: E402

_INPUTS = [f"f{i}" for i in range(6)]


def _frame(n: int = 240, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6)).astype("float32")
    target = np.abs(2.0 * x[:, 0] + x[:, 1] + 5.0).astype("float32")
    data = {name: x[:, i] for i, name in enumerate(_INPUTS)}
    data[TARGET] = target
    frame = pd.DataFrame(data)
    frame["time"] = pd.date_range("2026-01-01", periods=n, freq="min")
    return frame


def test_regression_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["mae"] == 0.0 and m["rmse"] == 0.0 and m["r2"] == 1.0


def test_curate_to_model_to_evaluate():
    frame = _frame()
    train_df, test_df = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(frame, "time")
    assert train_df["time"].max() < test_df["time"].min()

    train_loader, test_loader = create_dataloaders(
        train_df, test_df, _INPUTS, [TARGET], batch_size=32
    )
    cell = Cell("xleap", "SXR", "NC")
    net = MultiTaskFELNet(input_size=len(_INPUTS), cells=[cell], trunk_dims=(16, 8), head_dims=(4,))
    train_cell(net, train_loader, cell, epochs=1, lr=1e-3)

    metrics = evaluate_model(net, test_loader, cell)
    assert {"mae", "mse", "rmse", "r2", "log_mae"} <= set(metrics)
    assert all(np.isfinite(v) for v in metrics.values())


def test_transfer_freeze_trunk_add_head_and_forgetting():
    frame = _frame()
    train_df, test_df = TimeBasedSplit(test_fraction=0.25).split(frame, "time")
    train_loader, test_loader = create_dataloaders(
        train_df, test_df, _INPUTS, [TARGET], batch_size=32
    )
    rich = Cell("xleap", "SXR", "NC")  # data-rich anchor
    poor = Cell("xleap", "HXR", "NC")  # data-poor transfer target

    net = MultiTaskFELNet(input_size=len(_INPUTS), cells=[rich], trunk_dims=(16, 8), head_dims=(4,))
    train_cell(net, train_loader, rich, epochs=1, lr=1e-3)

    # Transfer: freeze the shared trunk, add + fine-tune only the poor cell's head.
    net.freeze_trunk()
    net.add_head(poor)
    train_cell(net, train_loader, poor, epochs=1, lr=1e-3)
    assert all(not p.requires_grad for p in net.trunk.parameters())  # trunk stayed frozen

    loaders = {rich: test_loader, poor: test_loader}
    per_cell = per_cell_metrics(net, loaders)
    assert {rich.key, poor.key} <= set(per_cell)

    fmatrix = forgetting_matrix(net, loaders)
    # cross-cell RMSE is defined for every (eval-head, data-cell) pair and finite
    assert np.isfinite(fmatrix[rich.key][poor.key])
    assert np.isfinite(fmatrix[poor.key][rich.key])
