"""Per-mode metrics: array correctness + per-cell / forgetting-matrix shapes."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # skip cleanly where the [model] extra is absent

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402 -- after guard

from xfel.core.cell import Cell  # noqa: E402
from xfel.evaluate.metrics import (  # noqa: E402
    evaluate_model,
    forgetting_matrix,
    per_cell_metrics,
    regression_metrics,
)
from xfel.model import MultiTaskFELNet  # noqa: E402


def test_perfect_prediction_is_zero_error_unit_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, y.copy())
    assert m["mae"] == 0.0
    assert m["medae"] == 0.0
    assert m["mse"] == 0.0
    assert m["rmse"] == 0.0
    assert m["log_mae"] == 0.0
    assert m["r2"] == pytest.approx(1.0)


def test_known_rmse_and_log_error():
    y_true = np.array([0.0, 0.0])
    y_pred = np.array([1.0, 3.0])
    m = regression_metrics(y_true, y_pred)
    # errors 1 and 3 -> mae 2, medae 2, mse (1+9)/2=5, rmse sqrt(5)
    assert m["mae"] == pytest.approx(2.0)
    assert m["medae"] == pytest.approx(2.0)
    assert m["mse"] == pytest.approx(5.0)
    assert m["rmse"] == pytest.approx(np.sqrt(5.0))
    # log1p(pred) - log1p(0) = log1p(pred); mean(|log2|, |log4|)
    expected_log = (np.log1p(1.0) + np.log1p(3.0)) / 2.0
    assert m["log_mae"] == pytest.approx(expected_log)


def test_zero_variance_truth_r2_is_nan_not_zero():
    # E1: a degenerate (constant-truth) slice must fail visibly. The old 0.0 silently read as
    # "ties the mean", which is a claim, not an error signal.
    m = regression_metrics(np.array([5.0, 5.0, 5.0]), np.array([5.0, 6.0, 4.0]))
    assert np.isnan(m["r2"])


def test_regression_metrics_shares_the_freshness_core():
    # E3: the two metric implementations must be ONE. Any drift between them shows up here.
    from xfel.evaluate.freshness import metric_set

    rng = np.random.default_rng(3)
    y = rng.gamma(2.0, 0.2, size=200)
    p = y + rng.normal(0.0, 0.05, size=200)
    m = regression_metrics(y, p)
    core = metric_set(y, p)
    for key in ("mae", "medae", "rmse", "r2"):
        assert m[key] == core[key]


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        regression_metrics(np.zeros(3), np.zeros(4))


def _cells():
    return [Cell("sase", "HXR", "NC"), Cell("xleap", "SXR", "NC")]


def _loader(n: int, in_dim: int) -> DataLoader:
    x = torch.randn(n, in_dim)
    y = torch.rand(n, 1)
    return DataLoader(TensorDataset(x, y), batch_size=4)


def _net(in_dim: int = 6):
    return MultiTaskFELNet(input_size=in_dim, cells=_cells(), trunk_dims=(8, 4), head_dims=(4,))


def test_evaluate_model_returns_full_scorecard():
    net = _net()
    m = evaluate_model(net, _loader(10, 6), Cell("sase", "HXR", "NC"))
    assert set(m) == {"mae", "medae", "mse", "rmse", "r2", "log_mae"}
    assert m["rmse"] >= 0.0


def test_per_cell_metrics_keyed_by_cell_key():
    net = _net()
    loaders = {cell: _loader(8, 6) for cell in _cells()}
    out = per_cell_metrics(net, loaders)
    assert set(out) == {"sase|HXR|NC", "xleap|SXR|NC"}
    for scorecard in out.values():
        assert "rmse" in scorecard


def test_forgetting_matrix_is_full_cross_product_of_rmse():
    net = _net()
    loaders = {cell: _loader(8, 6) for cell in _cells()}
    matrix = forgetting_matrix(net, loaders)
    keys = {"sase|HXR|NC", "xleap|SXR|NC"}
    assert set(matrix) == keys
    for eval_key, row in matrix.items():
        assert set(row) == keys  # every head scored on every cell's data
        for rmse in row.values():
            assert isinstance(rmse, float) and rmse >= 0.0
