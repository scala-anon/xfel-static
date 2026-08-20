"""MLflow tracking: the pure payload builder, the disabled no-op, and a real round-trip."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # TrainReport / the model live behind the [model] extra

from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config.schema import FullConfig  # noqa: E402
from xfel.evaluate.tracking import log_training_run, training_payload  # noqa: E402
from xfel.model.net import MultiTaskFELNet  # noqa: E402
from xfel.train.retrain import TrainReport  # noqa: E402

_CELL = Cell("sase", "HXR", "NC")


def _report() -> TrainReport:
    return TrainReport(
        cell=_CELL.key,
        n_train=100,
        n_test=20,
        input_dim=6,
        epochs=3,
        final_train_loss=0.12,
        metrics={"rmse": 0.5, "r2": -1.0},
        train_metrics={"rmse": 0.3, "r2": 0.9},
        baseline_metrics={"rmse": 0.8},
        target_train_std=1.0,
        target_test_std=0.4,
    )


def test_training_payload_flattens_and_namespaces():
    params, metrics = training_payload(_CELL, _report(), FullConfig())
    # config + cell params present
    assert params["cell"] == _CELL.key
    assert params["mode"] == "sase" and params["line"] == "HXR"
    assert params["epochs"] == 3
    # metrics are split-namespaced so same-named train/test/baseline don't collide
    assert metrics["test_rmse"] == 0.5
    assert metrics["train_rmse"] == 0.3
    assert metrics["baseline_rmse"] == 0.8
    assert metrics["final_train_loss"] == pytest.approx(0.12)
    assert all(isinstance(v, float) for v in metrics.values())


def test_log_training_run_disabled_is_noop():
    cfg = FullConfig()  # tracking.enabled defaults False
    assert cfg.tracking.enabled is False
    # returns None without touching mlflow (safe even when the extra is absent)
    assert log_training_run(cfg, _CELL, _report(), model=None) is None


# mlflow 3.x's file backend spams codecs.open() DeprecationWarnings on py3.14 -- third-party noise.
@pytest.mark.filterwarnings("ignore:codecs.open:DeprecationWarning")
def test_log_training_run_round_trips(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")  # the [tracking] extra
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")  # 3.x gates the file backend

    cfg = FullConfig()
    cfg.tracking.enabled = True
    cfg.tracking.tracking_uri = f"file://{tmp_path}"
    cfg.tracking.experiment_name = "xfel-test"
    cfg.tracking.register_model = False  # the file store has no model registry
    net = MultiTaskFELNet(6, [_CELL], trunk_dims=(8, 4), head_dims=(4,))

    run_id = log_training_run(cfg, _CELL, _report(), net)
    assert run_id

    mlflow.set_tracking_uri(f"file://{tmp_path}")
    run = mlflow.get_run(run_id)
    assert run.data.metrics["test_rmse"] == pytest.approx(0.5)
    assert run.data.params["epochs"] == "3"
