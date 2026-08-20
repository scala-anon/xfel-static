"""Optional MLflow experiment tracking + model registry for a training run.

Every entry point is a no-op unless ``TrackingConfig.enabled``, so the default pipeline never
imports mlflow. Behind the ``[tracking]`` extra. The payload builder is pure (no mlflow) so the
logged content is unit-testable offline; only :func:`log_training_run` touches the backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xfel.core.cell import Cell
    from xfel.core.config.schema import FullConfig
    from xfel.train.retrain import TrainReport

__all__ = ["training_payload", "log_training_run"]


def training_payload(
    cell: Cell, report: TrainReport, config: FullConfig
) -> tuple[dict[str, Any], dict[str, float]]:
    """Flatten a cell + :class:`TrainReport` + config into ``(params, metrics)`` for a tracker."""
    params: dict[str, Any] = {
        "cell": report.cell,
        "mode": cell.mode,
        "line": cell.line,
        "machine": cell.machine,
        "n_train": report.n_train,
        "n_test": report.n_test,
        "input_dim": report.input_dim,
        "epochs": report.epochs,
        "batch_size": config.training.batch_size,
        "learning_rate": config.training.learning_rate,
        "weight_decay": config.training.weight_decay,
        "freeze_trunk": config.training.freeze_trunk,
        "seed": config.training.seed,
        "trunk_dims": list(config.model.trunk_dims),
        "head_dims": list(config.model.head_dims),
    }
    # Split-namespaced so train/test/baseline metrics of the same name don't collide in the UI.
    metrics: dict[str, float] = {"final_train_loss": float(report.final_train_loss)}
    for split, m in (
        ("test", report.metrics),
        ("train", report.train_metrics),
        ("baseline", report.baseline_metrics),
    ):
        for name, value in m.items():
            metrics[f"{split}_{name}"] = float(value)
    return params, metrics


def log_training_run(
    config: FullConfig, cell: Cell, report: TrainReport, model: Any | None = None
) -> str | None:
    """Log one training run to MLflow when ``tracking.enabled``; else no-op returning ``None``.

    Returns the MLflow run id. Registers the model under ``tracking.model_name`` only when
    ``register_model`` is set. Raises if enabled but the ``[tracking]`` extra is absent.
    """
    tc = config.tracking
    if not tc.enabled:
        return None
    try:
        import mlflow
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "tracking.enabled=true needs the [tracking] extra: pip install 'xfel-pipeline[tracking]'"
        ) from exc

    params, metrics = training_payload(cell, report, config)
    mlflow.set_tracking_uri(tc.tracking_uri)
    mlflow.set_experiment(tc.experiment_name)
    with mlflow.start_run(run_name=tc.run_name or report.cell) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if tc.log_model and model is not None:
            _log_torch_model(model, tc)
        return run.info.run_id


def _log_torch_model(model: Any, tc: Any) -> None:
    """Log the torch model artifact, registering it under ``model_name`` when ``register_model``.

    cloudpickle (not the default traced ``pt2``) -- ``MultiTaskFELNet.forward`` routes by cell,
    so it has no single traceable graph; pickling the module object avoids needing an example.
    """
    import mlflow.pytorch

    mlflow.pytorch.log_model(
        model,
        name="model",  # mlflow 3.x renamed artifact_path -> name
        serialization_format=mlflow.pytorch.SERIALIZATION_FORMAT_PICKLE,
        registered_model_name=tc.model_name if tc.register_model else None,
    )
