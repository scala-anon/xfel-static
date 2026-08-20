"""Concrete :class:`~xfel.core.contracts.RunTracker` implementations (MLflow / no-op)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from xfel.core.config.schema import FullConfig

__all__ = ["NullTracker", "MLflowTracker", "default_tracker"]


class NullTracker:
    """A tracker that logs nothing -- the ``tracking.enabled=False`` path.

    Keeps the disabled path dependency-free: no ``mlflow`` import ever happens.
    """

    def log_run(self, config: Any, cell: Any, report: Any, model: Any) -> Optional[str]:
        return None


class MLflowTracker:
    """Logs a finished run to MLflow via :func:`xfel.evaluate.tracking.log_training_run`.

    ``mlflow`` is imported lazily (inside ``log_training_run``), so constructing this tracker
    -- or importing this module -- stays free of the ``[tracking]`` extra.
    """

    def log_run(self, config: Any, cell: Any, report: Any, model: Any) -> Optional[str]:
        from xfel.evaluate.tracking import log_training_run

        return log_training_run(config, cell, report, model)


def default_tracker(config: "FullConfig") -> "RunTracker":
    """The tracker a driver uses when none is injected: MLflow if enabled, else no-op."""
    return MLflowTracker() if config.tracking.enabled else NullTracker()


if TYPE_CHECKING:
    from xfel.core.contracts import RunTracker
