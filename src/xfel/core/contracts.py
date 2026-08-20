"""Protocols at the stage seams -- the pipeline's interfaces.

Stdlib-only: heavy types appear only under ``TYPE_CHECKING`` so importing this
module never pulls in the scientific stack.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    import pandas as pd

    from xfel.measure import Measurements

__all__ = [
    "DataSource",
    "EventLabeler",
    "FrameLabeler",
    "SplitStrategy",
    "Model",
    "ModelBuilder",
    "RunTracker",
    "Label",
    # Stage seams whose implementations are not written yet (2026-08-18). Each names a real
    # substitution point -- a second implementation is expected, or a test fake obviously is.
    # Stages with exactly one foreseeable implementation (report assembly, figure rendering)
    # deliberately have NO Protocol here; see those packages' docstrings.
    "RunRecorder",
    "Validator",
    "DatasetBuilder",
    "ModelRegistry",
    "Predictor",
    "VerdictRule",
]


class Label(Protocol):
    """The verdict an :class:`EventLabeler` produces for one event's text."""

    primary_class: str
    all_flags: str


@runtime_checkable
class DataSource(Protocol):
    """Anything that yields a time-indexed sample frame for a run config."""

    def get_data(self, cfg: Any) -> "pd.DataFrame": ...


@runtime_checkable
class EventLabeler(Protocol):
    """Maps free event text to a mode label (primary class + overlapping flags)."""

    def classify(self, text: str) -> Label: ...


@runtime_checkable
class SplitStrategy(Protocol):
    """Splits a frame into (train, test). Implementations must be leakage-safe."""

    def split(self, df: "pd.DataFrame", time_col: str) -> "tuple[pd.DataFrame, pd.DataFrame]": ...


@runtime_checkable
class FrameLabeler(Protocol):
    """Fuses calendar mode + delivery gate (+ optional beam-truth) onto an archiver frame.

    The frame-level counterpart to :class:`EventLabeler`: it writes ``primary_class`` on a
    whole time-indexed sample frame rather than classifying one event's free text.
    """

    def label(
        self,
        df: "pd.DataFrame",
        calendar_csv: Any,
        *,
        line: str,
        floor: float,
        machine: str | None = None,
        use_taper: bool,
        use_mode_pv: bool = False,
    ) -> "pd.DataFrame": ...


@runtime_checkable
class Model(Protocol):
    """A surrogate that predicts intensity for a sample, conditioned on a cell."""

    def forward(self, x: Any, cell: Any) -> Any: ...


@runtime_checkable
class ModelBuilder(Protocol):
    """Builds a fresh per-run surrogate for a feature width + the run's cells.

    Injecting this collapses the identical ``MultiTaskFELNet(...)`` construction that the
    train / continual / ablation drivers each repeated inline, so architecture wiring lives
    in one place instead of four.
    """

    def build(self, input_dim: int, cells: Any) -> Model: ...


@runtime_checkable
class RunTracker(Protocol):
    """Logs a finished training run to an experiment tracker; returns its run id (or None).

    Separates tracking infrastructure (MLflow I/O) from the data/training operations in the
    driver -- a no-op implementation keeps the ``tracking.enabled=False`` path dependency-free.
    """

    def log_run(self, config: Any, cell: Any, report: Any, model: Any) -> Optional[str]: ...


# --- seams for the stages that are not built yet -----------------------------------------
# Declared here so the shape of each unbuilt stage is stated once, in the same file as the
# stages that do exist. Nothing implements these yet.


@runtime_checkable
class RunRecorder(Protocol):
    """The single owner of run I/O: takes a stage's :class:`~xfel.measure.Measurements`, writes it.

    A stage returns ``(payload, Measurements)`` and writes nothing itself. Inverting it this way
    is what makes "every stage ships its measurements" checkable rather than aspirational, and it
    keeps stage logic testable with an in-memory recorder and no filesystem.

    Real seam: the in-memory recorder tests use and the atomic on-disk recorder a run uses are
    different implementations of the same contract, and every stage takes one.

    ``record`` returns the artifact paths it wrote, so a caller can cite them (invariant 8).
    """

    def record(self, measurements: "Measurements") -> "tuple[str, ...]": ...


@runtime_checkable
class Validator(Protocol):
    """A gate on an ingested frame: report what is wrong, raise if it is disqualifying.

    Real seam: schema, physical-range and completeness gates are separate implementations run
    as a list, and a recipe may enable a subset.

    ⚠ A validator does not repair. It must not clip, cap, impute, or drop -- repair is counted
    downstream in :mod:`xfel.preprocess.clipping`, and conflating the two hides censoring.
    """

    def check(self, df: "pd.DataFrame", *, line: str) -> "Measurements": ...


@runtime_checkable
class DatasetBuilder(Protocol):
    """Builds the immutable static dataset for a run and names it by content hash.

    Real seam: the pickle-cache corpus, a live archiver pull, and a committed test fixture are
    different sources behind one contract.

    ``version`` must be a hash of the CONTENT (rows, columns, resolved config), not of the
    description (glob, recipe id) -- two runs claiming the same version must have seen the same
    rows.
    """

    def build(self, cfg: Any, cells: Any) -> "tuple[Any, Measurements]": ...

    def version(self, dataset: Any) -> str: ...


@runtime_checkable
class ModelRegistry(Protocol):
    """Freezes a trained model into an immutable, identified artifact -- and loads it back.

    Real seam: a filesystem registry and an MLflow-backed one are both wanted, and tests need a
    third that never touches disk.

    ⚠ There is deliberately NO ``update`` method. A trained model is immutable for inference; a
    new dataset means a new, explicitly-trained version. The absence is the enforcement.
    """

    def freeze(self, model: Any, *, dataset_version: str, config: Any) -> str: ...

    def load(self, model_version: str) -> Any: ...


@runtime_checkable
class Predictor(Protocol):
    """Predicts intensity for new rows from a FROZEN model version.

    Real seam: the point, quantile and gamma heads already produce different prediction objects
    from the same call site.

    ⚠ No optimizer, no ``fit``, no ``update``, no ``partial_fit`` -- now or ever. Prediction runs
    under ``no_grad`` on a model loaded from an immutable artifact, using the frozen scalers.
    """

    def predict(self, df: "pd.DataFrame", *, model_version: str) -> "tuple[Any, Measurements]": ...


@runtime_checkable
class VerdictRule(Protocol):
    """Decides PASS / FAIL / INCONCLUSIVE against a criterion stated before the run.

    Real seam: one rule per criterion kind (beats-baseline, below-threshold,
    within-tolerance), selected by the recipe.

    ⚠ ``INCONCLUSIVE`` is a first-class outcome -- n too small, slice too censored, baseline
    unavailable. Collapsing it into PASS or FAIL discards the only honest answer.
    """

    def decide(self, metrics: Any, criterion: Any) -> "tuple[str, Measurements]": ...
