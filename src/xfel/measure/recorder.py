"""The concrete :class:`~xfel.core.contracts.RunRecorder` implementations.

``FileRunRecorder`` is the on-disk sink; ``InMemoryRecorder`` is the test double. Both take a
:class:`~xfel.measure.measurements.Measurements` and are the ONLY things in the pipeline that
write a run's artifacts -- a stage fills a record and returns it.

Layout, one directory per stage under the run root::

    <root>/<stage>/scalars.json         scalars + provenance + notes
    <root>/<stage>/series/<name>.<ext>  one file per series -- ragged lengths are normal
    <root>/<stage>/tables/<name>.<ext>  one file per table
    <root>/<stage>/manifest.json        every artifact written, with its kind, n and format

⚠ **Parquet is preferred, CSV is the fallback, and the manifest says which was used.** pyarrow
rides in the ``[data]`` extra and is not always installed (it is absent from the local dev venv as
of 2026-08-18). Falling back keeps the raw values -- which are the source of truth -- from being
lost because an optional dependency was missing. A CSV here is not a second-class artifact, but it
is a different one, so it is recorded rather than silently substituted.

Every write goes through :func:`xfel.core.atomic.atomic_write`, so a preemption mid-write leaves
the prior file intact. On ``ad:default`` QOS that is not hypothetical.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xfel.core.atomic import atomic_write
from xfel.measure.measurements import Measurements

__all__ = ["FileRunRecorder", "InMemoryRecorder", "parquet_available"]


def parquet_available() -> bool:
    """Whether a Parquet engine is importable. Checked once per call, never cached at import."""
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


def _jsonable(value: Any) -> Any:
    """Coerce numpy/pandas scalars into something ``json.dumps`` accepts, recursively."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    item = getattr(value, "item", None)  # numpy scalar
    if callable(item):
        try:
            return _jsonable(item())
        except (ValueError, TypeError):
            pass
    return str(value)


class FileRunRecorder:
    """Writes a stage's measurements under ``root/<stage>/``; returns the paths it wrote.

    ``root`` is created on first record. Recording the same stage twice overwrites that stage's
    directory contents -- a rerun replaces its own artifacts and nothing else.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    # --- writers -------------------------------------------------------------------------
    def _write_json(self, path: Path, payload: Any) -> str:
        atomic_write(path, lambda tmp: tmp.write_text(json.dumps(payload, indent=2)), mkdir=True)
        return str(path)

    def _write_frame(self, directory: Path, name: str, frame: Any) -> tuple[str, str, int]:
        """Write one frame; return ``(path, format, n_rows)``.

        Parquet when an engine is present, CSV otherwise. ``index=False`` on the CSV path only for
        a default RangeIndex -- a DatetimeIndex IS data and must not be dropped on the way out.
        """
        import pandas as pd

        if not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(frame)
        directory.mkdir(parents=True, exist_ok=True)

        if parquet_available():
            path = directory / f"{name}.parquet"
            atomic_write(path, lambda tmp: frame.to_parquet(tmp), mkdir=True)
            return str(path), "parquet", len(frame)

        path = directory / f"{name}.csv"
        keep_index = not isinstance(frame.index, pd.RangeIndex)
        atomic_write(path, lambda tmp: frame.to_csv(tmp, index=keep_index), mkdir=True)
        return str(path), "csv", len(frame)

    # --- the contract --------------------------------------------------------------------
    def record(self, measurements: Measurements) -> tuple[str, ...]:
        """Persist ``measurements`` and return every path written, in write order."""
        import pandas as pd

        stage_dir = self.root / measurements.stage
        artifacts: list[dict[str, Any]] = []
        written: list[str] = []

        scalars_path = stage_dir / "scalars.json"
        written.append(
            self._write_json(
                scalars_path,
                {
                    "stage": measurements.stage,
                    "scalars": _jsonable(dict(measurements.scalars)),
                    "provenance": _jsonable(dict(measurements.provenance)),
                    "notes": list(measurements.notes),
                },
            )
        )
        artifacts.append({"path": str(scalars_path), "kind": "scalars", "format": "json"})

        for name, values in measurements.series.items():
            frame = pd.DataFrame({name: list(values)})
            path, fmt, n = self._write_frame(stage_dir / "series", name, frame)
            written.append(path)
            artifacts.append({"path": path, "kind": "series", "name": name, "format": fmt, "n": n})

        for name, table in measurements.tables.items():
            path, fmt, n = self._write_frame(stage_dir / "tables", name, table)
            written.append(path)
            artifacts.append({"path": path, "kind": "table", "name": name, "format": fmt, "n": n})

        manifest_path = stage_dir / "manifest.json"
        written.append(
            self._write_json(
                manifest_path,
                {
                    "stage": measurements.stage,
                    "parquet_available": parquet_available(),
                    "artifacts": artifacts,
                },
            )
        )
        return tuple(written)


class InMemoryRecorder:
    """Keeps every record in a list. The test double, and the reason ``RunRecorder`` is a Protocol.

    Lets a stage be tested for "did it ship its measurements?" without a filesystem, which is the
    whole point of stages returning a record instead of writing files.
    """

    def __init__(self) -> None:
        self.records: list[Measurements] = []

    def record(self, measurements: Measurements) -> tuple[str, ...]:
        self.records.append(measurements)
        return ()

    def by_stage(self, stage: str) -> Measurements:
        """The single record for ``stage``; raises if absent or duplicated."""
        hits = [m for m in self.records if m.stage == stage]
        if len(hits) != 1:
            raise KeyError(f"expected exactly 1 record for stage {stage!r}, got {len(hits)}")
        return hits[0]
