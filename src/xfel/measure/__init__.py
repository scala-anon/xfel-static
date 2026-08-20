"""The raw-value sink every stage writes to.

    RAW VALUES  ->  STRUCTURED METRICS  ->  GRAPHS

Raw values are the source of truth. A stage that computes a number and drops it is unfinished:
if training runs 100 epochs, all 100 are retained; if evaluation scores 500 rows, all 500
residuals are retained. ``rmse = 4.2`` may accompany them, it may not replace them.

**The contract this package exists to enforce**

A stage returns ``(payload, Measurements)`` and writes NO files. The ``RunRecorder`` owns all
I/O. That inversion is the point: it makes "did this stage ship its measurements?" a type-level
question instead of a code-review question, and it keeps pure logic testable without a filesystem.

- **in**  -- a ``Measurements`` record from any stage
- **out** -- arrays to Parquet, scalars and lineage to JSON, under the run's output root

What lives here
---------------
``measurements.py``  the ``Measurements`` record -- what a stage returns
``recorder.py``      ``FileRunRecorder`` (atomic writes, one directory per stage, a manifest
                     naming every artifact) and ``InMemoryRecorder`` (the test double)

**Wired in as of 2026-08-18:** :func:`xfel.train.retrain.run_training` builds a ``Measurements``
on every run and records it when a recorder is injected. Its per-epoch training trajectory used to
be computed and discarded -- ``final_train_loss = history[-1]`` kept one number out of N. At a
10,000-epoch budget that is one number out of ten thousand, and the epoch curve IS the question.

Interface: ``RunRecorder`` in :mod:`xfel.core.contracts`.
"""

from __future__ import annotations

from xfel.measure.measurements import Measurements
from xfel.measure.recorder import FileRunRecorder, InMemoryRecorder, parquet_available

__all__ = ["Measurements", "FileRunRecorder", "InMemoryRecorder", "parquet_available"]
