"""Schema / range / completeness gate on an ingested frame. **NOT IMPLEMENTED -- seam only.**

Position: ``ingest -> VALIDATE -> preprocess``. It runs before anything is repaired, so it can
still see the data as it arrived.

- **in**  -- the raw ingested frame plus the line's expected schema
- **out** -- ``(frame, Measurements)`` if every gate passes, otherwise a raised error naming the
  gate, the column, and the count. Validation does not silently drop.

Why this is its own stage. The checks exist today but are scattered: ``doctor.py`` probes paths
and CUDA, ``train/common.py::_check_schema`` verifies the target and feature columns are present,
and range/completeness checks live in ad-hoc probe scripts. Nothing produces one machine-readable
statement of "this dataset was fit to train on". Collecting them here gives that statement a
single artifact, and separates *rejecting bad data* (this stage) from *repairing suspect values*
(:mod:`xfel.preprocess.clipping`) -- a distinction the pipeline is repeatedly misread on.

What will live here
-------------------
``schema.py``        column presence, dtype, index uniqueness + monotonicity
``ranges.py``        physical bounds per PV (a negative pulse energy is a broken read, not an outlier)
``completeness.py``  NaN fraction per column and per time window; coverage against the calendar

⚠ This stage is a GATE, not a repair. It reports and raises. It must not clip, cap, impute, or
drop -- if a value can be salvaged, that decision belongs downstream where it is counted.

Interface: ``Validator`` in :mod:`xfel.core.contracts`.
"""

from __future__ import annotations

__all__: list[str] = []
