"""Assemble the structured raw dump. **NOT IMPLEMENTED -- seam only.**

Position: ``verdict -> REPORT -> viz``.

- **in**  -- every stage's ``Measurements`` for one run, as the ``RunRecorder`` laid them out
- **out** -- one structured artifact set: arrays in Parquet, scalars and lineage in JSON, plus an
  index naming every file, its stage, its n, and its units

**The report is a structured dump, not a narrative. It does not interpret the model.** It states
what was measured, over what slice, with what n and units, and where the raw values are. Reading
the numbers is the human's job; a report that draws the conclusion has made the conclusion
unfalsifiable.

Aggregates may accompany raw values; they may not replace them. If evaluation scored 500 rows, all
500 residuals appear in the dump next to the RMSE.

What will live here
-------------------
``assemble.py``  gather one run's measurements into the dump layout
``index.py``     the manifest: file -> (stage, kind, n, slice, units, produced-by)

**No Protocol for this stage, deliberately.** Assembly is a pure function from a set of
``Measurements`` to a directory layout; there is one correct implementation and no second one is
foreseeable. Adding an interface here would be an interface invented for a single implementation.
The seam that matters upstream is ``RunRecorder``, and that one exists.
"""

from __future__ import annotations

__all__: list[str] = []
