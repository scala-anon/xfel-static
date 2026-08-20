"""Static dataset construction + a content-hash version. **NOT IMPLEMENTED -- seam only.**

Position: ``validate -> DATASET -> train``. This is where "static means static" becomes a fact on
disk rather than a promise in prose.

- **in**  -- a validated frame, a recipe's data config, the cell list
- **out** -- ``(StaticDataset, Measurements)``: the curated + split frames, the fitted scalers,
  and a **content hash** over (rows, columns, config) that names this dataset for all time

Why the hash is the point. A trained model is only reproducible if the dataset it saw is
identifiable. Today a run records the recipe and the file glob, which is a *description* of a
dataset, not the dataset -- re-pulling the corpus can change the bytes without changing the
description. A content hash closes that: two runs claiming the same dataset version saw the same
rows, or one of them is lying.

The hash is also the CL guard. A new dataset produces a new hash, which requires an explicit
training run and a new model version. There is deliberately no code path from "new data arrived"
to "the model changed".

What will live here
-------------------
``build.py``    assemble the curated, scaled, per-cell-split dataset (drives ``preprocess``)
``version.py``  the content hash and its manifest (row count, time span per cell, column list,
                the resolved data config, the scaler parameters)

⚠ A ``StaticDataset`` is immutable once versioned. Nothing appends inference rows to it.

Interface: ``DatasetBuilder`` in :mod:`xfel.core.contracts`.
"""

from __future__ import annotations

__all__: list[str] = []
