"""Freeze and version a trained model artifact. **NOT IMPLEMENTED -- seam only.**

Position: ``train -> REGISTRY -> inference``. The registry is the boundary the pipeline's central
prohibition is enforced at.

- **in**  -- a trained network, the dataset version it saw, the resolved config, the eval metrics
- **out** -- ``(ModelVersion, Measurements)``: an immutable on-disk artifact with an id, plus the
  lineage needed to reproduce it

**A frozen model artifact is immutable** (CLAUDE.md invariant 5). Inference LOADS it; nothing
mutates it. A new dataset means a new, explicitly-trained model version -- never an update to an
existing one. There is no ``update()`` on this interface and there must never be one: that
absence is the mechanism, not the documentation.

What will live here
-------------------
``freeze.py``   write the artifact: ``state_dict``, input column list AND ORDER, scaler
                parameters, cell -> head mapping, dataset content hash, config, git sha
``version.py``  the model version id and its manifest
``load.py``     read an artifact back, verifying the input columns still resolve

⚠ The input column ORDER is part of the artifact. ``input_cols`` indexes the model's input array,
so loading a model against a reordered feature list silently permutes every learned weight. Freeze
the order; verify it on load.

Interface: ``ModelRegistry`` in :mod:`xfel.core.contracts`.
"""

from __future__ import annotations

__all__: list[str] = []
