"""Load a frozen model and predict. **NOT IMPLEMENTED -- seam only.**

Position: ``registry -> INFERENCE -> evaluate/verdict``.

- **in**  -- a ``ModelVersion`` id and a frame of new rows
- **out** -- ``(predictions, Measurements)``: per-row predictions in raw mJ, the applied scaler
  and cell routing, and the count of rows that could not be routed

**NO OPTIMIZER. NO ``fit``. NO ``update``. NO ``partial_fit``.** This package must not import
``torch.optim`` at all. That is the whole of "static means static" expressed as a file boundary:
the pipeline must not continually update the model, train incrementally during inference, add
inference data to the training set, adapt online, refit on drift, or retrain because new data
arrived. A new dataset requires an explicit training run.

Prediction runs under ``torch.no_grad()`` in ``eval()`` mode, on a model loaded from an immutable
artifact.

What will live here
-------------------
``predict.py``  load the version, apply the frozen scalers, route each row to its cell's head,
                invert the target scaling, return raw mJ
``routing.py``  map an incoming row's ``(mode, line, machine)`` to a head; **a row whose cell has
                no head is REPORTED, never silently routed to the nearest one**

⚠ Mode is CONDITIONING, never an output (CLAUDE.md invariant 7). Inference predicts intensity.

⚠ The frozen scaler is used as-is. Refitting a scaler on the inference rows is online adaptation
wearing a different hat, and it would leak the inference distribution into the prediction.

Interface: ``Predictor`` in :mod:`xfel.core.contracts`.
"""

from __future__ import annotations

__all__: list[str] = []
