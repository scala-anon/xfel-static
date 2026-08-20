"""xfel -- mode-aware FEL/XLEAP surrogate pipeline.

No re-exports: importing ``xfel`` must not drag in numpy/pandas/torch/meme.
Import the stage you need; the scientific stack loads lazily, per stage.
"""

from __future__ import annotations

__version__ = "0.1.0"
