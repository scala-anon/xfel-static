"""Model pillar -- the multi-task FEL surrogate, its loaders, and builder.

Behind the ``[model]`` extra: importing this pillar pulls torch, so keep it out of
the stdlib-only core. The training *loop* lives in the ``train`` pillar (``train.trainer``),
not here -- this pillar owns the architecture, not the optimization.
"""

from __future__ import annotations

from .builder import FelModelBuilder
from .dataset import FELDataset, create_dataloaders
from .net import MultiTaskFELNet

__all__ = [
    "MultiTaskFELNet",
    "FelModelBuilder",
    "FELDataset",
    "create_dataloaders",
]
