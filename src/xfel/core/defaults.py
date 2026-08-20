"""Default hyperparameters shared between the config schema and the pillars that consume them.

Kept in a small stdlib-only ``core`` module -- the same pattern as :mod:`xfel.core.beamlines`
and :mod:`xfel.core.modes` -- so that ``xfel.core.config.schema`` AND the consuming pillar
(the model net, the labeler) each import the constant independently. This avoids a consumer
having to import the pydantic-backed config module just to read a default, and keeps ownership
of each default in one neutral place. Stdlib-only.
"""

from __future__ import annotations

from typing import Final

__all__ = ["DEFAULT_TRUNK_DIMS", "DEFAULT_HEAD_DIMS", "DEFAULT_DELIVERY_FLOOR"]

# Surrogate architecture: shared-trunk widths + per-head widths.
DEFAULT_TRUNK_DIMS: Final[list[int]] = [512, 256, 128]
DEFAULT_HEAD_DIMS: Final[list[int]] = [64, 16, 16]

# FEE target (mJ) above which a row counts as lasing -- the delivery gate threshold.
DEFAULT_DELIVERY_FLOOR: Final[float] = 0.05
