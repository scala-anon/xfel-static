"""Canonical operating-mode vocabulary -- the single source of truth for mode *names*.

Every pillar that spells a mode string (``"sase"``, ``"xleap"``, ...) references the
constants here instead of re-typing the literal, so the spelling can't drift between the
labeler (:mod:`xfel.preprocess.label.keywords`/``fuse``/``mode_pv``) and the census
(:mod:`xfel.evaluate.census.common`/``fusion``). This module owns only the *names* and the
two collections that were previously duplicated verbatim; the per-module orderings that carry
extra semantics (e.g. keyword collapse priority) stay with their module but are built from
these constants.

Stdlib-only by design -- imported on the light path (census.common, label.keywords), so it
must never pull in numpy/pandas.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "SASE",
    "NOT_DELIVERING",
    "SETUP_TUNE",
    "MACHINE_DEV",
    "XLEAP",
    "SELF_SEED",
    "PHASE_SHIFT",
    "TWO_COLOR",
    "TWO_BUNCH",
    "HARMONIC",
    "FRESH_SLICE",
    "UNDEFINED",
    "ABSENT",
    "MODES",
    "PHYSICS_MODES",
    "MODE_COL",
]

# The frame/CSV column that carries a row's collapsed primary mode (the labeler writes it,
# the census exports it, the per-cell selection reads it). One name so producers/consumers
# can't drift.
MODE_COL: Final[str] = "primary_class"

# --- canonical mode names ------------------------------------------------------------------
SASE: Final[str] = "sase"  # the residual/complement mode (no positive flag)
NOT_DELIVERING: Final[str] = "not_delivering"
SETUP_TUNE: Final[str] = "setup_tune"
MACHINE_DEV: Final[str] = "machine_dev"
XLEAP: Final[str] = "xleap"
SELF_SEED: Final[str] = "self_seed"
PHASE_SHIFT: Final[str] = "phase_shift"
TWO_COLOR: Final[str] = "two_color"
TWO_BUNCH: Final[str] = "two_bunch"
HARMONIC: Final[str] = "harmonic"
FRESH_SLICE: Final[str] = "fresh_slice"

# Non-mode class values emitted by the mode-PV decoder (not schedulable modes).
UNDEFINED: Final[str] = "undefined"  # enum index 0 / no device match
ABSENT: Final[str] = "absent"  # neither mbbi nor device PVs present

# Census pivot order (most-common-first) -- the canonical mode set for tabulation.
MODES: Final[tuple[str, ...]] = (
    SASE,
    NOT_DELIVERING,
    SETUP_TUNE,
    MACHINE_DEV,
    XLEAP,
    SELF_SEED,
    PHASE_SHIFT,
    TWO_COLOR,
    TWO_BUNCH,
    HARMONIC,
    FRESH_SLICE,
)

# Physics modes (not the operational flags): >=2 overlapping -> ``ambiguous``.
PHYSICS_MODES: Final[frozenset[str]] = frozenset(
    {XLEAP, SELF_SEED, PHASE_SHIFT, TWO_COLOR, TWO_BUNCH, FRESH_SLICE, HARMONIC}
)
