"""``Measurements`` -- what a stage hands back alongside its payload.

Stdlib-only on purpose: every stage constructs one of these, including the light ones
(``config`` / ``census`` / ``label``) that must import without numpy or pandas. The array-valued
fields are typed ``Any`` rather than ``np.ndarray`` for exactly that reason; the ``RunRecorder``
that serialises them is where the heavy dependency belongs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = ["Measurements"]


@dataclass(frozen=True)
class Measurements:
    """Everything one stage measured, separated by how it must be persisted.

    The split is by DESTINATION, not by topic, because the destinations have different
    fidelity guarantees:

    ``scalars``    JSON. Single values -- counts, rates, a final RMSE. Cheap, diffable.
    ``series``     Parquet, one column each. Per-epoch losses, per-row residuals: the values a
                   scalar summarises. These are the ones that get dropped when nobody is looking,
                   which is why they are a first-class field rather than an optional extra.
    ``tables``     Parquet, whole frames. Per-row predictions, per-column curation reports.
    ``provenance`` JSON. n, slice, units, config hash, git sha, the artifact this derives from.
                   CLAUDE.md invariant 8: every claim has provenance.
    ``notes``      Free text a reader needs -- a skipped cell, a cap that bound, an imputation.
                   Notes are for the reader; they are never a substitute for a value.

    ``stage`` names the producer so the recorder can lay out one directory per stage without
    the caller passing the name twice.

    ⚠ A stage does NOT write files. It fills one of these and returns it. See
    :class:`xfel.core.contracts.RunRecorder`.
    """

    stage: str
    scalars: Mapping[str, object] = field(default_factory=dict)
    series: Mapping[str, object] = field(default_factory=dict)
    tables: Mapping[str, object] = field(default_factory=dict)
    provenance: Mapping[str, object] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
