"""Pass / fail against a criterion stated BEFORE the run. **NOT IMPLEMENTED -- seam only.**

Position: ``evaluate -> VERDICT -> report``. The last stage of
``STATIC DATASET -> TRAIN -> EVALUATE -> FREEZE MODEL -> INFERENCE -> VERDICT``.

- **in**  -- a metrics dict, the criterion, n, and the slice the metrics were computed over
- **out** -- ``(Verdict, Measurements)``: ``PASS`` / ``FAIL`` / ``INCONCLUSIVE``, the threshold,
  the observed value, and the margin

Why the criterion is an input, not a constant. A threshold chosen after seeing the number is not a
test. The criterion arrives from the recipe, so it is in the config diff, and a run that moves it
is visible as a config change rather than as a better result.

``INCONCLUSIVE`` is a first-class outcome, not a failure to decide -- n too small, the slice too
censored, or the baseline unavailable. Collapsing it into ``FAIL`` (or into ``PASS``) throws away
the only honest answer the data supports.

What will live here
-------------------
``criteria.py``  the criterion types: beats-baseline, below-threshold, within-tolerance
``rules.py``     the concrete rules, one per criterion
``verdict.py``   the ``Verdict`` record

⚠ A verdict must carry the units and the slice with it. An RMSE compared across min-max-scaled and
scale-only (gamma) runs is not a comparison -- see CLAUDE.md invariant 6 and the unit-mismatch trap.

⚠ A verdict over the whole holdout is scored partly against winsorized truth (``target_validity_cap``
censors 24.15% of sase / 8.88% of xleap, 0% in era 0). State the censoring or the verdict is not
interpretable.

Interface: ``VerdictRule`` in :mod:`xfel.core.contracts`.
"""

from __future__ import annotations

__all__: list[str] = []
