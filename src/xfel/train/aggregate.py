"""Seed-aggregation helpers shared by the continual and ablation result dataclasses.

The NaN-safe "mean +/- sample-std across seeds" reduction is the honest error bar both
stages report; it lives here so the two don't each re-implement it. Stdlib-only.
"""

from __future__ import annotations

import statistics

__all__ = ["seed_mean_std"]


def seed_mean_std(values: list[float]) -> tuple[float, float]:
    """Return ``(mean, sample_std)`` over ``values``, dropping NaNs.

    Mean is NaN when no finite values remain; std is NaN with fewer than two finite values
    (a single seed has no spread). Matches the per-property behavior the result dataclasses
    used before consolidation, bit-for-bit.
    """
    finite = [v for v in values if v == v]  # drop NaN (NaN != NaN)
    mean = statistics.fmean(finite) if finite else float("nan")
    std = statistics.stdev(finite) if len(finite) >= 2 else float("nan")
    return mean, std
