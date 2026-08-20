"""Detect lasing (tapered) undulator groups from a wide K matrix.

XLEAP is a "hockey stick": a run of >= ``min_group`` undulators whose K climbs by at
least ``rho * rho_scale`` per step. Morphological opening keeps only long-enough runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, binary_erosion

__all__ = ["DetectionParams", "lasing_mask", "lasing_kvals", "first_group"]


@dataclass(frozen=True)
class DetectionParams:
    """Thresholds for the hockey-stick search."""

    # rho = FEL Pierce parameter; a real taper steps K by several rho per undulator.

    rho: float = 1.0e-3
    rho_scale: float = 4.0
    min_group: int = 4

    @property
    def dk_threshold(self) -> float:
        """Minimum per-undulator K increase counted as tapered."""
        return self.rho * self.rho_scale


def _keep_long_runs(row: NDArray[np.bool_], min_len: int) -> NDArray[np.bool_]:
    """Morphological opening: keep only True runs of length >= ``min_len``."""
    structure = np.ones(min_len, dtype=bool)
    return binary_dilation(binary_erosion(row, structure=structure), structure=structure)


def lasing_mask(kvals: pd.DataFrame, params: DetectionParams = DetectionParams()) -> pd.DataFrame:
    """Boolean frame (time x undulator): True where an undulator is lasing.

    ``kvals`` columns run upstream -> downstream. The mask includes the base undulator
    before the first big step: ``dK[i]`` is the rise from ``i-1`` to ``i``, so the group
    owns one more undulator on its upstream edge.
    """
    steps = kvals.diff(axis=1)  # dK[i] = K[i] - K[i-1] along undulators
    big_step = (steps >= params.dk_threshold).fillna(False)

    dk_runs = big_step.apply(
        lambda row: _keep_long_runs(row.to_numpy(dtype=bool), params.min_group),
        axis=1,
        result_type="expand",
    )
    dk_runs.index, dk_runs.columns = kvals.index, kvals.columns

    left_edges = dk_runs & ~dk_runs.shift(1, axis=1, fill_value=False)
    return dk_runs | left_edges.shift(-1, axis=1, fill_value=False)


def lasing_kvals(kvals: pd.DataFrame, params: DetectionParams = DetectionParams()) -> pd.DataFrame:
    """``kvals`` with non-lasing entries blanked to NaN."""
    return kvals.where(lasing_mask(kvals, params))


def first_group(row: pd.Series) -> pd.Series:
    """Most-upstream contiguous run of non-NaN K in one masked time row.

    Returns an empty Series (preserving dtype) when nothing is lasing.
    """
    present = row.notna()
    if not present.any():
        return row.iloc[:0]
    group_id = present.ne(present.shift(fill_value=False)).cumsum()
    first_id = group_id[present].iloc[0]
    return row[present & (group_id == first_id)]
