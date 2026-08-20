"""The fitted affine transform, ``z = (x - offset) / scale``.

numpy, not BoTorch/sklearn, so curation stays torch-free; the affine params are a frozen
:class:`Scaler` a later stage can persist. ``kind="scale"`` is the gamma path -- see invariant 6:
``model.distribution=gamma`` means scale-only target handling, which changes the fit, not just
the units.

Split out of ``preprocessing.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

__all__ = ["ScaleKind", "Scaler", "fit_scaler", "apply_scaler", "invert_scaler"]

ScaleKind = Literal["minmax", "standard", "scale"]


# --- Scaling (numpy affine; no torch/sklearn) --------------------------------
@dataclass(frozen=True)
class Scaler:
    """A fitted per-column affine transform, ``z = (x - offset) / scale``.

    ``kind`` is ``"minmax"`` (offset=min, scale=max-min) or ``"standard"`` (offset=mean, scale=std);
    ``columns`` pins the order the arrays index. Frozen so it is safe to persist and share.
    """

    columns: tuple[str, ...]
    offset: np.ndarray
    scale: np.ndarray
    kind: ScaleKind

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with :attr:`columns` scaled."""
        return apply_scaler(df, self)

    def inverse(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with :attr:`columns` mapped back to raw units."""
        return invert_scaler(df, self)


def fit_scaler(
    train_df: pd.DataFrame,
    columns: list[str],
    kind: ScaleKind = "minmax",
    *,
    scale_percentile: float = 100.0,
) -> Scaler:
    """Fit a :class:`Scaler` on ``train_df[columns]`` (train statistics only).

    Zero ``scale`` (constant column) is replaced by 1.0 to avoid dividing by zero. ``scale_percentile``
    (only for ``kind="scale"``) sets the divisor to that percentile of the block: ``100`` = max
    (legacy), a pinned high percentile (e.g. ``99``) is robust to a single extreme shot.
    """
    block = train_df.loc[:, columns].to_numpy(dtype=np.float64)
    if kind == "minmax":
        offset = np.nanmin(block, axis=0)
        scale = np.nanmax(block, axis=0) - offset
    elif kind == "scale":
        # Scale-only (offset 0): z = x / divisor. Keeps a non-negative target anchored at 0 so the
        # gamma support (0, inf) is preserved -- min-max's affine SHIFT would break the family. The
        # divisor is the ``scale_percentile`` of the block (100 = max), pinned high (p99) for
        # conditioning; the gamma likelihood is scale-invariant so the fit is unchanged.
        offset = np.zeros(block.shape[1], dtype=np.float64)
        scale = np.nanpercentile(block, scale_percentile, axis=0)
    else:  # standard
        offset = np.nanmean(block, axis=0)
        scale = np.nanstd(block, axis=0)
    scale = np.where(scale == 0.0, 1.0, scale)
    return Scaler(columns=tuple(columns), offset=offset, scale=scale, kind=kind)


def apply_scaler(df: pd.DataFrame, scaler: Scaler) -> pd.DataFrame:
    """Apply ``scaler`` to a copy of ``df`` -- ``(x - offset) / scale`` per column."""
    out = df.copy()
    cols = list(scaler.columns)
    scaled = (df.loc[:, cols].to_numpy(dtype=np.float64) - scaler.offset) / scaler.scale
    # Whole-frame assign: a `.loc` write into float32 columns raises a per-column FutureWarning.
    out[cols] = pd.DataFrame(scaled, columns=cols, index=df.index)
    return out


def invert_scaler(df: pd.DataFrame, scaler: Scaler) -> pd.DataFrame:
    """Inverse of :func:`apply_scaler`: map scaled columns back to raw units."""
    out = df.copy()
    cols = list(scaler.columns)
    out.loc[:, cols] = df.loc[:, cols].to_numpy(dtype=np.float64) * scaler.scale + scaler.offset
    return out
