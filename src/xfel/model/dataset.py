"""Torch dataset + loaders for the FEL surrogate.

provenance: LCLS_FEL_modeling/train_fel_model.py. Behavioural change: the split is
temporal, so the test loader must never shuffle (train-block shuffle is fine).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

__all__ = ["FELDataset", "create_dataloaders", "capped_loader"]


class FELDataset(Dataset):
    """Wrap a frame's ``input_cols``/``output_cols`` as float32 tensors."""

    def __init__(
        self, frame: pd.DataFrame, input_cols: Sequence[str], output_cols: Sequence[str]
    ) -> None:
        # copy=True: pandas 3.0 can return a read-only view, and torch.from_numpy
        # on a non-writable buffer warns (and is UB to write).
        self.features = frame.loc[:, list(input_cols)].to_numpy(dtype=np.float32, copy=True)
        self.outputs = frame.loc[:, list(output_cols)].to_numpy(dtype=np.float32, copy=True)
        # Fail loud on NaN/Inf at the tensor boundary: there is no row-level dropna between the
        # pickle and here, and one non-finite row silently poisons the MSE -> NaN grads -> NaN
        # weights (a whole run lost to a single bad cell). Name the offending columns so the fix
        # is obvious (usually a feature PV that went dark for part of the window).
        _in, _out = list(input_cols), list(output_cols)
        for name, block, cols in (("input", self.features, _in), ("output", self.outputs, _out)):
            bad = ~np.isfinite(block)
            if bad.any():
                bad_cols = [cols[j] for j in np.unique(np.nonzero(bad)[1])]
                raise ValueError(
                    f"FELDataset {name}s contain {int(bad.sum())} non-finite value(s) across "
                    f"{len(bad_cols)} column(s): {bad_cols[:10]}"
                    f"{'...' if len(bad_cols) > 10 else ''}. Drop or impute these rows upstream."
                )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.features[idx]), torch.from_numpy(self.outputs[idx])


def capped_loader(
    frame: pd.DataFrame,
    input_cols: Sequence[str],
    target: str,
    *,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """A single-target DataLoader over ``frame``, batch size capped to the frame length.

    The shared constructor for the continual / ablation per-window and eval loaders: wraps a
    :class:`FELDataset` on ``input_cols`` + ``[target]`` and caps the batch to ``len(frame)``
    (a window may be smaller than ``batch_size``). ``num_workers`` is left at the DataLoader
    default (0), matching the callers this replaces.
    """
    dataset = FELDataset(frame, input_cols, [target])
    bs = max(1, min(batch_size, len(frame)))
    return DataLoader(dataset, batch_size=bs, shuffle=shuffle)


def create_dataloaders(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    input_cols: Sequence[str],
    output_cols: Sequence[str],
    *,
    batch_size: int = 512,
    shuffle_train: bool = True,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """Build ``(train_loader, test_loader)``; test never shuffled (chronological split)."""
    train = FELDataset(train_df, input_cols, output_cols)
    test = FELDataset(test_df, input_cols, output_cols)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers),
        DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )
