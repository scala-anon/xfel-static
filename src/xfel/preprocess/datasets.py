"""Assemble a per-cell training set: cell filter -> preprocess -> leakage-safe time split.

The mode tag is produced upstream (calendar + delivered-mode fusion); here it is a column.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config.schema import DataConfig
from xfel.core.modes import MODE_COL
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.impute import impute_scaled_feature_nan
from xfel.preprocess.preprocessing import apply_scaler, fit_scaler, preprocess_pipeline
from xfel.preprocess.split import TimeBasedSplit

__all__ = ["select_cell_rows", "build_cell_frame", "build_cell_dataset", "build_cell_datasets"]


def select_cell_rows(labeled_df: pd.DataFrame, cell: Cell, mode_col: str) -> pd.DataFrame:
    """Return rows of ``labeled_df`` matching ``cell`` (line/machine narrowed only when present)."""
    if mode_col not in labeled_df.columns:
        raise KeyError(f"mode column {mode_col!r} not in labeled_df")

    mask = labeled_df[mode_col] == cell.mode
    if "line" in labeled_df.columns:
        mask &= labeled_df["line"] == cell.line
    if "machine" in labeled_df.columns:
        mask &= labeled_df["machine"] == cell.machine
    return labeled_df.loc[mask]


def build_cell_frame(
    labeled_df: pd.DataFrame,
    cell: Cell,
    cfg: DataConfig,
    *,
    mode_col: str = MODE_COL,
) -> tuple[pd.DataFrame, list[str]]:
    """Select + preprocess one cell's rows into a clean, unsplit, unscaled ``(df, input_cols)``.

    Left unsplit/unscaled so a caller can apply either a single holdout or a k-fold and
    fit the scaler per fold.
    """
    subset = select_cell_rows(labeled_df, cell, mode_col)
    if subset.empty:
        raise ValueError(f"no rows for cell {cell.key!r} (mode_col={mode_col!r})")

    result = preprocess_pipeline(
        subset,
        candidate_inputs=feature_list(cell.line),
        output_cols=[target_for(cell.line)],
        config=cfg,
    )
    input_cols = result["input_cols"]
    keep_cols = [*input_cols, *result["output_cols"]]
    return result["df"][keep_cols], input_cols


def build_cell_dataset(
    labeled_df: pd.DataFrame,
    cell: Cell,
    cfg: DataConfig,
    *,
    mode_col: str = MODE_COL,
    impute_report: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a leakage-safe ``(train, test)`` for one cell: inputs standard-scaled, target raw mJ.

    Target left raw so metrics stay interpretable and the model's Softplus predicts energy directly.

    This is the SINGLE-cell retrain-baseline assembly and is deliberately NOT the same pipeline
    as :func:`xfel.preprocess.prepare.prepare_cells` (the multi-cell CL/ablation phase): that one
    union-curates across cells, fits ONE shared scaler, and MIN-MAX scales the target (its Softplus
    heads need a [0,1] range with O(1) gradients). Here a per-cell standard scaler on a raw-mJ
    target is correct for the single-cell baseline. They share the underlying primitives
    (:func:`select_cell_rows`, ``preprocess_pipeline``, ``fit_scaler``/``apply_scaler``,
    ``TimeBasedSplit``); the scaling *strategy* is the intended difference, not drift.

    Residual feature NaN is mean-imputed AFTER scaling, exactly as ``prepare_cells`` does -- see
    :mod:`xfel.preprocess.impute`. Pass ``impute_report`` (a dict) to receive the population
    statement of what was filled; a run that imputes and does not say so is unreadable.
    """
    train_s, _val_s, test_s = build_cell_datasets(
        labeled_df, cell, cfg, mode_col=mode_col, impute_report=impute_report
    )
    return train_s, test_s


def build_cell_datasets(
    labeled_df: pd.DataFrame,
    cell: Cell,
    cfg: DataConfig,
    *,
    mode_col: str = MODE_COL,
    impute_report: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    """Build ``(train, validation, test)`` for one cell. ``validation`` is ``None`` when
    ``cfg.val_fraction == 0`` (the historical two-way split).

    ⚠ **Why three blocks.** With only train/test, choosing the epoch count -- or any
    hyperparameter -- off the test curve is selection on the test set, and the number you then
    report is optimistically biased. Validation is the block you are allowed to look at
    repeatedly; test is the one you touch once.

    The cuts are chronological and nested, so the three blocks are ordered in time::

        |------------------ train ------------------|--- val ---|------ test ------|

    ``test`` is taken first at ``test_fraction`` of the whole cell, then ``validation`` at
    ``val_fraction`` of what remains. Both cuts use ``split_embargo``, so no near-duplicate
    neighbour straddles either boundary -- a 1 Hz corpus is heavily autocorrelated and an
    unembargoed cut leaks across it.

    ⚠ **The scaler is fit on train-proper only** -- not on train+validation. Otherwise validation
    statistics reach the transform, and the block used to pick the epoch count is no longer clean.
    Residual feature NaN is then mean-imputed per block (:mod:`xfel.preprocess.impute`); 0.0 in
    scaled space is the train mean, so the fill carries no validation or test information either.
    """
    clean, input_cols = build_cell_frame(labeled_df, cell, cfg, mode_col=mode_col)

    splitter = TimeBasedSplit(test_fraction=cfg.test_fraction, embargo=cfg.split_embargo)
    fit_df, test_df = splitter.split(clean, time_col=None)

    val_df: pd.DataFrame | None = None
    train_df = fit_df
    if cfg.val_fraction > 0.0:
        val_splitter = TimeBasedSplit(test_fraction=cfg.val_fraction, embargo=cfg.split_embargo)
        train_df, val_df = val_splitter.split(fit_df, time_col=None)

    # Fit on train-proper only -- neither validation nor test statistics may reach the scaler.
    scaler = fit_scaler(train_df, columns=input_cols, kind="standard")

    # The v2 puller leaves genuine NaN where a PV was unarchived (CALC038 is dark in 2022-03).
    # FELDataset rejects non-finite inputs, so without this `xfel train` cannot build a loader on
    # the v2 corpus at all. 0.0 in scaled space IS the train mean (standard scaler, fit on train).
    blocks: dict[str, pd.DataFrame] = {"train": train_df, "test": test_df}
    if val_df is not None:
        blocks["validation"] = val_df

    scaled: dict[str, pd.DataFrame] = {}
    reports: dict[str, Any] = {}
    for name, block in blocks.items():
        block_s, report = impute_scaled_feature_nan(apply_scaler(block, scaler), input_cols)
        scaled[name] = block_s
        reports[name] = report

    if impute_report is not None:
        impute_report.update(reports)
        impute_report["n_imputed"] = sum(r["n_imputed"] for r in reports.values())

    return scaled["train"], scaled.get("validation"), scaled["test"]
