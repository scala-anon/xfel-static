"""The shared data-preparation phase: labeled frame -> per-cell time-blocked holdouts.

One place for the pipeline both the continual and ablation stages build on: union-curate
across all cells (so the shared trunk sees identical input columns), fit ONE standard scaler
on the earliest ``(1 - test_fraction)`` of the union by time (no leakage), then a per-cell
``TimeBasedSplit``. The continual stage turns the per-cell holdouts into streaming windows;
the ablation stage uses them directly. Extracting it here means the curate->scale->split
narrative is written -- and audited for reproducibility -- exactly once.

Behind the ``[data]`` (pandas) + curate stack; imported only by the heavy stage drivers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.core.modes import MODE_COL
from xfel.preprocess.datasets import select_cell_rows
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.preprocessing import (
    Scaler,
    train_fit_block,
    apply_scaler,
    fit_scaler,
    preprocess_pipeline,
)
from xfel.preprocess.split import TimeBasedSplit

# ``MODE_COL`` is owned by :mod:`xfel.core.modes`; re-exported here for this pillar's callers.
__all__ = ["PreparedCells", "prepare_cells", "MODE_COL"]


def _floor_1sig(x: float) -> float:
    """Round ``x`` DOWN to one significant figure (a conservative tolerance <= the input)."""
    if not (x > 0.0):
        return 0.0
    import math

    mag = math.floor(math.log10(x))
    step = 10.0**mag
    return math.floor(x / step) * step


@dataclass(frozen=True)
class PreparedCells:
    """Per-cell time-blocked ``(train, test)`` holdouts over one shared scaler + feature set.

    ``per_cell_frames`` maps each *present* cell (non-empty, splittable) to its
    ``(train_df, test_df)`` over ``input_cols`` + the line's target. ``blind_cell`` is the
    synthetic ``all`` aggregate head the mode-blind / mode-as-feature arms route through.
    ``target_scaler`` is the min-max transform fit on the same pre-holdout block as the input
    scaler: the target rides through per-cell frames in **scaled** space so training sees O(1)
    gradients and a Softplus-valid ([0,1]) range; invert it to recover raw mJ for plots/reports.
    ``None`` means the target is unscaled (raw mJ) -- the legacy path. ``notes`` records every
    cell skipped along the way (empty / too-few-rows / split failure).

    ``curation_report`` and ``validity_cap_report`` are passed straight through from
    :func:`xfel.preprocess.preprocessing.preprocess_pipeline`. They were previously computed and
    discarded, which is how the target winsorization survived unnoticed: a job could not report
    what prep had removed. Any job running prep on the corpus should persist both.
    """

    per_cell_frames: dict[Cell, tuple[pd.DataFrame, pd.DataFrame]]
    input_cols: tuple[str, ...]
    blind_cell: Cell
    line: str
    target_scaler: Scaler | None = None
    notes: tuple[str, ...] = ()
    curation_report: dict[str, Any] = field(default_factory=dict)
    validity_cap_report: dict[str, Any] = field(default_factory=dict)


def prepare_cells(
    labeled_df: pd.DataFrame,
    cells: Sequence[Cell],
    cfg: FullConfig,
    *,
    mode_col: str = MODE_COL,
) -> PreparedCells:
    """Curate + scale + per-cell-split a labeled frame into :class:`PreparedCells`.

    All ``cells`` must share one line: the stages share a trunk, so the input feature set must
    be identical across cells. The scaler fits the earliest pre-holdout rows across the union
    of cells so the shared trunk sees consistent scaling with no leakage from the held-out tail.
    """
    lines = {c.line for c in cells}
    if len(lines) != 1:
        raise ValueError(
            f"mode-cell comparison needs a single line (shared trunk); got {sorted(lines)}"
        )
    line = next(iter(lines))
    target = target_for(line)
    notes: list[str] = []

    # Curate on the union of cells so every cell/arm uses identical input columns.
    subsets = {c: select_cell_rows(labeled_df, c, mode_col) for c in cells}
    present = {c: s for c, s in subsets.items() if not s.empty}
    for c in cells:
        if c not in present:
            notes.append(f"cell {c.key} has 0 labeled rows -- skipped")
    if not present:
        raise ValueError("no cell in the comparison has any labeled rows")

    combined = pd.concat(present.values()).sort_index()
    result = preprocess_pipeline(
        combined,
        candidate_inputs=feature_list(line),
        output_cols=[target],
        config=cfg.data,
        # Per-cell aware: the fit block must exclude EVERY cell's holdout, not just the union's
        # tail. Cells split at different times, so a sparse cell's holdout otherwise sits inside
        # the union block (on SXR that is all of xleap era 0).
        group_col=mode_col,
    )
    input_cols = list(result["input_cols"])
    if not input_cols:
        raise ValueError(f"no input features survived curation for line {line!r}")
    clean = result["df"]

    # Scalers fit on the earliest (1 - test_fraction) of the union by time (no leakage): a
    # standard scaler for inputs, and a MIN-MAX scaler for the target. Min-max (not standard)
    # because the head is Softplus (output >= 0): standardizing would send ~half the targets
    # negative, which Softplus cannot represent. Min-max to [0,1] keeps the target Softplus-valid
    # and gives O(1)-scale gradients (raw GDET Var ~ 1e-3 mJ^2 otherwise starves the update).
    # With cell_safe_fit_block the boundary is the EARLIEST cell's holdout start rather than the
    # union cut, so no cell's held-out rows reach the scalers either; off, this returns exactly the
    # union block the scalers have always fit on (byte-identical, golden-safe).
    clean = clean.sort_index()
    fit_block = train_fit_block(clean, cfg.data, mode_col)
    scaler = fit_scaler(fit_block, columns=input_cols, kind="standard")
    # Gamma mode needs a 0-anchored, gamma-closed target -> scale-only (z = y / divisor), divisor
    # pinned at the configured percentile (p99, robust to a single extreme shot). Point and quantile
    # modes keep min-max (Softplus-valid [0,1], golden byte-identical).
    is_gamma = cfg.model.distribution == "gamma"
    target_kind = "scale" if is_gamma else "minmax"
    target_scaler = fit_scaler(
        fit_block,
        columns=[target],
        kind=target_kind,
        scale_percentile=cfg.data.gamma_scale_percentile if is_gamma else 100.0,
    )
    if is_gamma:
        # Audit the divisor: physical constants (rmse_tol in mJ) are divisor-invariant, but if p99 and
        # the max diverge a lot the scaled-space grad-clip/EWC calibration may want a second look.
        block_t = fit_block[target].to_numpy(dtype=float)
        p99 = float(target_scaler.scale[0])
        mx = float(np.nanmax(block_t))
        med = float(np.nanmedian(block_t))
        ratio = mx / p99 if p99 > 0 else float("nan")
        # The registered point-tolerance was 0.02 in scale-only-MAX units; its physical re-declaration
        # is 0.02 * (train-block max in mJ), rounded DOWN to 1 sig fig (a unit conversion at strictness
        # <= the original, not a re-choice). Emit it so it can be read straight off and hardcoded.
        raw_tol = 0.02 * mx
        suggested = _floor_1sig(raw_tol)
        notes.append(
            f"gamma scale-only target divisor = p{cfg.data.gamma_scale_percentile:g} = {p99:.4g} mJ "
            f"(train max {mx:.4g} mJ; median {med:.4g} mJ; max/p99 = {ratio:.3g}; scaled-space "
            f"hyperparams OK if <~2). REGISTERED rmse_tol re-declared in mJ = floor_1sig(0.02*max) = "
            f"floor_1sig({raw_tol:.4g}) = {suggested:.4g} mJ (~{100 * suggested / med:.1f}% of median)"
        )
    clean = apply_scaler(clean, scaler)
    clean = apply_scaler(clean, target_scaler)

    # Mean-impute residual feature NaN. The coverage-honest v2 puller leaves genuine NaN where a
    # feature PV was unarchived for a span (e.g. SIOC:SYS0:ML00:CALC038 dark in 2022-03; the
    # beam-code-2 L1 cols across 2024-05..2026-05) rather than zero-filling like v1. FELDataset
    # rejects non-finite inputs, so fill to the scaled mean: inputs use a standard scaler whose
    # offset IS the train mean, so 0.0 is the mean -- a neutral, leakage-safe fill (scaler fit on
    # the train block only). The TARGET is never imputed here (its NaN rows are the not_delivering
    # class, already dropped by per-cell selection). No-op on the v1 zero-filled corpus (no NaN to
    # fill), so the golden RMSEs are unchanged.
    na = clean[input_cols].isna()
    n_bad = int(na.to_numpy().sum())
    if n_bad:
        per_col = na.sum()
        worst = per_col[per_col > 0].sort_values(ascending=False)
        notes.append(
            f"imputed {n_bad} non-finite feature cell(s) to the scaled mean across "
            f"{int((per_col > 0).sum())} column(s); worst: "
            f"{ {c: int(n) for c, n in worst.head(5).items()} }"
        )
        clean[input_cols] = clean[input_cols].fillna(0.0)

    splitter = TimeBasedSplit(test_fraction=cfg.data.test_fraction, embargo=cfg.data.split_embargo)
    keep = [*input_cols, target]
    per_cell_frames: dict[Cell, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cell in present:
        sub = select_cell_rows(clean, cell, mode_col).sort_index()[keep]
        if len(sub) < 2:
            notes.append(f"cell {cell.key}: <2 clean rows -- skipped")
            continue
        try:
            train_df, test_df = splitter.split(sub, time_col=None)
        except ValueError as exc:
            notes.append(f"cell {cell.key}: split failed ({exc}) -- skipped")
            continue
        per_cell_frames[cell] = (train_df, test_df)

    if not per_cell_frames:
        raise ValueError("no cell produced a train/test split (all cells too small)")

    blind_cell = Cell(mode="all", line=line, machine=cells[0].machine)
    return PreparedCells(
        per_cell_frames=per_cell_frames,
        input_cols=tuple(input_cols),
        blind_cell=blind_cell,
        line=line,
        target_scaler=target_scaler,
        notes=tuple(notes),
        curation_report=dict(result.get("curation_report", {})),
        validity_cap_report=dict(result.get("validity_cap_report", {})),
    )
