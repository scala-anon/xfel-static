"""The preprocessing pipeline: filter -> exclude -> select -> clip -> cap.

The stages themselves live in one module each, cut on 2026-08-18 along the section seams this
file already carried. The split is by WHAT THE STAGE DOES TO A ROW, because that is the
distinction the pipeline is most often misread on:

- :mod:`xfel.preprocess.filters`  -- REMOVES rows (the complete removal surface)
- :mod:`xfel.preprocess.clipping` -- REPAIRS values in place, and counts what moved
- :mod:`xfel.preprocess.curate`   -- decides WHICH COLUMNS become features
- :mod:`xfel.preprocess.scaling`  -- the fitted affine transform
- :mod:`xfel.preprocess.blocks`   -- the train fit block (CLAUDE.md invariant 2)

Every name is re-exported here, so ``from xfel.preprocess.preprocessing import ...`` is unchanged.

Scaling is numpy (not BoTorch/sklearn) so curation stays torch-free; the affine params are a
frozen :class:`Scaler` a later stage can persist.
The split is deliberately elsewhere (:mod:`xfel.preprocess.split`): random splitting leaks
autocorrelated snapshots.
provenance: adapted from lume-continual-learning/src/lcl/data/preprocessing.py.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from xfel.core.config.schema import DataConfig
from xfel.preprocess.blocks import train_fit_block
from xfel.preprocess.clipping import apply_validity_cap, clip_outliers_iqr
from xfel.preprocess.curate import detect_low_variability_pvs, select_features
from xfel.preprocess.filters import apply_exclusion_windows, dataset_filter
from xfel.preprocess.scaling import (
    ScaleKind,
    Scaler,
    apply_scaler,
    fit_scaler,
    invert_scaler,
)

__all__ = [
    "ScaleKind",
    "Scaler",
    "dataset_filter",
    "apply_exclusion_windows",
    "detect_low_variability_pvs",
    "apply_validity_cap",
    "clip_outliers_iqr",
    "select_features",
    "fit_scaler",
    "apply_scaler",
    "invert_scaler",
    "preprocess_pipeline",
    "train_fit_block",
]

logger = logging.getLogger(__name__)


# --- Filtering pipeline (no split; split is xfel.preprocess.split) ---------------
def preprocess_pipeline(
    df: pd.DataFrame,
    candidate_inputs: list[str],
    output_cols: list[str],
    config: DataConfig,
    group_col: str | None = None,
) -> dict[str, Any]:
    """Filter -> exclusion windows -> feature selection -> outlier clip; returns the cleaned frame.

    Scaling and the split run downstream so scalers are fit on train only. Returns
    ``{"df", "input_cols", "output_cols", "outlier_report", "curation_report",
    "validity_cap_report"}``.

    ``config.clip_targets`` (default True) and ``config.target_validity_cap`` (default None)
    reproduce the historical behaviour exactly, including the target winsorization documented on
    ``DataConfig``. Set ``clip_targets=False`` plus a fixed ``target_validity_cap`` to score against
    uncensored truth. ``config.fit_selection_on_train`` (default False = historical combined fit)
    restricts the feature-selection statistics to the pre-holdout block (U1), and
    ``config.fit_fences_on_train`` (default False) does the same for the Tukey fences (U2).

    ``config.add_machine_indicator`` (default False) appends the derived Cu / not-provably-Cu flag
    as an extra candidate input and exempts it from curation. That exemption is not a convenience:
    the flag is near-constant by construction, so the relative-IQR rule -- the very rule under test
    -- would delete it before any model saw it. Its population report rides in
    ``curation_report["indicator_report"]``.
    """
    df = dataset_filter(df, config.filter_bounds)
    df = apply_exclusion_windows(df, config.exclusion_windows, tz=config.timezone)
    indicator_report: dict[str, Any] = {}
    extra_exempt: list[str] = []
    if config.add_machine_indicator:
        from xfel.preprocess.configuration import CONFIG_INDICATOR_COL, add_machine_indicator

        df, indicator_report = add_machine_indicator(df, momentum_pv=config.machine_indicator_pv)
        if indicator_report.get("added"):
            candidate_inputs = [*candidate_inputs, CONFIG_INDICATOR_COL]
            extra_exempt.append(CONFIG_INDICATOR_COL)
        else:
            logger.warning("machine indicator NOT added: %s", indicator_report.get("error"))
    # U1: with fit_selection_on_train, the low-variability statistics see only the pre-holdout
    # block, so which columns exist can no longer be informed by held-out data. The selected
    # columns still apply to the whole frame.
    selection_df = train_fit_block(df, config, group_col) if config.fit_selection_on_train else df
    input_cols, output_cols, curation_report = select_features(
        selection_df, candidate_inputs, output_cols, config, extra_exempt=extra_exempt
    )
    curation_report["indicator_report"] = indicator_report
    curation_report["selection_fit_on"] = "train" if config.fit_selection_on_train else "combined"
    curation_report["n_selection_fit_rows"] = int(len(selection_df))

    # ⚠⚠ THE TUKEY FENCE WOULD UNDO THE RETENTION, SILENTLY. A retained configuration column is
    # piecewise-constant by definition, so its IQR is ~0 and the fence [Q25 - 3*IQR, Q75 + 3*IQR]
    # collapses onto the modal value -- clipping every row from the OTHER machine configuration back
    # onto the dominant one. The column would survive curation, arrive at the model, and carry no
    # configuration information at all, which is the one failure mode that would make this experiment
    # answer the wrong question while looking healthy. Retained columns are therefore exempt from the
    # clip as well as from the drop. This is not a second knob: a column is either kept as machine
    # state or it is not, and "kept but flattened" is never the intended meaning.
    retained_cols = {
        *curation_report.get("retained_low_variability", []),
        *extra_exempt,
    }
    clip_inputs = [c for c in input_cols if c not in retained_cols]
    curation_report["clip_exempt"] = sorted(retained_cols & set(input_cols))
    clip_cols = [*clip_inputs, *output_cols] if config.clip_targets else [*clip_inputs]
    # U2: with fit_fences_on_train, the Tukey fences are computed on the pre-holdout block only
    # and applied frame-wide (still clip-not-drop -- no new censoring mechanism).
    fences_fit_df = train_fit_block(df, config, group_col) if config.fit_fences_on_train else None
    df, outlier_report = clip_outliers_iqr(
        df, clip_cols, iqr_multiplier=config.outlier_iqr_multiplier, fit_df=fences_fit_df
    )
    curation_report["fences_fit_on"] = "train" if config.fit_fences_on_train else "combined"
    validity_cap_report: dict[str, Any] = {}
    if config.target_validity_cap is not None:
        df, validity_cap_report = apply_validity_cap(
            df, list(output_cols), config.target_validity_cap
        )
    return {
        "df": df,
        "input_cols": input_cols,
        "output_cols": output_cols,
        "outlier_report": outlier_report,
        "curation_report": curation_report,
        "validity_cap_report": validity_cap_report,
    }
