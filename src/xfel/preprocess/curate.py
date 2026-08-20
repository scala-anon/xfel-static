"""Which columns become features: low-variability detection and the final selection.

This module decides ``input_cols`` -- and therefore ``input_dim`` and the order the model's input
array is indexed by. Its output is a DECISION, not a number, which is why it is pinned in
``tests/contracts/`` rather than in the numeric golden.

Split out of ``preprocessing.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd

from xfel.core.config.schema import DataConfig

__all__ = ["detect_low_variability_pvs", "select_features"]

logger = logging.getLogger(__name__)


# --- Low-variability detection -----------------------------------------------
def detect_low_variability_pvs(
    df: pd.DataFrame,
    input_cols: list[str],
    percentile_threshold: float = 0.01,
    absolute_threshold: float = 1e-6,
) -> dict[str, Any]:
    """Flag near-constant columns: full range (P99-P1) below ``absolute_threshold``, or
    relative IQR (P75-P25)/(P99-P1) below ``percentile_threshold``.

    Columns with fewer than 10 non-NaN samples are skipped.

    Returns ``{"low_variability", "reasons", "kinds"}``. ``kinds`` maps each flagged column to
    ``"constant"`` or ``"relative_iqr"`` -- the two rules mean very different things and only the
    machine-readable split lets a caller retain one without string-parsing the reason text. A
    ``"constant"`` column carries no information anywhere; a ``"relative_iqr"`` column has a WIDE
    range and sits still inside each operating configuration, which is the signature of machine
    state rather than of an absent signal.
    """
    low_var: list[str] = []
    reasons: dict[str, str] = {}
    kinds: dict[str, str] = {}

    for col in input_cols:
        if col not in df.columns:
            continue
        data = df[col].dropna()
        if len(data) < 10:
            continue

        p1, p25, p75, p99 = data.quantile([0.01, 0.25, 0.75, 0.99])
        full_range = p99 - p1
        if full_range < absolute_threshold:
            low_var.append(col)
            reasons[col] = f"constant (range={full_range:.2e} < {absolute_threshold:.2e})"
            kinds[col] = "constant"
            continue

        relative_iqr = (p75 - p25) / full_range
        if relative_iqr < percentile_threshold:
            low_var.append(col)
            reasons[col] = (
                f"low-variability (IQR/range={relative_iqr:.4f} < {percentile_threshold})"
            )
            kinds[col] = "relative_iqr"

    logger.info("detected %d low-variability columns", len(low_var))
    return {"low_variability": low_var, "reasons": reasons, "kinds": kinds}


# --- Feature selection -------------------------------------------------------
def select_features(
    df: pd.DataFrame,
    candidate_inputs: list[str],
    output_cols: list[str],
    config: DataConfig,
    *,
    extra_exempt: Sequence[str] = (),
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Resolve final ``(input_cols, output_cols, curation_report)``: candidates present in ``df``,
    minus low-variability and output columns.

    Raises if an output column is missing -- it is the target, so absence is fatal.

    ``curation_report`` carries the dropped-column list and the per-column reason the detector
    already computes. It used to be discarded here; it is surfaced because low-variability
    curation is run over the union of cells, so a PV that only moves during XLEAP (~8% of rows)
    has a near-zero relative IQR and is silently dropped -- which would undercut the
    mode-conditioning thesis. Persist it from any job that runs prep on the corpus.

    RETENTION (2026-08-11, all default-off so the historical column set is byte-identical):
    ``config.retain_configuration_features`` keeps columns flagged ONLY by the relative-IQR rule --
    piecewise-constant machine state, which is what the configuration-retention experiment is about
    -- while genuinely constant columns still drop. ``config.curation_exempt`` names exact columns
    to keep regardless of either rule. ``extra_exempt`` is the caller's internal channel for a
    DERIVED column (the machine indicator) that is near-constant by construction and would otherwise
    be deleted by the very rule under test.

    ⚠ A retained column is retained, never *created*: exemption cannot rescue a column that is not
    in ``df``, and an output column is still excluded from the inputs.
    """
    missing_out = [c for c in output_cols if c not in df.columns]
    if missing_out:
        raise ValueError(f"Output columns not found in data: {missing_out}")

    available = [c for c in candidate_inputs if c in df.columns]
    detected = detect_low_variability_pvs(
        df,
        available,
        percentile_threshold=config.low_variance_percentile_threshold,
        absolute_threshold=config.low_variance_absolute_threshold,
    )
    low_var = detected["low_variability"]
    kinds = detected.get("kinds", {})

    exempt = {*config.curation_exempt, *extra_exempt}
    retained = [
        c
        for c in low_var
        if c in exempt or (config.retain_configuration_features and kinds.get(c) == "relative_iqr")
    ]
    retained_set = set(retained)
    dropped = [c for c in low_var if c not in retained_set]

    output_set = set(output_cols)
    dropped_set = set(dropped)
    # Candidate order is preserved, so a retained column keeps its original position rather than
    # being appended -- the feature vector stays a permutation-stable superset of the historical one.
    input_cols = [c for c in available if c not in dropped_set and c not in output_set]
    logger.info(
        "selected %d input features (%d low-variability removed, %d retained)",
        len(input_cols),
        len(dropped),
        len(retained),
    )
    curation_report: dict[str, Any] = {
        "n_candidates": len(candidate_inputs),
        "n_available": len(available),
        "n_selected": len(input_cols),
        "dropped_low_variability": list(dropped),
        "drop_reasons": {c: r for c, r in detected.get("reasons", {}).items() if c in dropped_set},
        # Retention is recorded even when empty: "no column was rescued" is itself the statement
        # that this run used the historical feature set, and a reader should not have to infer it.
        "retained_low_variability": list(retained),
        "retention_reasons": {c: detected.get("reasons", {}).get(c, "") for c in retained},
        "retention_policy": {
            "retain_configuration_features": bool(config.retain_configuration_features),
            "curation_exempt": list(config.curation_exempt),
            "extra_exempt": list(extra_exempt),
        },
    }
    return input_cols, output_cols, curation_report
