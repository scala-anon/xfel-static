"""Machine-CONFIGURATION features: the derived indicator, and whether a model could use it.

WHY THIS EXISTS. Feature curation drops 42 of 280 candidate PVs on the SXR v2 corpus and every one
goes by the RELATIVE-IQR rule (``IQR/range`` below threshold), not the constant rule: 37 quadrupoles,
2 accelerating structures, 2 correctors, and the beam-momentum PV. All show ``IQR/range ~= 0.0000``,
which is the signature of a quantity that is constant *within* a machine configuration and steps
*between* configurations. The corpus runs Cu -> SC -> Cu. So the standing suspicion is that curation
deletes the machine configuration state, and the models cannot see which machine they are on.

TWO THINGS ARE NEEDED TO TEST THAT, AND THIS MODULE HOLDS BOTH.

1. :func:`add_machine_indicator` -- ONE explicit configuration feature instead of 42 implicit ones.
   It is the fairer arm for two concrete reasons, both worth stating before any number exists:
     - **Range.** The holdout's copper momenta run 8-10 GeV while the training block's copper rows
       (2022, pre-upgrade) run 4-6.2 GeV. A tree cannot extrapolate past a split it never saw, so
       the RAW column is structurally unable to carry the configuration into the holdout. A binary
       flag is in-range by construction.
     - **Dilution.** 42 near-constant columns among 280 is 42 dimensions of nothing for an MLP and
       42 useless split candidates for a GBT. One flag costs one dimension.

2. :func:`window_constancy` -- the usability gate that must be read BEFORE any accuracy number.
   A rolling refit fits on a trailing window of 500 rows. If a configuration feature is constant
   inside essentially every such window, the refit **cannot use it even in principle**: a tree has
   no split to make and a standardized MLP input contributes a constant bias. A null on the rolling
   arms would then say nothing about information content. That is a different outcome from "these
   features carry no signal", and without this function the two are indistinguishable.

⛔ THE CONFOUND, STATED UP FRONT. A feature that steps only at configuration boundaries is also a
coarse CLOCK. If retention helps, this construction cannot tell "the model conditions on the machine
configuration" apart from "the model conditions on an era index". The honest reading of a positive
result is the former stated as identity, never as physics.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from xfel.preprocess.label.machine_check import SC_MAX_GEV, infer_machine

__all__ = [
    "CONFIG_INDICATOR_COL",
    "SC_MAX_GEV",
    "add_machine_indicator",
    "machine_indicator",
    "window_constancy",
]

# Namespaced so it cannot collide with an archiver PV name; the ``XFEL:`` prefix marks it derived.
CONFIG_INDICATOR_COL = "XFEL:CONFIG:IS_CU"


def machine_indicator(momentum_gev: np.ndarray, *, sc_max_gev: float = SC_MAX_GEV) -> np.ndarray:
    """``1.0`` where the beam is provably copper, ``0.0`` otherwise, ``NaN`` where momentum is missing.

    Delegates the Cu rule to :func:`xfel.preprocess.label.machine_check.infer_machine` so there is
    exactly one definition of "this cannot be the superconducting linac" in the codebase.

    ⚠ ``0.0`` MEANS "NOT PROVABLY COPPER", NOT "SC". The two machines overlap below ``sc_max_gev``
    (copper runs 3-12 GeV, SC up to ~4), so the rule is one-sided by design: it can prove Cu, never
    SC. Reading the zero class as "superconducting" overstates what the momentum can support.
    ``NaN`` (rather than 0.0) for missing momentum keeps that honesty -- an unmeasured row asserts
    nothing, and prep imputes it to the scaled mean like any other gap.
    """
    mom = np.asarray(momentum_gev, dtype=float)
    inferred = infer_machine(mom, sc_max_gev=sc_max_gev)
    out = np.where(inferred == "Cu", 1.0, 0.0)
    out[~np.isfinite(mom)] = np.nan
    return out


def add_machine_indicator(
    df: pd.DataFrame,
    *,
    momentum_pv: str,
    sc_max_gev: float = SC_MAX_GEV,
    column: str = CONFIG_INDICATOR_COL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Append :data:`CONFIG_INDICATOR_COL` to a copy of ``df``; returns ``(df, report)``.

    The report is a *population statement* -- how many rows fall in each class and how many could
    not be classified -- because an indicator that is 99.9% one value is uninformative regardless of
    what the metrics do, and that has to be visible rather than inferred from a null.

    A missing ``momentum_pv`` is reported, not raised: on a line whose momentum PV was never pulled
    the arm is simply unavailable, and failing the whole job for it would be worse than saying so.
    """
    out = df.copy()
    if momentum_pv not in df.columns:
        return out, {"error": f"{momentum_pv!r} not in frame", "added": False}

    mom = pd.to_numeric(df[momentum_pv], errors="coerce").to_numpy(dtype=float)
    values = machine_indicator(mom, sc_max_gev=sc_max_gev)
    out[column] = values

    n_known = int(np.isfinite(values).sum())
    n_cu = int(np.nansum(values))
    return out, {
        "added": True,
        "column": column,
        "momentum_pv": momentum_pv,
        "sc_max_gev": float(sc_max_gev),
        "n_rows": int(len(df)),
        "n_classified": n_known,
        "n_cu": n_cu,
        "n_not_provably_cu": n_known - n_cu,
        "frac_cu": (n_cu / n_known) if n_known else 0.0,
    }


def window_constancy(
    x: np.ndarray,
    *,
    window: int,
    refit_every: int,
    atol: float = 0.0,
) -> np.ndarray:
    """Per column, the fraction of rolling-refit training windows in which it does not vary.

    Mirrors the schedule of ``fit_rolling`` / ``blocked_level`` exactly -- blocks start at
    ``range(window, n, refit_every)`` and each sees ``x[t - window : t]`` -- so the answer is about
    the windows a refit actually consumed, not an arbitrary segmentation.

    **This is the gate, not a footnote.** A value near 1.0 means the rolling arms could not have used
    the column whatever the metrics say, so a null there is UNINFORMATIVE about information content.
    Only the fit-once arm, whose training block spans configurations, tests the hypothesis in that
    case. Reading a forced null as evidence against the hypothesis is the mistake this exists to stop.

    ``atol`` treats a peak-to-peak below it as constant (0.0 = exact). Returns NaN per column when
    the array is too short to contain a single window.
    """
    arr = np.atleast_2d(np.asarray(x, dtype=float))
    if arr.shape[0] == 1 and np.ndim(x) == 1:
        arr = arr.T
    if window <= 0 or refit_every <= 0:
        raise ValueError(f"window and refit_every must be positive; got {window}, {refit_every}")

    n_rows, n_cols = arr.shape
    if n_rows <= window:
        return np.full(n_cols, np.nan)

    starts = range(window, n_rows, refit_every)
    constant = np.zeros(n_cols, dtype=np.int64)
    n_blocks = 0
    for t in starts:
        block = arr[t - window : t]
        with np.errstate(invalid="ignore"):
            spread = np.nanmax(block, axis=0) - np.nanmin(block, axis=0)
        # An all-NaN column has NaN spread; it varies for no one, so it counts as constant.
        constant += (~(spread > atol)).astype(np.int64)
        n_blocks += 1
    return constant / float(n_blocks)
