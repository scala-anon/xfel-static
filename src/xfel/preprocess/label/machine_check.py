"""Cross-check the MACHINE label against an independent physical observable.

WHY THIS EXISTS. ``DataConfig.pin_machine`` stamps every row with the corpus's nominal machine
(``SC`` on the SXR v2 recipe) so the calendar can supply mode only. That was justified on the belief
that the calendar's ``NC``/``SC`` prefixes were unreliable. On 2026-08-10 a human confirmed the
opposite for 2026, and the corpus itself confirms it twice over: final-beam momentum
(``BEND:DMPS:400:BACT``) shows the SXR corpus runs **Cu -> SC -> Cu**

    2022-02..05    median 4.0-6.2 GeV, 46-98% above 5 GeV   -> copper (pre-upgrade)
    2024-05..2025-12  median 3.50-3.80 GeV, 0% above 5 GeV  -> superconducting
    2026-05..06    median 8.0-10.0 GeV, 85-100% above 5 GeV -> copper (SC down for LCLS-II-HE)

while ``pin_machine`` labels all of it ``SC``. ~87,000 copper rows from 2022 sit inside the TRAINING
block, so this is not only a holdout problem.

⚠ THE POINT IS THE TEST CLASS, NOT THIS ONE COLUMN. 390 tests, a byte-identical golden and a clean
linter could not see it, because everything in the suite checks NUMERICS. Nothing checked whether a
LABEL agrees with the BEAM. This module is the smallest useful instance of that missing class: an
invariant that reads a label and an independent measurement and asks whether they can both be true.

DELIBERATELY CONSERVATIVE. The two machines overlap in momentum -- copper runs 3-12 GeV, the
superconducting linac up to ~4 GeV -- so a 3.8 GeV row is genuinely ambiguous and this module says
so. It flags ONLY rows that **cannot** be superconducting, i.e. above :data:`SC_MAX_GEV`. That
one-sidedness is the whole design: no false positives, so a violation is always real, and the
threshold never has to adjudicate the overlap band.

⛔ REPORTS, NEVER RELABELS. Deciding what the machine tag should be is a data-provenance judgement
for a human (it depends on the run calendar). This tells you the tag is wrong; it does not guess.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "SC_MAX_GEV",
    "UNKNOWN",
    "infer_machine",
    "machine_consistency",
    "assert_machine_consistent",
]

# A row above this cannot be the superconducting linac in this corpus's era: LCLS-II SC is a ~4 GeV
# machine (the LCLS-II-HE upgrade that raises it is precisely what took SC down in 2026). Below it
# the two machines overlap and :func:`infer_machine` returns UNKNOWN rather than guessing.
SC_MAX_GEV: float = 5.0
UNKNOWN = "unknown"


def infer_machine(momentum_gev: np.ndarray, *, sc_max_gev: float = SC_MAX_GEV) -> np.ndarray:
    """Per-row machine inferred from final-beam momentum: ``"Cu"`` or :data:`UNKNOWN`.

    One-sided by construction. Above ``sc_max_gev`` only the copper linac can produce the beam, so
    the row is ``"Cu"``. At or below it BOTH machines are possible, so the answer is
    :data:`UNKNOWN` -- never ``"SC"``. Non-finite momentum is :data:`UNKNOWN`.

    This asymmetry is what makes the check trustworthy: it can prove a tag wrong, never right.
    """
    mom = np.asarray(momentum_gev, dtype=float)
    out = np.full(mom.shape, UNKNOWN, dtype=object)
    out[np.isfinite(mom) & (mom > sc_max_gev)] = "Cu"
    return out


def machine_consistency(
    df: pd.DataFrame,
    *,
    momentum_pv: str,
    machine_col: str = "machine",
    sc_max_gev: float = SC_MAX_GEV,
    period: str | None = "M",
) -> dict[str, Any]:
    """Report rows whose ``machine_col`` tag is contradicted by measured momentum.

    A conflict is a row tagged ``SC`` whose momentum is above ``sc_max_gev`` -- physically
    impossible for that machine. ``period`` (a pandas offset alias, ``None`` to disable) adds a
    per-period breakdown so a violation can be located in time rather than only counted, which is
    what turns "the label is wrong" into "the label is wrong for these months".

    Returns ``{n_rows, n_checked, n_conflict, frac_conflict, by_period, sc_max_gev}``.
    """
    if momentum_pv not in df.columns:
        return {"error": f"{momentum_pv!r} not in frame", "n_conflict": 0, "frac_conflict": 0.0}
    if machine_col not in df.columns:
        return {"error": f"{machine_col!r} not in frame", "n_conflict": 0, "frac_conflict": 0.0}

    mom = pd.to_numeric(df[momentum_pv], errors="coerce").to_numpy(dtype=float)
    inferred = infer_machine(mom, sc_max_gev=sc_max_gev)
    tagged = df[machine_col].to_numpy()
    checked = np.isfinite(mom)
    conflict = checked & (inferred == "Cu") & (tagged == "SC")

    report: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_checked": int(checked.sum()),
        "n_conflict": int(conflict.sum()),
        "frac_conflict": float(conflict.sum() / checked.sum()) if checked.any() else 0.0,
        "sc_max_gev": float(sc_max_gev),
        "by_period": {},
    }
    if period is not None and isinstance(df.index, pd.DatetimeIndex) and len(df):
        # tz-aware indices warn on to_period; the label is what matters, not the zone.
        idx = df.index.tz_localize(None) if df.index.tz is not None else df.index
        keys = idx.to_period(period).astype(str)
        for key in sorted(set(keys)):
            sel = keys == key
            n_chk = int((sel & checked).sum())
            n_con = int((sel & conflict).sum())
            if n_chk:
                report["by_period"][key] = {
                    "n_checked": n_chk,
                    "n_conflict": n_con,
                    "frac_conflict": n_con / n_chk,
                }
    return report


def assert_machine_consistent(
    df: pd.DataFrame,
    *,
    momentum_pv: str,
    machine_col: str = "machine",
    sc_max_gev: float = SC_MAX_GEV,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Raise if more than ``tolerance`` of checkable rows carry a physically impossible machine tag.

    ``tolerance`` defaults to 0.0 because a single row at 10 GeV tagged ``SC`` is not a rounding
    artefact -- it is a mislabel. Raise the tolerance only with a recorded reason.

    The error names the worst periods, because "0.9% of rows conflict" is unactionable while
    "2022-02 is 62% conflicting" points straight at the provenance question.
    """
    report = machine_consistency(
        df, momentum_pv=momentum_pv, machine_col=machine_col, sc_max_gev=sc_max_gev
    )
    if report.get("error"):
        raise KeyError(report["error"])
    if report["frac_conflict"] > tolerance:
        worst = sorted(
            report["by_period"].items(), key=lambda kv: kv[1]["frac_conflict"], reverse=True
        )[:5]
        detail = ", ".join(f"{k} {100 * v['frac_conflict']:.1f}%" for k, v in worst)
        raise ValueError(
            f"machine tag contradicts measured momentum in {report['n_conflict']:,} of "
            f"{report['n_checked']:,} rows ({100 * report['frac_conflict']:.2f}%): tagged 'SC' "
            f"while {momentum_pv} exceeds {sc_max_gev} GeV, which the superconducting linac "
            f"cannot produce. Worst periods: {detail}. This is a provenance question (which "
            "machine actually served these rows) -- resolve it against the run calendar; do not "
            "silence it by widening the threshold."
        )
    return report
