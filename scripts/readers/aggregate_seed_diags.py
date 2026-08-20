#!/usr/bin/env python
"""Aggregate the per-seed continual diagnostics JSONs into a mean +/- std verdict.

Companion to scripts/continual_sxr_seeds_array.sbatch: that array writes one
plots/continual_sxr_seeds/seed_<i>/continual_diagnostics.json per seed. This reads them all and
prints, per regime, the mean +/- std of the diag RMSE (each cell scored by its own head, averaged
over cells) plus the mode-aware-vs-mode-blind margin. Pure stdlib; run locally after pulling the
seed dirs.

Usage:  .venv/bin/python scripts/readers/aggregate_seed_diags.py [glob-root]
        (default glob-root: plots/continual_sxr_seeds)
"""

from __future__ import annotations

import glob
import json
import statistics
import sys

_REGIMES = ("frozen", "mode-blind", "mode-aware")


def _diag_rmse(regime: dict) -> float:
    """Mean of the diagonal (each cell by its own head)."""
    diag = regime.get("diagonal", {})
    return sum(diag.values()) / len(diag) if diag else float("nan")


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "plots/continual_sxr_seeds"
    paths = sorted(glob.glob(f"{root}/seed_*/continual_diagnostics.json"))
    if not paths:
        print(f"no seed JSONs under {root}/seed_*/continual_diagnostics.json", file=sys.stderr)
        return 1

    diag: dict[str, list[float]] = {r: [] for r in _REGIMES}
    retr: dict[str, list[int]] = {r: [] for r in _REGIMES}
    for p in paths:
        regimes = json.load(open(p))["stream"]["regimes"]
        for r in _REGIMES:
            if r in regimes:
                diag[r].append(_diag_rmse(regimes[r]))
                retr[r].append(regimes[r].get("n_retrains", 0))

    n = len(paths)
    print(f"seeds aggregated: {n}  (from {root}/seed_*/)")
    print(f"  {'regime':<12}{'diag RMSE (mean +/- std)':>26}{'retrains (min-max)':>20}")
    print(f"  {'-' * 12:<12}{'-' * 26:>26}{'-' * 20:>20}")
    means: dict[str, float] = {}
    for r in _REGIMES:
        vals = [v for v in diag[r] if v == v]
        if not vals:
            continue
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) >= 2 else float("nan")
        means[r] = mean
        rt = retr[r]
        rng = f"{min(rt)}-{max(rt)}" if rt else "n/a"
        print(f"  {r:<12}{f'{mean:.4g} +/- {std:.4g}':>26}{rng:>20}")

    if "mode-aware" in means and "mode-blind" in means:
        aware, blind = means["mode-aware"], means["mode-blind"]
        frozen = means.get("frozen", float("nan"))
        verdict = "mode-aware wins" if aware < blind else "no mode-aware benefit"
        print()
        print(
            f"  mode-aware {aware:.4g} vs mode-blind {blind:.4g} (delta {blind - aware:+.4g}) "
            f"-- {verdict}"
        )
        if frozen == frozen:
            print(
                f"  mode-aware {aware:.4g} vs frozen {frozen:.4g} (delta {frozen - aware:+.4g}) "
                f"-- {'below frozen' if aware < frozen else 'NOT below frozen'}"
            )
        print("  (compare the deltas to the +/- std columns to judge significance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
