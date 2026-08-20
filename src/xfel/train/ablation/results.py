"""Reporting concern for the ablation stage: result dataclasses + the capacity verdict.

Pure data + rendering.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from xfel.core.provenance import git_describe
from xfel.train.aggregate import seed_mean_std


@dataclass
class AblationCellResult:
    """One cell's arm-A / arm-B diagonal RMSE spread across seeds -- the error bar."""

    cell: str
    arm_a_rmse: list[float]  # one entry per seed
    arm_b_rmse: list[float]
    # Arm C: a COMPLETELY separate model per cell (own trunk, own head, that cell's rows only).
    # Defaulted so results predating it still construct. See run.py for why it exists.
    arm_c_rmse: list[float] = field(default_factory=list)

    @property
    def c_mean(self) -> float:
        return seed_mean_std(self.arm_c_rmse)[0]

    @property
    def c_std(self) -> float:
        return seed_mean_std(self.arm_c_rmse)[1]

    @property
    def a_mean(self) -> float:
        return seed_mean_std(self.arm_a_rmse)[0]

    @property
    def a_std(self) -> float:
        """Sample std across seeds (the honest error bar); NaN with <2 finite seeds."""
        return seed_mean_std(self.arm_a_rmse)[1]

    @property
    def b_mean(self) -> float:
        return seed_mean_std(self.arm_b_rmse)[0]

    @property
    def b_std(self) -> float:
        return seed_mean_std(self.arm_b_rmse)[1]


@dataclass
class AblationComparison:
    """The per-cell arm-A vs arm-B comparison over ``seeds``, plus the capacity verdict."""

    cells: tuple[str, ...]
    seeds: tuple[int, ...]
    per_cell: dict[str, AblationCellResult]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        """JSON-safe dict carrying the PER-SEED arm RMSEs, not just the mean/std.

        ``summary()`` collapses each arm to ``mean +/- std``, which is all that survived the first
        SXR run (2026-08-06) -- the stage printed and exited, so the SLURM log was the only record
        and the individual seeds were unrecoverable. Everything a figure or a later re-analysis
        could want is therefore dumped raw here; the derived statistics stay derived.
        """
        return {
            "code": {"git_describe": git_describe()},
            "cells": list(self.cells),
            "seeds": [int(s) for s in self.seeds],
            "notes": list(self.notes),
            "per_cell": {
                key: {
                    "arm_a_rmse": [float(v) for v in r.arm_a_rmse],
                    "arm_b_rmse": [float(v) for v in r.arm_b_rmse],
                    "arm_c_rmse": [float(v) for v in r.arm_c_rmse],
                }
                for key, r in self.per_cell.items()
            },
        }

    def summary(self) -> str:
        """Per-cell arm-A vs arm-B diag RMSE (mean +/- std), a pooled row, and the verdict."""
        lines = [
            f"[xfel ablation x{len(self.seeds)} seeds {list(self.seeds)}] "
            f"cells: {', '.join(self.cells)}"
        ]
        for note in self.notes:
            lines.append(f"  note: {note}")
        lines.append("")
        lines.append(
            f"  {'cell':<18} {'armA rmse (mean +/- std)':>26} "
            f"{'armB rmse (mean +/- std)':>26} {'delta(B-A)':>12}"
        )
        lines.append(f"  {'-' * 18:<18} {'-' * 26:>26} {'-' * 26:>26} {'-' * 12:>12}")
        a_means: list[float] = []
        b_means: list[float] = []
        for key in self.cells:
            r = self.per_cell.get(key)
            if r is None:
                continue
            lines.append(
                f"  {key:<18} {_fmt(r.a_mean, r.a_std):>26} "
                f"{_fmt(r.b_mean, r.b_std):>26} {_delta(r.b_mean, r.a_mean):>12}"
            )
            if r.a_mean == r.a_mean:
                a_means.append(r.a_mean)
            if r.b_mean == r.b_mean:
                b_means.append(r.b_mean)

        # a_means/b_means are already NaN-filtered above, so this matches the prior
        # fmean/stdev(>=2 else nan) behavior exactly.
        pooled_a, pooled_a_std = seed_mean_std(a_means)
        pooled_b, pooled_b_std = seed_mean_std(b_means)
        lines.append(f"  {'-' * 18:<18} {'-' * 26:>26} {'-' * 26:>26} {'-' * 12:>12}")
        lines.append(
            f"  {'POOLED':<18} {_fmt(pooled_a, pooled_a_std):>26} "
            f"{_fmt(pooled_b, pooled_b_std):>26} {_delta(pooled_b, pooled_a):>12}"
        )
        lines.append("")
        cell_results = [self.per_cell[k] for k in self.cells if k in self.per_cell]
        lines.append(
            f"  Verdict: {_verdict(cell_results, pooled_a, pooled_b, pooled_a_std, pooled_b_std)}"
        )
        lines.append(
            "  Caveat: arm A has n_cells heads (more head params); arm B has a single head + "
            "a mode one-hot -- fairness is on the shared trunk + identical data, not param count."
        )
        if any(self.per_cell[k].arm_c_rmse for k in self.cells if k in self.per_cell):
            lines.append("")
            lines.append(
                "  Arm C -- a COMPLETELY separate model per cell (own trunk, own head, that cell's "
                "rows only), at MATCHED optimizer steps:"
            )
            lines.append(
                f"  {'cell':<18} {'armC rmse (mean +/- std)':>26} {'vs A':>12} {'vs B':>12}"
            )
            lines.append(f"  {'-' * 18:<18} {'-' * 26:>26} {'-' * 12:>12} {'-' * 12:>12}")
            for key in self.cells:
                r = self.per_cell.get(key)
                if r is None or not r.arm_c_rmse:
                    continue
                lines.append(
                    f"  {key:<18} {_fmt(r.c_mean, r.c_std):>26} "
                    f"{_delta(r.c_mean, r.a_mean):>12} {_delta(r.c_mean, r.b_mean):>12}"
                )
            lines.append(
                "  Arm C is the NN analogue of the per-cell GBT, which beats a target-history "
                "climatology on xleap (+0.151) where our shared-trunk model does not. It separates "
                "'does per-mode conditioning work' from 'does OUR way of delivering it work'."
            )
        return "\n".join(lines)


def _fmt(mean: float, std: float) -> str:
    """A ``mean +/- std`` cell (NaN-safe)."""
    std_str = f"{std:.4g}" if std == std else "n/a"
    mean_str = f"{mean:.4g}" if mean == mean else "n/a"
    return f"{mean_str} +/- {std_str}"


def _delta(b: float, a: float) -> str:
    """Signed ``B - A`` delta (NaN-safe)."""
    return f"{b - a:+.4g}" if (a == a and b == b) else "n/a"


def _verdict(
    cell_results: Sequence[AblationCellResult],
    pooled_a: float,
    pooled_b: float,
    pooled_a_std: float,
    pooled_b_std: float,
) -> str:
    """The capacity verdict, PER-CELL aware.

    Significant per-cell deltas (``|B-A|`` beyond that cell's own seed std) of OPPOSITE sign
    cancel in the pooled mean -- reporting the pool as a "match" then hides a real effect. So
    the per-cell picture is judged first; the pooled read is used only when no per-cell delta
    clears its own seed noise. ``delta = B - A``: ``>0`` => arm B worse => heads win that cell.
    """
    heads_win: list[str] = []  # arm A (per-cell heads) better on this cell
    feat_win: list[str] = []  # arm B (mode-as-feature) better on this cell
    for r in cell_results:
        if not (r.a_mean == r.a_mean and r.b_mean == r.b_mean):
            continue
        delta = r.b_mean - r.a_mean
        stds = [s for s in (r.a_std, r.b_std) if s == s]
        tol = max(stds) if stds else 0.0  # widest per-cell seed std = this cell's noise band
        if abs(delta) <= tol:
            continue
        (heads_win if delta > 0 else feat_win).append(r.cell)

    if heads_win and feat_win:
        return (
            f"MODE-DEPENDENT TRADEOFF -- per-cell heads win on {{{', '.join(heads_win)}}}, "
            f"mode-as-feature wins on {{{', '.join(feat_win)}}}. Do NOT read the pooled mean as "
            "a match: significant per-cell effects of opposite sign cancel in the pool. Heads "
            "earn their keep where a mode is data-poor (they isolate the sparse regime)."
        )
    if heads_win:
        return (
            f"per-cell heads beat mode-as-feature on {{{', '.join(heads_win)}}} (beyond seed "
            "noise) -> heads also help on representational capacity, not just update locality."
        )
    if feat_win:
        return (
            f"mode-as-feature beats per-cell heads on {{{', '.join(feat_win)}}} (beyond seed "
            "noise) -> a mode feature is enough (indeed better) on those modes."
        )

    # No per-cell delta clears its own seed noise -> the pooled read is the honest summary.
    if not (pooled_a == pooled_a and pooled_b == pooled_b):
        return "insufficient data for a verdict (a pooled arm was empty)."
    tol = max(v for v in (pooled_a_std, pooled_b_std, 0.0) if v == v)
    delta = pooled_b - pooled_a
    if abs(delta) <= tol:
        return (
            "mode-as-feature MATCHES per-cell heads on static accuracy -> heads earn their keep "
            "through update locality, not representational capacity."
        )
    if delta > 0:
        return f"arm B worse by {delta:+.4g} overall (> pooled std {tol:.4g}) -> heads help on capacity."
    return f"arm B better by {delta:+.4g} overall (unexpected -- investigate before trusting)."
