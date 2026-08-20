"""D-7 SCREEN: which successor configuration earns the one 20-cell confirm?

Eight tasks, seed 42, two stream starts: a 2x2 over ``lcl.selection.warm_start_rows`` (0 / 20000)
and ``lcl.selection.reject_backoff`` (0 / 3), with the fourth ``mode-flag`` regime riding along in
every task. The control arm (ws0, bo0) is the gated grid's own configuration, so it must reproduce
``..._select`` exactly -- that is the integrity check, and it passes byte-identically on all three
registered regimes at both starts.

⚠ THIS IS A SCREEN, NOT A RESULT. One seed cannot beat the 0.03-0.05 per-cell seed spread, so a
single arm being best means nothing on its own. The screen's only job is to RANK, and only a
pattern that holds across regimes and starts is worth carrying into a confirm.

⚠ AND THE ACCEPTANCE RATE IS CONFOUNDED. It rises with stream start because a shorter stream leaves
the reservoir less era diversity to test against -- D-6b's stream-length confound in new clothes.
Compare acceptance WITHIN a start, never across.

What each knob was built for:
  warm_start_rows  a capped quota of warm-start rows held as a fixed era anchor in the reservoir,
                   targeting the measured weakness that acceptance is 8% at start 0.00 and 39% at
                   0.75. Never a replacement -- D-1 showed a warm-start-only reference rejects
                   everything, which is just the frozen regime.
  reject_backoff   after a rejected retrain, ignore drift on that cell for N windows. Fixes the
                   doubled drift events (438 -> 833): a rejected retrain restores the weights, so
                   the same unresolved loss spike re-fires a detector with no memory of having
                   already tried.

Inputs : plots/continual_sxr_v2_gamma_tune/ws*_bo*_f*/gamma_grid_result.json
         plots/continual_sxr_v2_gamma_grid_select/s0_f*/gamma_grid_result.json  (integrity check)
Outputs: artifacts/graphics/diagnostics/tuning_screen.{pdf,png}  + a table on stdout

Run under the local dev env (``.venv/bin/python``).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
TUNE = Path(os.environ.get("XFEL_TUNE_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_tune")))
SELECT = Path(
    os.environ.get("XFEL_SELECT_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid_select"))
)
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
SHORT = {"sase|SXR|SC": "sase", "xleap|SXR|SC": "xleap"}
ADAPTIVE = ("mode-blind", "mode-aware", "mode-flag")
REGIME_COLOR = {
    "frozen": "#6b7280",
    "mode-blind": "#b91c1c",
    "mode-aware": "#ca8a04",
    "mode-flag": "#1d4ed8",
}
#: The per-cell seed spread measured on the registered grid. Any effect smaller than this is
#: unresolvable at one seed and must not be ranked.
SEED_SPREAD = 0.05

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


@dataclass(frozen=True)
class Arm:
    """One tuning task: a point in the 2x2 at one stream start."""

    warm_start_rows: int
    reject_backoff: int
    start: float
    regimes: dict

    @property
    def knobs(self) -> tuple[int, int]:
        return self.warm_start_rows, self.reject_backoff

    @property
    def label(self) -> str:
        ws = "ws20k" if self.warm_start_rows else "ws0"
        return f"{ws}/bo{self.reject_backoff}"


def load_arms(root: Path) -> list[Arm]:
    """Parse ``ws<W>_bo<B>_f<start>/gamma_grid_result.json`` into arms."""
    arms: list[Arm] = []
    for path in sorted(root.glob("ws*_bo*_f*/gamma_grid_result.json")):
        match = re.fullmatch(r"ws(\d+)_bo(\d+)_f([\d.]+)", path.parent.name)
        if match is None:
            continue
        cell = json.loads(path.read_text())["grid_cells"][0]
        arms.append(
            Arm(
                warm_start_rows=int(match.group(1)),
                reject_backoff=int(match.group(2)),
                start=float(match.group(3)),
                regimes=cell["regimes"],
            )
        )
    return arms


def acceptance(regime: dict) -> tuple[int, float]:
    """``(n gate decisions, accepted fraction)`` from the selection trace."""
    accepted = regime["trace"].get("selection_accepted") or []
    if not accepted:
        return 0, float("nan")
    return len(accepted), float(np.mean(accepted))


def check_integrity(arms: list[Arm]) -> list[str]:
    """The control arm (ws0, bo0) must reproduce the gated grid it was derived from.

    If it does not, the appended ``mode-flag`` regime perturbed the registered three and every
    comparison below is contaminated -- so this is reported before anything else, not buried.
    """
    lines: list[str] = []
    for arm in sorted((a for a in arms if a.knobs == (0, 0)), key=lambda a: a.start):
        path = SELECT / f"s0_f{arm.start:g}" / "gamma_grid_result.json"
        if not path.exists():
            lines.append(
                f"  start {arm.start:g}: no matching select cell at {path.name} -- SKIPPED"
            )
            continue
        reference = json.loads(path.read_text())["grid_cells"][0]["regimes"]
        diffs = [
            abs(arm.regimes[regime]["diagonal"][cell] - reference[regime]["diagonal"][cell])
            for regime in reference
            for cell in CELLS
        ]
        worst = max(diffs)
        verdict = "byte-identical" if worst == 0.0 else f"DIFFERS by {worst:.2e}"
        lines.append(f"  start {arm.start:g}: {len(diffs)} diagonals vs select -- {verdict}")
    return lines


def factor_effect(arms: list[Arm], factor: str) -> dict[str, list[float]]:
    """Paired within-(regime, start, cell) deltas for one knob: on minus off.

    Pairing matters. ``n_retrains`` and acceptance both move with stream start, so an unpaired
    average over arms would measure the start axis and call it a knob effect -- the exact mistake
    D-6b nearly shipped.
    """
    out: dict[str, list[float]] = {regime: [] for regime in ADAPTIVE}
    for regime in ADAPTIVE:
        for start in sorted({a.start for a in arms}):
            for cell in CELLS:

                def score(ws: int, bo: int) -> float | None:
                    for arm in arms:
                        if arm.knobs == (ws, bo) and arm.start == start:
                            return arm.regimes[regime]["diagonal"][cell]
                    return None

                for other in (0, 3) if factor == "warm_start_rows" else (0, 20000):
                    if factor == "warm_start_rows":
                        off, on = score(0, other), score(20000, other)
                    else:
                        off, on = score(other, 0), score(other, 3)
                    if off is not None and on is not None:
                        out[regime].append(on - off)
    return out


def panel_regimes(ax: plt.Axes, arms: list[Arm], cell: str) -> None:
    """Every arm's RMSE for one cell, one column per regime, frozen drawn as the reference."""
    frozen = {arm.regimes["frozen"]["diagonal"][cell] for arm in arms}
    ax.axhline(min(frozen), color=INK, ls="--", lw=1.0, zorder=2)
    ax.annotate(
        f"frozen {min(frozen):.3f}",
        (len(ADAPTIVE) - 0.45, min(frozen)),
        textcoords="offset points",
        xytext=(0, 4),
        ha="right",
        fontsize=7.5,
        color=INK,
    )

    for col, regime in enumerate(ADAPTIVE):
        values = [arm.regimes[regime]["diagonal"][cell] for arm in arms]
        jitter = np.linspace(-0.22, 0.22, len(values))
        markers = ["o" if arm.start == 0.0 else "^" for arm in arms]
        for x, y, marker in zip(col + jitter, values, markers, strict=True):
            ax.scatter(
                x, y, s=26, marker=marker, color=REGIME_COLOR[regime], zorder=3, linewidths=0
            )
        median = float(np.median(values))
        ax.plot([col - 0.32, col + 0.32], [median, median], color=INK, lw=2.0, zorder=4)
        ax.annotate(
            f"{median:.3f}",
            (col, median),
            textcoords="offset points",
            xytext=(0, -13),
            ha="center",
            fontsize=8,
            fontweight="bold",
            color=INK,
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
            zorder=5,
        )
        # Spread across configurations is the property that survives one seed.
        ax.annotate(
            f"±{(max(values) - min(values)) / 2:.3f}",
            (col, max(values)),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=7,
            color=REGIME_COLOR[regime],
        )

    ax.set_xticks(range(len(ADAPTIVE)))
    ax.set_xticklabels([r.replace("mode-", "") for r in ADAPTIVE])
    ax.set_ylabel("holdout RMSE (scaled)")
    ax.set_title(f"{SHORT[cell]} — 8 arms per regime", fontsize=9.5, color=INK)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def panel_factors(ax: plt.Axes, arms: list[Arm]) -> None:
    """Paired knob effects against the seed-spread band that decides what is readable at all."""
    ax.axhspan(-SEED_SPREAD, SEED_SPREAD, color="#e5e7eb", zorder=1)
    ax.annotate(
        f"±{SEED_SPREAD:.2f} seed spread\n(unresolvable at 1 seed)",
        (1.5, SEED_SPREAD),
        textcoords="offset points",
        xytext=(0, 4),
        ha="center",
        fontsize=7,
        color="#6b7280",
    )
    ax.axhline(0, color=INK, lw=0.9, zorder=2)

    positions = []
    for group, factor in enumerate(("warm_start_rows", "reject_backoff")):
        effects = factor_effect(arms, factor)
        for offset, regime in enumerate(ADAPTIVE):
            x = group * 4 + offset
            values = effects[regime]
            positions.append((x, regime))
            ax.scatter(
                [x] * len(values),
                values,
                s=22,
                color=REGIME_COLOR[regime],
                zorder=3,
                linewidths=0,
                alpha=0.8,
            )
            median = float(np.median(values))
            ax.plot([x - 0.3, x + 0.3], [median, median], color=INK, lw=2.0, zorder=4)

    ax.set_xticks([x for x, _ in positions])
    ax.set_xticklabels([r.replace("mode-", "") for _, r in positions], fontsize=7.5)
    ax.set_xlim(-0.8, 6.8)
    ax.set_ylabel("Δ RMSE, knob on − off (paired)")
    ax.set_title("knob effects: ws20k (left) · backoff 3 (right)", fontsize=9.5, color=INK)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def panel_mechanism(ax: plt.Axes, arms: list[Arm]) -> None:
    """Did reject_backoff do the mechanical thing it was built for? Drift events per run."""
    for start, marker in ((0.0, "o"), (0.5, "^")):
        for regime in ADAPTIVE:
            for ws in (0, 20000):
                pair = {
                    arm.reject_backoff: arm
                    for arm in arms
                    if arm.start == start and arm.warm_start_rows == ws
                }
                if set(pair) != {0, 3}:
                    continue
                off = len(pair[0].regimes[regime]["trace"]["drift_windows"])
                on = len(pair[3].regimes[regime]["trace"]["drift_windows"])
                ax.plot([0, 1], [off, on], color=REGIME_COLOR[regime], lw=0.9, alpha=0.65, zorder=2)
                ax.scatter(
                    [0, 1],
                    [off, on],
                    s=22,
                    marker=marker,
                    color=REGIME_COLOR[regime],
                    zorder=3,
                    linewidths=0,
                )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["backoff 0", "backoff 3"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("drift events in the stream")
    ax.set_title("the mechanism it was built for", fontsize=9.5, color=INK)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def print_table(arms: list[Arm]) -> None:
    """Per-arm numbers, because the figure ranks and the table is what gets quoted."""
    print(f"\n{'arm':>12}{'start':>7}  {'regime':11}{'sase':>9}{'xleap':>9}{'drift':>7}{'acc%':>7}")
    print("-" * 62)
    for arm in sorted(arms, key=lambda a: (a.start, a.knobs)):
        for regime in ("frozen", *ADAPTIVE):
            record = arm.regimes[regime]
            n_gate, rate = acceptance(record)
            shown = "" if n_gate == 0 else f"{100 * rate:.0f}"
            print(
                f"{arm.label:>12}{arm.start:>7g}  {regime:11}"
                f"{record['diagonal'][CELLS[0]]:9.4f}{record['diagonal'][CELLS[1]]:9.4f}"
                f"{len(record['trace']['drift_windows']):7d}{shown:>7}"
            )


def print_ranking(arms: list[Arm]) -> None:
    """The screen's actual output: which arm to confirm, and whether anything is readable."""
    # The count is 3 adaptive regimes x 2 starts x 2 cells x 2 levels of the OTHER knob = 24, and
    # it is printed from len(pooled) rather than hardcoded -- an earlier caption said "of 12" while
    # the line below it printed 24, which is the verdict-string bug in a different costume.
    print("\nKNOB EFFECTS (paired within regime/start/cell; median, and how many favour 'on')")
    for factor in ("warm_start_rows", "reject_backoff"):
        effects = factor_effect(arms, factor)
        pooled = [value for values in effects.values() for value in values]
        better = sum(1 for value in pooled if value < 0)
        median = float(np.median(pooled))
        verdict = (
            "BELOW the seed spread -- unresolvable"
            if abs(median) < SEED_SPREAD
            else "above the seed spread"
        )
        print(f"  {factor:16} median {median:+.4f}  helps {better}/{len(pooled)}  ({verdict})")

    print("\nPER-REGIME SPREAD ACROSS THE 8 ARMS (a stable regime is worth more than a lucky one)")
    for cell in CELLS:
        frozen = min(arm.regimes["frozen"]["diagonal"][cell] for arm in arms)
        print(f"  {SHORT[cell]:6} frozen {frozen:.4f}")
        for regime in ADAPTIVE:
            values = [arm.regimes[regime]["diagonal"][cell] for arm in arms]
            beats = sum(1 for value in values if value < frozen)
            print(
                f"    {regime:11} median {np.median(values):.4f}  "
                f"range [{min(values):.4f}, {max(values):.4f}]  beats frozen {beats}/{len(values)}"
            )


def main() -> None:
    arms = load_arms(TUNE)
    if not arms:
        raise SystemExit(f"no tuning arms found under {TUNE}")
    print(f"D-7 tuning screen: {len(arms)} arms from {TUNE}")

    print("\nINTEGRITY -- control arm (ws0, bo0) vs the gated grid it was derived from:")
    for line in check_integrity(arms):
        print(line)

    print_table(arms)
    print_ranking(arms)

    fig = plt.figure(figsize=(12.4, 6.6))
    grid = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.3)
    panel_regimes(fig.add_subplot(grid[0, 0]), arms, CELLS[0])
    panel_regimes(fig.add_subplot(grid[1, 0]), arms, CELLS[1])
    panel_factors(fig.add_subplot(grid[:, 1]), arms)
    panel_mechanism(fig.add_subplot(grid[:, 2]), arms)

    fig.suptitle(
        "D-7 screen — ranking successor configurations (seed 42, 2 starts). "
        "A SCREEN, NOT A RESULT.",
        fontsize=10.5,
        color=INK,
        y=0.98,
    )
    fig.text(
        0.5,
        0.008,
        "Circles = stream start 0.00, triangles = 0.50. Knob effects are paired within "
        "regime/start/cell; the grey band is the per-cell seed spread, so anything inside it is "
        "unresolvable at one seed. Acceptance rate is confounded by stream length — compare only "
        "within a start.",
        ha="center",
        fontsize=7.5,
        color="#4b5563",
        wrap=True,
    )

    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"tuning_screen.{suffix}", bbox_inches="tight")
    print(f"\nwrote {FIG_OUT / 'tuning_screen.pdf'}")


if __name__ == "__main__":
    main()
