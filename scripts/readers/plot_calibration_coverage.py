"""Calibration of the registered grid: does any update policy produce trustworthy intervals?

THE QUESTION. The point metrics say the mode-aware arm does not beat frozen (E-001). Calibration is
the other half of the registered criterion and it is scored separately: a predictive distribution can
be badly located and still be honest about its own width, and an interval that a controls engineer
could act on is worth something even when the point forecast is not. This figure asks whether any of
the three regimes gets there.

WHAT IS DRAWN. For every nominal level q the gamma head emits, the fraction of holdout rows that
actually fell at or below the predicted q-quantile, per regime, per cell. The 45-degree line is
perfect calibration. A curve below it means the predicted quantiles are too LOW (too little of the
truth falls under them); a curve shallower than it means the predicted spread is too WIDE. Location
and width are different failures and the shape tells you which one you have -- see below. The band is
the interquartile range over the 20 registered grid cells
(5 seeds x 4 stream starts), so a curve that sits off the diagonal in every cell is a property of the
method and not of one unlucky seed.

Reading the result:
  a curve on the diagonal            -> that regime's intervals mean what they say
  a shallow curve that crosses it    -> the spread is too WIDE; the head hedges, covering too much at
                                        the low levels and too little at the high ones (frozen)
  a curve below the diagonal at      -> the whole predictive distribution sits BELOW the truth. This
  every level                           is a LOCATION error, not a width error, and no amount of
                                        widening the interval fixes it (both updated arms)
  mode-aware on the diagonal while   -> conditioning bought calibration even though it did not buy
  frozen is not                         point accuracy -- the one way the update policy still pays

CRPS skill vs climatology is printed in each legend entry because coverage alone cannot distinguish
"sharp and wrong" from "wide and useless"; skill > 0 is the registered pass condition and nothing
here reaches it.

WARNING -- CENSORED TARGET. These are WHOLE-HOLDOUT numbers, and the holdout target is winsorized at
0.859267 mJ (24.2% of sase rows, 8.9% of xleap rows sit exactly on that ceiling). Pinned rows make
the upper deciles look better covered than they are, because a capped truth is easier to bound from
above. The registered grid dumps per-decile coverage only for the whole block, so this figure cannot
be era-split; treat it as a statement about the shape of the miscalibration, not a number to quote.

Inputs : plots/continual_sxr_v2_gamma_grid/s*_f*/gamma_grid_result.json  (20 registered grid cells)
Outputs: artifacts/graphics/diagnostics/calibration_coverage.{pdf,png}

Run under the local dev env (``.venv/bin/python``). Reads the registered run; writes nothing to it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
GRID_DIR = Path(
    os.environ.get("XFEL_GRID_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid"))
)
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

SASE, XLEAP = "sase|SXR|SC", "xleap|SXR|SC"
CELL_LABEL = {SASE: "sase", XLEAP: "xleap"}
REGIMES = (
    ("frozen", "#1c1a17", "frozen (never updated)"),
    ("mode-blind", "#2a78d6", "mode-blind updates"),
    ("mode-aware", "#b91c1c", "mode-aware updates"),
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


def collect() -> tuple[
    np.ndarray, dict[tuple[str, str], np.ndarray], dict[tuple[str, str], list[float]]
]:
    """``levels``, ``(regime, cell) -> coverage[grid_cell, level]``, ``(regime, cell) -> crps skill``."""
    files = sorted(GRID_DIR.glob("s*_f*/gamma_grid_result.json"))
    if not files:
        raise SystemExit(f"no gamma_grid_result.json under {GRID_DIR}")

    levels: np.ndarray | None = None
    cover: dict[tuple[str, str], list[list[float]]] = {}
    skill: dict[tuple[str, str], list[float]] = {}
    for path in files:
        payload = json.loads(path.read_text())
        for grid_cell in payload.get("grid_cells", []):
            for regime, _, _ in REGIMES:
                diag = (grid_cell["regimes"].get(regime) or {}).get("gamma_diag") or {}
                for cell in (SASE, XLEAP):
                    entry = diag.get(cell)
                    if not entry or not entry.get("coverage"):
                        continue
                    this = np.asarray(entry["levels"], dtype=float)
                    if levels is None:
                        levels = this
                    elif not np.array_equal(levels, this):
                        raise SystemExit(f"level grid differs in {path}: {this} vs {levels}")
                    cover.setdefault((regime, cell), []).append(
                        [float(v) for v in entry["coverage"]]
                    )
                    skill.setdefault((regime, cell), []).append(float(entry["crps_skill"]))
    if levels is None:
        raise SystemExit("no per-decile coverage found in the grid")
    print(f"read {len(files)} registered grid cell(s) from {GRID_DIR.name}")
    return levels, {k: np.asarray(v) for k, v in cover.items()}, skill


def figure(
    levels: np.ndarray,
    cover: dict[tuple[str, str], np.ndarray],
    skill: dict[tuple[str, str], list[float]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)

    for ax, cell in zip(axes, (SASE, XLEAP)):
        ax.plot([0, 1], [0, 1], color="#777777", lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.text(
            0.62,
            0.66,
            "perfectly calibrated",
            fontsize=7.6,
            color="#777777",
            rotation=38,
            rotation_mode="anchor",
        )
        n_cells = 0
        for regime, colour, label in REGIMES:
            block = cover.get((regime, cell))
            if block is None:
                continue
            n_cells = max(n_cells, block.shape[0])
            med = np.median(block, axis=0)
            lo, hi = np.percentile(block, [25, 75], axis=0)
            ax.fill_between(levels, lo, hi, color=colour, alpha=0.16, lw=0, zorder=2)
            sk = np.median(skill[(regime, cell)])
            ax.plot(
                levels,
                med,
                color=colour,
                lw=1.7,
                marker="o",
                ms=3.6,
                zorder=3,
                label=f"{label} — CRPS skill {sk:+.2f}",
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("nominal level  q")
        ax.grid(True, color="#ececec", lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7.4, framealpha=0.94, loc="upper left")
        ax.set_title(
            f"{CELL_LABEL[cell]} — median over {n_cells} registered grid cells",
            fontsize=10,
            loc="left",
            fontweight="bold",
        )

    axes[0].set_ylabel("empirical coverage  P(y ≤ predicted q-quantile)")
    fig.suptitle(
        "No regime is calibrated: frozen hedges too wide, and both updated arms sit below the truth "
        "at every level",
        fontsize=10.5,
        y=1.0,
    )
    fig.text(
        0.0,
        -0.07,
        "Band = interquartile range over the 20 registered grid cells (5 seeds x 4 stream starts). "
        "CRPS skill is vs climatology; the registered criterion needed > 0.\n"
        "⚠ Whole-holdout, and the holdout target is winsorized at 0.859267 mJ (24.2% sase / 8.9% "
        "xleap rows pinned), which flatters the upper deciles. Not era-split.",
        fontsize=7.6,
        color="#555555",
        ha="left",
    )
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"calibration_coverage.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'calibration_coverage.pdf'}")

    for cell in (SASE, XLEAP):
        for regime, _, _ in REGIMES:
            block = cover.get((regime, cell))
            if block is None:
                continue
            med = np.median(block, axis=0)
            gap = float(np.max(np.abs(med - levels)))
            print(
                f"  {CELL_LABEL[cell]:<6} {regime:<11} "
                f"coverage at q=0.5: {med[len(med) // 2]:.3f}   "
                f"max |coverage - q|: {gap:.3f}   "
                f"median CRPS skill: {np.median(skill[(regime, cell)]):+.3f}"
            )


def main() -> None:
    figure(*collect())


if __name__ == "__main__":
    main()
