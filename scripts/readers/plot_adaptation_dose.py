"""D-6b: is the damage proportional to HOW MUCH we adapt, or to WHICH ERA we adapt on?

If more adaptation means more damage, the repair is obvious -- retrain less, refit for fewer epochs,
raise the drift threshold. This checks that, and it does not hold.

The confound that has to be controlled. Retrain count is almost entirely decided by the stream
start: streaming from the beginning gives 34-53 retrains, streaming from three-quarters in gives
3-12. So a pooled correlation between retrain count and holdout error is really measuring "longer
stream", which is a different AND longer era, not a larger dose. The correlation must therefore be
read WITHIN a fixed stream start, where every run covers the identical span and only the seed
differs.

Reading the result:
  dose-response within a start   -> adapt less; cut refit epochs, raise the drift threshold
  no dose-response, era matters  -> the final state is specialised to whichever era it ended on,
                                    and adapting less will not help -- the repair has to change
                                    WHAT a retrain optimises, or what state survives it

Inputs : plots/continual_sxr_v2_gamma_grid/s*_f*/gamma_grid_result.json
Outputs: artifacts/graphics/diagnostics/adaptation_dose.{pdf,png}

Run under the local dev env (``.venv/bin/python``).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
GRID = Path(os.environ.get("XFEL_GRID_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid")))
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
REGIMES = ("frozen", "mode-blind", "mode-aware")
CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
SHORT = {"sase|SXR|SC": "sase", "xleap|SXR|SC": "xleap"}
START_COLOR = {0.0: "#1d4ed8", 0.25: "#0891b2", 0.5: "#ca8a04", 0.75: "#b91c1c"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


def collect() -> dict[tuple[str, str], list[tuple[float, int, float]]]:
    """``(regime, cell) -> [(start_fraction, n_retrains, holdout RMSE)]`` over the whole grid."""
    files = sorted(GRID.glob("s*_f*/gamma_grid_result.json"))
    if not files:
        raise SystemExit(f"no grid result JSONs under {GRID}")
    out: dict[tuple[str, str], list[tuple[float, int, float]]] = defaultdict(list)
    for path in files:
        for gc in json.loads(path.read_text())["grid_cells"]:
            for regime, r in gc["regimes"].items():
                for cell, rmse in r["diagonal"].items():
                    out[(regime, cell)].append(
                        (float(gc["start_fraction"]), int(r["n_retrains"]), float(rmse))
                    )
    print(f"read {len(files)} grid run(s)")
    return out


def figure(data: dict[tuple[str, str], list[tuple[float, int, float]]]) -> None:
    starts = sorted({s for v in data.values() for s, _, _ in v})
    rows = [(rg, c) for c in CELLS for rg in REGIMES if (rg, c) in data]
    grid = np.array(
        [[np.median([r for s, _, r in data[key] if s == st]) for st in starts] for key in rows]
    )

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    im = ax.imshow(grid, cmap="RdYlGn_r", aspect="auto", vmin=0.25, vmax=0.75)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            ax.text(
                j,
                i,
                f"{grid[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=8.4,
                color="white" if grid[i, j] > 0.58 else INK,
            )
    ax.set_xticks(range(len(starts)))
    ax.set_xticklabels([f"{s:.0%}" for s in starts], fontsize=8.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{SHORT[c]} · {rg}" for rg, c in rows], fontsize=8.5)
    ax.set_xlabel("stream start (fraction of history skipped)")
    ax.set_title(
        "Holdout RMSE, median of 5 seeds", fontsize=10, loc="left", fontweight="bold", pad=8
    )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

    ax = axes[1]
    lines = []
    for cell, marker in zip(CELLS, ("o", "^")):
        pts = data[("mode-aware", cell)]
        for start in starts:
            sel = [(n, r) for s, n, r in pts if s == start]
            if not sel:
                continue
            ax.scatter(
                [n for n, _ in sel],
                [r for _, r in sel],
                s=26,
                marker=marker,
                color=START_COLOR.get(start, INK),
                alpha=0.85,
                linewidths=0,
            )
        # Correlation WITHIN each start: pooling across starts would just re-measure stream length.
        per_start = []
        for start in starts:
            sel = np.array([(n, r) for s, n, r in pts if s == start], dtype=float)
            if len(sel) > 2 and sel[:, 0].std() > 0:
                per_start.append(np.corrcoef(sel[:, 0], sel[:, 1])[0, 1])
        if per_start:
            lines.append(f"{SHORT[cell]}: median within-start corr {np.median(per_start):+.2f}")

    for start in starts:
        ax.scatter([], [], s=26, color=START_COLOR.get(start, INK), label=f"start {start:.0%}")
    for cell, marker in zip(CELLS, ("o", "^")):
        ax.scatter([], [], s=26, marker=marker, color=INK, label=SHORT[cell])
    ax.legend(fontsize=7.4, framealpha=0.92, loc="upper left", ncol=3, columnspacing=0.9)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("retrains during the stream")
    ax.set_ylabel("holdout RMSE (scaled units)")
    ax.set_title("mode-aware: dose vs damage", fontsize=10, loc="left", fontweight="bold")
    ax.margins(y=0.14)

    fig.suptitle(
        "The damage does not scale with how much we adapt — it depends on which era we adapt on",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    # Footnotes go on the FIGURE, not the axes: as axes text they get folded into tight_layout's
    # width budget and squeeze the heatmap until its annotations collide.
    fig.text(
        0.0,
        -0.02,
        "Frozen is flat across starts by construction — it never adapts, so the stream cannot reach it.\n"
        "Right: no trend within a colour.  Within-start corr(retrains, RMSE) — "
        + ",  ".join(lines).replace("median within-start corr ", ""),
        fontsize=7.6,
        color=INK,
        va="top",
        linespacing=1.5,
    )
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"adaptation_dose.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'adaptation_dose.pdf'}")

    for key in rows:
        if key[0] == "frozen":
            continue
        pts = data[key]
        pooled = np.array([(n, r) for _, n, r in pts], dtype=float)
        pooled_c = np.corrcoef(pooled[:, 0], pooled[:, 1])[0, 1]
        within = [
            np.corrcoef(a[:, 0], a[:, 1])[0, 1]
            for a in (
                np.array([(n, r) for s, n, r in pts if s == st], dtype=float) for st in starts
            )
            if len(a) > 2 and a[:, 0].std() > 0
        ]
        print(
            f"  {key[0]:<11}{SHORT[key[1]]:<6} corr(retrains, RMSE): "
            f"pooled {pooled_c:+.2f} (confounded by stream length) -> "
            f"within-start median {np.median(within):+.2f}"
        )


def main() -> None:
    figure(collect())


if __name__ == "__main__":
    main()
