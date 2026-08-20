"""D-3 figure: train and holdout error vs training-set size.

Reads whatever ``probe_learning_curve.py`` has written (one JSON per seed) and renders the curve
per cell, with the trivial baselines drawn as horizontal references so "flat and high" is
immediately visible as "no better than not modelling at all".

Reading the result:
  both curves flat, well above the persistence line  -> not data-limited; more months will not help
  holdout still falling at the right edge            -> data-limited; pull more months
  train low and flat, holdout flat and far above     -> the gap is generalization, and its size at
                                                        the largest N is the number to quote

Inputs : plots/learning_curve/learning_curve_seed*.json
         plots/continual_sxr_v2_gamma_grid/verdict.txt   (baselines only; optional)
Outputs: artifacts/graphics/diagnostics/learning_curve.{pdf,png}

Run under the local dev env (``.venv/bin/python``) after pulling the JSONs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
# XFEL_LC_DIR lets the renderer be exercised against a scratch directory of synthetic results
# before any GPU time is spent -- the figure code should never debut on real data.
CURVE_DIR = Path(os.environ.get("XFEL_LC_DIR", str(ROOT / "plots" / "learning_curve")))
VERDICT = ROOT / "plots" / "continual_sxr_v2_gamma_grid" / "verdict.txt"
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
TRAIN = "#2a78d6"
HOLD = "#b91c1c"
CELL_LABEL = {"sase|SXR|SC": "sase (dominant mode)", "xleap|SXR|SC": "xleap (rare mode)"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.dpi": 150,
    }
)


def baselines() -> dict[str, dict[str, float]]:
    """Rolling-mean and constant RMSE per cell, parsed from the registered verdict if present."""
    if not VERDICT.exists():
        print(f"NOTE: {VERDICT} absent -- baseline reference lines omitted")
        return {}
    pattern = re.compile(r"(\S+\|\S+\|\S+)\s+baseline rollmean_RMSE=([\d.]+)\s+const_RMSE=([\d.]+)")
    return {
        m.group(1): {"rollmean": float(m.group(2)), "const": float(m.group(3))}
        for m in pattern.finditer(VERDICT.read_text())
    }


def collect() -> tuple[dict[str, dict[int, dict[str, list[float]]]], list[int], int]:
    """Per cell, per achieved row count: the train and holdout RMSE from every seed."""
    files = sorted(CURVE_DIR.glob("learning_curve_seed*.json"))
    if not files:
        raise SystemExit(
            f"no learning-curve JSONs under {CURVE_DIR} -- run scripts/probe_learning_curve.py "
            "on S3DF and pull the results first"
        )
    out: dict[str, dict[int, dict[str, list[float]]]] = {}
    seeds, skipped = [], 0
    for path in files:
        payload = json.loads(path.read_text())
        seeds.append(payload["seed"])
        for entry in payload["sizes"]:
            if entry.get("gate_failed"):
                skipped += 1
                continue
            for cell, hold in entry["holdout_diagonal"].items():
                rows = entry["rows_per_cell"].get(cell)
                if rows is None:
                    continue
                slot = out.setdefault(cell, {}).setdefault(int(rows), {"train": [], "hold": []})
                slot["hold"].append(float(hold))
                slot["train"].append(float(entry["train_diagonal"][cell]))
    print(f"read {len(files)} seed file(s): {sorted(seeds)}")
    if skipped:
        print(f"WARNING: {skipped} size/seed points failed the warm-start gate and are excluded")
    return out, sorted(seeds), skipped


def figure(data: dict, base: dict, seeds: list[int], skipped: int) -> None:
    cells = [c for c in CELL_LABEL if c in data]
    fig, axes = plt.subplots(1, len(cells), figsize=(7.6, 3.6), sharey=True)
    axes = [axes] if len(cells) == 1 else list(axes)

    for ax, cell in zip(axes, cells):
        sizes = sorted(data[cell])
        for key, color, marker, style, label in (
            ("train", TRAIN, "o", (0, (4, 2)), "train block"),
            ("hold", HOLD, "s", "solid", "holdout"),
        ):
            med = [float(np.median(data[cell][n][key])) for n in sizes]
            lo = [float(np.percentile(data[cell][n][key], 25)) for n in sizes]
            hi = [float(np.percentile(data[cell][n][key], 75)) for n in sizes]
            ax.plot(sizes, med, color=color, lw=1.7, ls=style, marker=marker, ms=5, label=label)
            ax.fill_between(sizes, lo, hi, color=color, alpha=0.15, lw=0)

        for name, style, label in (
            ("const", (0, (4, 3)), "constant predictor"),
            ("rollmean", (0, (1, 2)), "42-min rolling mean"),
        ):
            value = base.get(cell, {}).get(name)
            if value is not None:
                ax.axhline(value, color=INK, lw=1.0, ls=style, alpha=0.75)
                # Right-aligned: the bottom-left corner belongs to the verdict box below.
                ax.text(
                    0.99,
                    value,
                    f"{label} ",
                    transform=ax.get_yaxis_transform(),
                    fontsize=7.5,
                    color=INK,
                    va="bottom",
                    ha="right",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
                )

        # State whether the holdout curve is still improving at the largest size -- the whole
        # question -- rather than leaving the reader to eyeball the last two points.
        hold_med = [float(np.median(data[cell][n]["hold"])) for n in sizes]
        if len(sizes) >= 2:
            # Read the WHOLE sweep, not the last two points. This curve is not monotone -- the
            # step-to-step change is dominated by which era the added rows come from, so "improved
            # since the previous size" is a statement about noise, not about data sufficiency.
            gain = (hold_med[0] - hold_med[-1]) / max(hold_med[0], 1e-9)
            factor = sizes[-1] / max(sizes[0], 1)
            verdict = (
                f"{factor:.0f}$\\times$ more data $\\rightarrow$ "
                f"{abs(gain):.0%} {'better' if gain > 0 else 'worse'}"
            )
            # Two short lines: one long line overran the panel and collided with the next.
            const = base.get(cell, {}).get("const")
            if const is not None:
                verdict += (
                    "\nends at the constant-predictor level"
                    if hold_med[-1] <= const
                    else "\nnever beats a constant predictor"
                )
            # Above the axes: the panel interior is fully occupied by the two curves.
            ax.text(
                0.0,
                1.01,
                verdict,
                transform=ax.transAxes,
                ha="left",
                fontsize=7.8,
                color=INK,
                linespacing=1.4,
            )

        ax.set_xscale("log")
        ax.margins(y=0.12)  # keep the lowest baseline line off the axis floor
        ax.set_xlabel("training rows (time span, fixed 5-second cadence)")
        ax.set_title(CELL_LABEL[cell], fontsize=10.5, loc="left", fontweight="bold", pad=30)

    axes[0].set_ylabel("RMSE (scaled units)")
    axes[0].legend(fontsize=8, framealpha=0.92, loc="center left")
    note = f"median over {len(seeds)} seed(s), IQR band"
    if skipped:
        note += f"; {skipped} point(s) excluded for failing the warm-start gate"
    fig.suptitle(
        f"Error vs training-set size — {note}",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"learning_curve.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'learning_curve.pdf'}")


def main() -> None:
    data, seeds, skipped = collect()
    figure(data, baselines(), seeds, skipped)


if __name__ == "__main__":
    main()
