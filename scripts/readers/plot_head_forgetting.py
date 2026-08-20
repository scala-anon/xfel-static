"""D-6c: which head is actually the better predictor -- and does routing earn its keep?

The forgetting matrix scores every head against every mode's holdout with the final model, so it
answers a question the diagonal cannot: if the update policy is what damages the model, then the head
that gets retrained MOST should be the most damaged. On this stream that is the sase head (sase is
~91% of the rows, so nearly every drift event retrains it), while the xleap head is touched rarely
and therefore stays close to its warm start.

That predicts something falsifiable and faintly absurd: the XLEAP head should be a BETTER predictor
of SASE than the sase head is. It is, in 9 of 10 seeds.

Reading the result:
  own head wins everywhere      -> routing works and the heads are healthy
  the rarely-retrained head wins-> retraining is the damage, and proximity to the warm start is what
                                   predicts quality -- an accidental control, not a designed one

Inputs : plots/continual_sxr_v2_seeds/seed*/continual_diagnostics.json
Outputs: artifacts/graphics/diagnostics/head_forgetting.{pdf,png}

Run under the local dev env (``.venv/bin/python``).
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
SEED_DIR = Path(os.environ.get("XFEL_RETRAIN_DIR", str(ROOT / "plots" / "continual_sxr_v2_seeds")))
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
SASE, XLEAP = "sase|SXR|SC", "xleap|SXR|SC"
SHORT = {SASE: "sase", XLEAP: "xleap"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "figure.dpi": 150,
    }
)


def collect() -> dict[tuple[str, str], list[float]]:
    """``(head, data_cell) -> [rmse per seed]`` from the mode-aware forgetting matrices."""
    files = sorted(SEED_DIR.glob("seed*/continual_diagnostics.json"))
    if not files:
        raise SystemExit(f"no diagnostics under {SEED_DIR}")
    out: dict[tuple[str, str], list[float]] = {}
    used = 0
    for path in files:
        matrix = (json.loads(path.read_text())["stream"]["regimes"]["mode-aware"] or {}).get(
            "forgetting"
        ) or {}
        if SASE not in matrix or XLEAP not in matrix:
            continue
        used += 1
        for head in (SASE, XLEAP):
            for data_cell in (SASE, XLEAP):
                out.setdefault((head, data_cell), []).append(float(matrix[head][data_cell]))
    if not used:
        raise SystemExit("no mode-aware forgetting matrices found")
    print(f"read {used} seed file(s) from {SEED_DIR.name}")
    return out


def figure(data: dict[tuple[str, str], list[float]]) -> None:
    heads = (SASE, XLEAP)
    grid = np.array([[np.median(data[(h, c)]) for c in heads] for h in heads])

    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8), gridspec_kw={"width_ratios": [1, 1.05]})

    ax = axes[0]
    im = ax.imshow(grid, cmap="RdYlGn_r", aspect="auto")
    for i in range(2):
        for j in range(2):
            own = i == j
            ax.text(
                j,
                i,
                f"{grid[i, j]:.3f}" + ("\n(own mode)" if own else ""),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold" if own else "normal",
                color=INK,
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{SHORT[c]} rows" for c in heads])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{SHORT[h]} head" for h in heads])
    ax.set_title(
        "Every head against every mode's holdout", fontsize=10, loc="left", fontweight="bold"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="RMSE")

    # The whole point is the left column: own-head vs other-head on sase rows, seed by seed, so the
    # reader can see it is not one lucky replication.
    ax = axes[1]
    own = np.asarray(data[(SASE, SASE)])
    other = np.asarray(data[(XLEAP, SASE)])
    order = np.argsort(own)[::-1]
    ys = np.arange(len(own))
    for y, i in zip(ys, order):
        ax.plot([other[i], own[i]], [y, y], color="#cccccc", lw=1.4, zorder=1)
    ax.scatter(
        other[order], ys, s=30, color="#15803d", zorder=2, label="xleap head (rarely retrained)"
    )
    ax.scatter(
        own[order], ys, s=30, color="#b91c1c", zorder=2, label="sase head (retrained constantly)"
    )
    ax.set_yticks(ys)
    ax.set_yticklabels([f"seed {i}" for i in order], fontsize=7.6)
    ax.set_xlabel("RMSE on sase holdout rows")
    ax.invert_yaxis()
    ax.grid(True, axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7.6, framealpha=0.92, loc="lower right")
    wins = int((other < own).sum())
    ax.set_title(
        f"The wrong head is better on sase in {wins}/{len(own)} seeds",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )

    fig.suptitle(
        "The head that gets retrained most is the one that ends up worst",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"head_forgetting.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'head_forgetting.pdf'}")

    for (head, cell), vals in sorted(data.items()):
        v = np.asarray(vals)
        print(
            f"  {SHORT[head]:<6} head on {SHORT[cell]:<6} rows: "
            f"median {np.median(v):.4f}  [{v.min():.4f}, {v.max():.4f}]"
        )
    rel = (np.median(own) - np.median(other)) / np.median(own)
    print(f"  >> on sase rows the xleap head wins {wins}/{len(own)} seeds, {rel:+.0%} median")
    o2, d2 = np.asarray(data[(XLEAP, XLEAP)]), np.asarray(data[(SASE, XLEAP)])
    print(f"  >> on xleap rows the correct head wins {int((o2 < d2).sum())}/{len(o2)} seeds")


def main() -> None:
    figure(collect())


if __name__ == "__main__":
    main()
