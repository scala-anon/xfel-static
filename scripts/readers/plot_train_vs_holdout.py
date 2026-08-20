"""D-1 (numeric half): train-block vs holdout error per regime and cell.

Answers the capacity question directly -- if a regime cannot fit the block it was trained on,
the network is underpowered or the inputs do not determine the target; if it fits the train
block and fails on the holdout, the loss is generalization across time, not capacity.

Inputs
------
- plots/continual_sxr_v2_gamma_grid_trainerr/*/gamma_grid_result.json
  The non-registered train-error rerun (same 20-task seed x stream-start shape).
  ``regimes.<name>.train_diagonal`` is the final post-stream model re-scored on the
  warm-start block; ``diagonal`` is the registered holdout number.
- plots/continual_sxr_v2_gamma_grid/verdict.txt
  Parsed only for the B6 reference baselines (rolling-mean and constant RMSE) so this script
  never hardcodes a number that lives somewhere else.

Outputs
-------
- artifacts/graphics/diagnostics/train_vs_holdout.{pdf,png}
- artifacts/reports/diagnostics/table_trainerr.tex
- the same table on stdout

Run under the local dev env (``.venv/bin/python``) -- it reads JSON only, no corpus needed.
"""

from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path.home() / "xfel"
TRAINERR_DIR = ROOT / "plots" / "continual_sxr_v2_gamma_grid_trainerr"
VERDICT = ROOT / "plots" / "continual_sxr_v2_gamma_grid" / "verdict.txt"
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"
TEX_OUT = ROOT / "artifacts" / "reports" / "diagnostics"

INK = "#1c1a17"
COLORS = {"frozen": "#2a78d6", "mode-blind": "#e8a33d", "mode-aware": "#b91c1c"}
REGIMES = ("frozen", "mode-blind", "mode-aware")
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

Stats = tuple[float, float, float]  # median, q1, q3


def med_iqr(vals: list[float]) -> Stats:
    ordered = sorted(vals)
    n = len(ordered)
    return st.median(ordered), ordered[n // 4], ordered[(3 * n) // 4]


def collect() -> dict[tuple[str, str], dict[str, list[float]]]:
    """Per (cell, regime): the train and holdout RMSE from every grid replication."""
    files = sorted(TRAINERR_DIR.glob("*/gamma_grid_result.json"))
    if not files:
        raise SystemExit(f"no train-error grid results under {TRAINERR_DIR}")
    acc: dict[tuple[str, str], dict[str, list[float]]] = {}
    absent = 0
    for path in files:
        result = json.loads(path.read_text())
        for grid_cell in result["grid_cells"]:
            for regime, payload in grid_cell["regimes"].items():
                train, hold = payload.get("train_diagonal"), payload["diagonal"]
                if not train:
                    absent += 1
                    continue
                for cell, hold_rmse in hold.items():
                    entry = acc.setdefault((cell, regime), {"train": [], "hold": []})
                    entry["hold"].append(float(hold_rmse))
                    if cell in train:
                        entry["train"].append(float(train[cell]))
    if absent:
        # Loud, not silent: a partly-collected grid must never read as a complete one.
        print(f"WARNING: {absent} regime entries carried no train_diagonal and were skipped")
    print(f"read {len(files)} grid results")
    return acc


def baselines() -> dict[str, dict[str, float]]:
    """B6 rolling-mean and constant RMSE per cell, parsed from the registered verdict."""
    if not VERDICT.exists():
        print(f"NOTE: {VERDICT} absent -- reference baselines omitted from the figure")
        return {}
    pattern = re.compile(r"(\S+\|\S+\|\S+)\s+baseline rollmean_RMSE=([\d.]+)\s+const_RMSE=([\d.]+)")
    return {
        m.group(1): {"rollmean": float(m.group(2)), "const": float(m.group(3))}
        for m in pattern.finditer(VERDICT.read_text())
    }


def figure(acc: dict[tuple[str, str], dict[str, list[float]]], base: dict) -> None:
    cells = [c for c in CELL_LABEL if any(k[0] == c for k in acc)]
    fig, axes = plt.subplots(len(cells), 1, figsize=(7.2, 4.6), sharex=True)
    axes = [axes] if len(cells) == 1 else list(axes)

    # Reserve a right-hand column for the gap labels so they never sit on top of a marker.
    # Scale to the plotted extents (IQR upper), NOT the raw max -- one blown-up mode-blind
    # replication reaches ~5.6 and would squash every other marker into the left edge.
    span = max(med_iqr(v[key])[2] for v in acc.values() for key in ("train", "hold") if v[key])
    xmax = span * 1.32

    for ax, cell in zip(axes, cells):
        for row, regime in enumerate(REGIMES):
            entry = acc.get((cell, regime))
            if not entry or not entry["train"]:
                continue
            tm, tq1, tq3 = med_iqr(entry["train"])
            hm, hq1, hq3 = med_iqr(entry["hold"])
            color = COLORS[regime]
            y = len(REGIMES) - 1 - row
            # The connector IS the finding: its length is the generalization gap.
            ax.plot(
                [tm, hm], [y, y], color=color, lw=2.0, alpha=0.55, zorder=2, solid_capstyle="round"
            )
            ax.plot([tq1, tq3], [y, y], color=color, lw=6, alpha=0.15, zorder=1)
            ax.plot([hq1, hq3], [y, y], color=color, lw=6, alpha=0.15, zorder=1)
            ax.scatter([tm], [y], s=58, facecolor="white", edgecolor=color, lw=1.8, zorder=3)
            ax.scatter([hm], [y], s=58, color=color, zorder=3)
            ax.text(
                xmax * 0.985,
                y,
                f"{hm - tm:+.3f}",
                va="center",
                ha="right",
                fontsize=8.5,
                color=color,
                fontweight="bold",
            )
        ax.text(
            xmax * 0.985,
            len(REGIMES) - 0.35,
            "gap",
            va="center",
            ha="right",
            fontsize=8,
            color=INK,
            style="italic",
        )

        # Stagger the two reference lines vertically -- on xleap they are 0.05 apart and their
        # labels overlapped when both sat at the same height.
        for name, style, label, va, yfrac in (
            ("rollmean", (0, (1, 2)), "42-min rolling mean", "bottom", -0.5),
            ("const", (0, (4, 3)), "constant predictor", "top", len(REGIMES) - 0.35),
        ):
            value = base.get(cell, {}).get(name)
            if value is None:
                continue
            ax.axvline(value, color=INK, lw=1.0, ls=style, alpha=0.75)
            ax.text(
                value,
                yfrac,
                f" {label}",
                fontsize=7.5,
                color=INK,
                va=va,
                ha="left",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
            )

        ax.set_yticks(range(len(REGIMES)))
        ax.set_yticklabels(list(REGIMES)[::-1])
        ax.set_ylim(-0.75, len(REGIMES) - 0.15)
        ax.set_xlim(0, xmax)
        ax.set_title(CELL_LABEL[cell], fontsize=10, loc="left")

    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=1.6,
            markersize=8,
            label="train block (rows it was fit on)",
        ),
        plt.Line2D(
            [], [], marker="o", ls="", color=INK, markersize=8, label="holdout (later in time)"
        ),
        plt.Line2D([], [], lw=6, color=INK, alpha=0.2, label="IQR over 20 replications"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.035),
    )
    axes[-1].set_xlabel("RMSE (scaled units; lower is better)")
    fig.suptitle(
        "The network fits what it trained on and loses it out of sample — "
        "the loss is generalization, not capacity",
        fontsize=10.5,
        y=0.99,
    )
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"train_vs_holdout.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'train_vs_holdout.pdf'}")


def table(acc: dict[tuple[str, str], dict[str, list[float]]], base: dict) -> None:
    rows: list[str] = []
    print(f"\n{'cell':<8}{'regime':<13}{'train':>22}{'holdout':>22}{'gap':>8}")
    for cell in CELL_LABEL:
        for regime in REGIMES:
            entry = acc.get((cell, regime))
            if not entry or not entry["train"]:
                continue
            tm, tq1, tq3 = med_iqr(entry["train"])
            hm, hq1, hq3 = med_iqr(entry["hold"])
            short = cell.split("|")[0]
            print(
                f"{short:<8}{regime:<13}"
                f"{f'{tm:.3f} [{tq1:.3f},{tq3:.3f}]':>22}"
                f"{f'{hm:.3f} [{hq1:.3f},{hq3:.3f}]':>22}{hm - tm:>+8.3f}"
            )
            rows.append(
                f"    \\texttt{{{short}}} & {regime} & "
                f"${tm:.3f}$ [{tq1:.3f}, {tq3:.3f}] & "
                f"${hm:.3f}$ [{hq1:.3f}, {hq3:.3f}] & ${hm - tm:+.3f}$ \\\\"
            )
    for cell, values in base.items():
        print(
            f"{cell.split('|')[0]:<8}{'(baselines)':<13}"
            f"const {values['const']:.3f}   rolling-mean {values['rollmean']:.3f}"
        )
    TEX_OUT.mkdir(parents=True, exist_ok=True)
    # \bottomrule closes the fragment (matching build_figs.py): \input leaves a trailing token
    # after the last \\, so a \bottomrule placed in the parent document lands in a non-empty row
    # and trips "Misplaced \noalign".
    (TEX_OUT / "table_trainerr.tex").write_text("\n".join(rows) + "\n\\bottomrule\n")
    print(f"\ntable  -> {TEX_OUT / 'table_trainerr.tex'}")


def main() -> None:
    acc = collect()
    base = baselines()
    figure(acc, base)
    table(acc, base)


if __name__ == "__main__":
    main()
