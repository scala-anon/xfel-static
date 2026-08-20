"""D-6 THE FIX: does judging a retrain against an OUT-OF-ERA reference repair the streaming loss?

The gate. Every window streamed is fed to a per-cell reservoir sampled uniformly over all rows seen
so far, so the reference spans eras instead of sitting inside the current one. A retrain is kept
only if the candidate beats the incumbent ON THAT RESERVOIR; otherwise the weights are restored
exactly. The served model becomes the best state seen rather than the last one.

Why this gate and no other -- each alternative was eliminated by measurement, not preference:
  D-6a  scoring on the window just fitted accepts ~everything (retrains really do improve it)
  D-1   scoring on the warm-start block alone rejects everything -> that is just the frozen regime
  D-6b  retraining less does not help; damage does not scale with retrain count
  D-6d  the EWC anchor is ~1.6e-4 of the task loss, so re-anchoring moves a term with no force

Reading the result. The comparison is against the REGISTERED grid at matched (seed, start), which
differs only in the two selection flags, so every pair is like-for-like:
  frozen must be byte-identical      -> the gate only touches regimes that retrain; this is the
                                        sanity check that the axis means what the caption says
  gated < registered on RMSE         -> the surviving repair does something
  gated < frozen                     -> adaptation finally pays for itself
  gated ~ registered                 -> the reservoir is not out-of-era enough, and the next move
                                        is to weight it away from the current era

Inputs : plots/continual_sxr_v2_gamma_grid_select/s*_f*/gamma_grid_result.json  (gated)
         plots/continual_sxr_v2_gamma_grid/s*_f*/gamma_grid_result.json         (registered)
Outputs: artifacts/graphics/diagnostics/selection_effect.{pdf,png}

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
SELECT = Path(
    os.environ.get("XFEL_SELECT_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid_select"))
)
GRID = Path(os.environ.get("XFEL_GRID_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid")))
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
SHORT = {"sase|SXR|SC": "sase", "xleap|SXR|SC": "xleap"}
ADAPTIVE = ("mode-blind", "mode-aware")
REG_COLOR = "#b91c1c"
SEL_COLOR = "#1d4ed8"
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


def load(root: Path) -> dict[tuple[int, float], dict]:
    """``(seed, start_fraction) -> {regime: dump}`` for one grid directory."""
    out: dict[tuple[int, float], dict] = {}
    for path in sorted(root.glob("s*_f*/gamma_grid_result.json")):
        cell = json.loads(path.read_text())["grid_cells"][0]
        out[(int(cell["seed"]), float(cell["start_fraction"]))] = cell["regimes"]
    return out


def _median(values: list[float]) -> float:
    return float(np.median(values))


def slopegraph(ax: plt.Axes, sel: dict, reg: dict, cell: str) -> None:
    """One paired line per grid cell: registered RMSE on the left, gated on the right."""
    keys = sorted(set(sel) & set(reg))
    frozen = _median([sel[k]["frozen"]["diagonal"][cell] for k in keys])

    for col, regime in enumerate(ADAPTIVE):
        x0, x1 = col * 2.0, col * 2.0 + 0.9
        before = [reg[k][regime]["diagonal"][cell] for k in keys]
        after = [sel[k][regime]["diagonal"][cell] for k in keys]
        for b, a in zip(before, after, strict=True):
            ax.plot(
                [x0, x1],
                [b, a],
                color="#9ca3af" if a >= b else SEL_COLOR,
                lw=0.7,
                alpha=0.55,
                zorder=1,
            )
        ax.scatter([x0] * len(before), before, s=14, color=REG_COLOR, zorder=3, linewidths=0)
        ax.scatter([x1] * len(after), after, s=14, color=SEL_COLOR, zorder=3, linewidths=0)
        mb, ma = _median(before), _median(after)
        ax.plot([x0 - 0.28, x0 + 0.28], [mb, mb], color=REG_COLOR, lw=2.2, zorder=4)
        ax.plot([x1 - 0.28, x1 + 0.28], [ma, ma], color=SEL_COLOR, lw=2.2, zorder=4)
        ax.annotate(
            f"{mb:.3f}",
            (x0, mb),
            textcoords="offset points",
            xytext=(-4, 7),
            ha="right",
            fontsize=8,
            color=REG_COLOR,
            fontweight="bold",
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
            zorder=6,
        )
        ax.annotate(
            f"{ma:.3f}",
            (x1, ma),
            textcoords="offset points",
            xytext=(5, -13),
            ha="left",
            fontsize=8,
            color=SEL_COLOR,
            fontweight="bold",
            bbox={"fc": "white", "ec": "none", "pad": 1.0},
            zorder=6,
        )

    ax.axhline(frozen, color=INK, ls="--", lw=1.0, zorder=2)
    ax.annotate(
        f"frozen {frozen:.3f}",
        (-0.5, frozen),
        textcoords="offset points",
        xytext=(0, 4),
        ha="left",
        fontsize=7.5,
        color=INK,
        bbox={"fc": "white", "ec": "none", "pad": 1.0},
        zorder=5,
    )
    ax.set_yscale("log")
    ax.set_xticks([0.45, 2.45])
    ax.set_xticklabels(["mode-blind", "mode-aware"])
    ax.set_xlim(-0.55, 3.45)
    ax.set_ylabel("holdout RMSE (scaled, log)")
    ax.set_title(f"{SHORT[cell]} — registered → out-of-era gate", fontsize=9.5, color=INK)
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def acceptance(ax: plt.Axes, sel: dict) -> None:
    """How often the gate keeps a retrain, by stream start -- the gate's own behaviour."""
    starts = sorted({k[1] for k in sel})
    width = 0.38
    for off, regime in zip((-width / 2, width / 2), ADAPTIVE, strict=True):
        rates, xs = [], []
        for i, start in enumerate(starts):
            flags = [
                bool(f)
                for k in sel
                if k[1] == start
                for f in sel[k][regime]["trace"]["selection_accepted"]
            ]
            rates.append(100.0 * sum(flags) / max(1, len(flags)))
            xs.append(i + off)
        ax.bar(
            xs,
            rates,
            width=width,
            color=SEL_COLOR if regime == "mode-aware" else "#93c5fd",
            label=regime,
            edgecolor="white",
            linewidth=0.5,
        )
        for x, r in zip(xs, rates, strict=True):
            ax.annotate(
                f"{r:.0f}%",
                (x, r),
                textcoords="offset points",
                xytext=(0, 2),
                ha="center",
                fontsize=7.5,
                color=INK,
            )
    ax.set_xticks(range(len(starts)))
    ax.set_xticklabels([f"{s:g}" for s in starts])
    ax.set_xlabel("stream start (fraction of corpus)")
    ax.set_ylabel("retrains kept (%)")
    ax.set_title("the gate rejects most retrains", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def calibration(ax: plt.Axes, sel: dict, reg: dict) -> None:
    """80% interval coverage before and after the gate -- nominal 0.80 drawn."""
    keys = sorted(set(sel) & set(reg))
    labels, before, after = [], [], []
    for cell in CELLS:
        for regime in ADAPTIVE:
            labels.append(f"{SHORT[cell]}\n{regime.replace('mode-', '')}")
            before.append(
                _median([reg[k][regime]["gamma_diag"][cell]["coverage"][7] for k in keys])
            )
            after.append(_median([sel[k][regime]["gamma_diag"][cell]["coverage"][7] for k in keys]))
    idx = np.arange(len(labels))
    width = 0.38
    ax.bar(idx - width / 2, before, width, color=REG_COLOR, label="registered", edgecolor="white")
    ax.bar(idx + width / 2, after, width, color=SEL_COLOR, label="gated", edgecolor="white")
    ax.axhline(0.80, color=INK, ls="--", lw=1.0)
    ax.annotate(
        "nominal 0.80",
        (len(labels) - 0.5, 0.80),
        textcoords="offset points",
        xytext=(-2, 3),
        ha="right",
        fontsize=7.5,
        color=INK,
        bbox={"fc": "white", "ec": "none", "pad": 1.0},
    )
    ax.set_xticks(idx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("80% interval coverage")
    ax.set_ylim(0, 0.95)
    ax.set_title("calibration improves on every adaptive arm", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color="#e5e7eb", lw=0.6)
    ax.set_axisbelow(True)


def figure(sel: dict, reg: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    slopegraph(axes[0][0], sel, reg, CELLS[0])
    slopegraph(axes[0][1], sel, reg, CELLS[1])
    acceptance(axes[1][0], sel)
    calibration(axes[1][1], sel, reg)

    fig.suptitle(
        "D-6: gating each retrain on an out-of-era reservoir",
        fontsize=11.5,
        color=INK,
        y=0.985,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.965))
    fig.text(
        0.5,
        0.028,
        "Paired by (seed, stream start); only the two selection flags differ, so every line is "
        "like-for-like. Blue lines improved, grey worsened.",
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    fig.text(
        0.5,
        0.008,
        "frozen never retrains, so the gate cannot touch it — its diagonals are byte-identical to "
        "the registered grid, which is what makes this comparison readable.",
        ha="center",
        fontsize=7.5,
        color="#555555",
    )
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"selection_effect.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {FIG_OUT / 'selection_effect.pdf'}")


def table(sel: dict, reg: dict) -> None:
    """The head-to-head numbers the figure is drawn from."""
    keys = sorted(set(sel) & set(reg))
    print(f"\ngrid cells matched: {len(keys)}/20\n")

    for cell in CELLS:
        frozen_sel = [sel[k]["frozen"]["diagonal"][cell] for k in keys]
        frozen_reg = [reg[k]["frozen"]["diagonal"][cell] for k in keys]
        identical = all(abs(a - b) == 0.0 for a, b in zip(frozen_sel, frozen_reg, strict=True))
        print(f"=== {SHORT[cell]}   [frozen byte-identical: {'OK' if identical else 'MISMATCH'}]")
        fz = _median(frozen_sel)
        print(
            f"  {'regime':<11} {'registered':>10} {'gated':>10} {'delta':>8}  {'<reg':>5} {'<frozen':>7}"
        )
        print(f"  {'frozen':<11} {fz:10.4f} {fz:10.4f} {0.0:+8.4f}  {'--':>5} {'--':>7}")
        for regime in ADAPTIVE:
            b = [reg[k][regime]["diagonal"][cell] for k in keys]
            a = [sel[k][regime]["diagonal"][cell] for k in keys]
            win_reg = sum(1 for x, y in zip(a, b, strict=True) if x < y)
            win_fz = sum(
                1 for k, x in zip(keys, a, strict=True) if x < sel[k]["frozen"]["diagonal"][cell]
            )
            print(
                f"  {regime:<11} {_median(b):10.4f} {_median(a):10.4f} "
                f"{_median(a) - _median(b):+8.4f}  {win_reg:2d}/20 {win_fz:4d}/20"
            )
        for regime in ADAPTIVE:
            b = [reg[k][regime]["gamma_diag"][cell]["crps_skill"] for k in keys]
            a = [sel[k][regime]["gamma_diag"][cell]["crps_skill"] for k in keys]
            print(
                f"    CRPS skill {regime:<11} {_median(b):+7.3f} -> {_median(a):+7.3f}"
                f"   worst cell {min(b):+8.2f} -> {min(a):+7.2f}"
            )
        print()

    kept = [
        bool(f) for k in keys for r in ADAPTIVE for f in sel[k][r]["trace"]["selection_accepted"]
    ]
    print(f"gate acceptance: {sum(kept)}/{len(kept)} = {100.0 * sum(kept) / len(kept):.1f}% kept")
    for regime in ADAPTIVE:
        att_sel = sum(sel[k][regime]["n_retrains"] for k in keys)
        att_reg = sum(reg[k][regime]["n_retrains"] for k in keys)
        print(
            f"  {regime:<11} drift events {att_reg} (registered) -> {att_sel} (gated): a rejected "
            "retrain restores the weights, so the same unresolved spike re-fires the detector"
        )


def main() -> None:
    sel, reg = load(SELECT), load(GRID)
    if not sel:
        raise SystemExit(f"no gated results under {SELECT}")
    table(sel, reg)
    figure(sel, reg)


if __name__ == "__main__":
    main()
