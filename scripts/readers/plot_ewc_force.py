"""D-6d: does the EWC anchor exert any force, and do the earlier findings hold on this substrate?

Reads the instrumented gamma-grid rerun. Three jobs, in order of what blocks what:

1. INTEGRITY. The rerun changed only additive dumps, so every diagonal must come back identical to
   the registered grid. If it does not, the instrumentation is not inert and nothing below is
   trustworthy -- that check runs first and says so loudly.

2. THE EWC RATIO -- the question that decides whether an anchor fix is worth building. EWC adds
   ``½ λ Σ F (θ-θ*)²`` to the task loss. It can only anchor anything if it is COMPARABLE to that
   loss; if it sits orders of magnitude below, the penalty is decorative and re-anchoring it to the
   warm start rearranges a term with no force. ``lcl.ewc_lambda`` defaults to 1000, but the Fisher
   scale on this stream has never been measured, so the product is genuinely unknown.

3. D-6a AND D-6c ON THE REGISTERED SUBSTRATE. Both were measured on an older point-mean sweep with a
   different output head, because the grid wrote no trace. The trace now carries per-window CELL
   labels, so the retrain effect can finally be split by mode instead of read off an interleave.

Inputs : plots/continual_sxr_v2_gamma_grid_trace/s*_f*/gamma_grid_result.json
         plots/continual_sxr_v2_gamma_grid/s*_f*/gamma_grid_result.json   (integrity check)
Outputs: artifacts/graphics/diagnostics/ewc_force.{pdf,png}

Run under the local dev env (``.venv/bin/python``) after pulling the rerun.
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
TRACE_DIR = Path(
    os.environ.get("XFEL_TRACE_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid_trace"))
)
REF_DIR = ROOT / "plots" / "continual_sxr_v2_gamma_grid"
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
REGIMES = ("mode-blind", "mode-aware")
SHORT = {"sase|SXR|SC": "sase", "xleap|SXR|SC": "xleap"}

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


def _cells(root: Path) -> dict[tuple[int, float, str, str], float]:
    """``(seed, start, regime, cell) -> diagonal RMSE`` for every grid cell under ``root``."""
    out: dict[tuple[int, float, str, str], float] = {}
    for path in sorted(root.glob("s*_f*/gamma_grid_result.json")):
        for gc in json.loads(path.read_text())["grid_cells"]:
            for regime, r in gc["regimes"].items():
                for cell, v in r["diagonal"].items():
                    out[(int(gc["seed"]), float(gc["start_fraction"]), regime, cell)] = float(v)
    return out


def integrity() -> None:
    """The rerun must reproduce the registered diagonals exactly; only dumps were added."""
    if not REF_DIR.exists():
        print("NOTE: registered grid absent -- integrity check skipped")
        return
    new, ref = _cells(TRACE_DIR), _cells(REF_DIR)
    shared = sorted(set(new) & set(ref))
    if not shared:
        print("WARNING: no overlapping grid cells -- integrity check skipped")
        return
    diffs = [(k, new[k] - ref[k]) for k in shared if new[k] != ref[k]]
    if not diffs:
        print(f"INTEGRITY OK: all {len(shared)} diagonals identical to the registered grid")
        return
    worst = max(abs(d) for _, d in diffs)
    print(
        f"!!! INTEGRITY FAILED: {len(diffs)}/{len(shared)} diagonals differ (worst {worst:.3e}).\n"
        "    The instrumentation is NOT inert -- do not trust the analyses below until this is "
        "explained."
    )
    for k, d in diffs[:5]:
        print(f"      seed={k[0]} start={k[1]} {k[2]} {SHORT.get(k[3], k[3])}: {d:+.3e}")


def collect() -> tuple[dict[str, list[float]], dict[str, dict[str, list]]]:
    """EWC penalty/task-loss pairs per regime, and per-cell retrain-vs-control steps."""
    files = sorted(TRACE_DIR.glob("s*_f*/gamma_grid_result.json"))
    if not files:
        raise SystemExit(
            f"no instrumented grid JSONs under {TRACE_DIR} -- submit "
            "scripts/continual_sxr_v2_gamma_grid_trace_array.sbatch and pull the results first"
        )
    ratios: dict[str, list[float]] = defaultdict(list)
    effect: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for path in files:
        for gc in json.loads(path.read_text())["grid_cells"]:
            regimes = gc["regimes"]
            frozen = regimes.get("frozen", {}).get("trace", {}).get("loss_before")
            for name in REGIMES:
                trace = regimes.get(name, {}).get("trace")
                if not trace:
                    continue
                for task, pen in zip(trace["retrain_task_loss"], trace["retrain_ewc_penalty"]):
                    # The task loss here is a gamma NLL, which is NOT bounded below by zero -- on
                    # this stream it is negative at many retrains. A signed ratio is meaningless
                    # then (and a `task > 0` filter would silently drop those retrains, biasing the
                    # answer toward whichever windows happened to have positive loss). What the
                    # question actually asks is whether the anchor is comparable in MAGNITUDE to
                    # the term it is added to, so compare absolute values.
                    if abs(task) > 1e-12:
                        ratios[name].append(abs(pen) / abs(task))
                if not frozen or len(frozen) != len(trace["loss_before"]):
                    continue
                # Per-cell now that the trace labels every window: a pair is only meaningful when
                # window i and i+1 belong to the SAME mode, which the old interleaved trace could
                # not tell us.
                lb, cells = trace["loss_before"], trace["cell"]
                for i in trace["drift_windows"]:
                    if i + 1 >= len(lb) or cells[i] != cells[i + 1]:
                        continue
                    rel = (lb[i + 1] - lb[i]) / max(lb[i], 1e-9)
                    ctl = (frozen[i + 1] - frozen[i]) / max(frozen[i], 1e-9)
                    effect[name][cells[i]].append((rel, ctl))
    print(f"read {len(files)} instrumented grid run(s)")
    return ratios, effect


def figure(ratios: dict[str, list[float]], effect: dict[str, dict[str, list]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9))

    ax = axes[0]
    for offset, name in enumerate(REGIMES):
        vals = np.asarray(ratios.get(name, []), dtype=float)
        if not len(vals):
            continue
        jitter = np.linspace(-0.16, 0.16, len(vals))
        ax.scatter(
            offset + jitter,
            np.maximum(vals, 1e-12),
            s=13,
            color="#2a78d6",
            alpha=0.55,
            linewidths=0,
        )
        ax.hlines(np.median(vals), offset - 0.3, offset + 0.3, color=INK, lw=1.8)
    ax.set_yscale("log")
    # 1.0 = the anchor is as strong as the thing it is anchoring against.
    ax.axhline(1.0, color="#b91c1c", lw=1.2, ls=(0, (4, 3)))
    ax.text(
        1.45, 1.0, " penalty = task loss", fontsize=7.6, color="#b91c1c", va="bottom", ha="right"
    )
    ax.set_xticks(range(len(REGIMES)))
    ax.set_xticklabels(list(REGIMES))
    ax.set_xlim(-0.5, len(REGIMES) - 0.5)
    ax.set_ylabel("|EWC penalty| ÷ |task loss|")
    ax.set_title("Does the anchor pull at all?", fontsize=10, loc="left", fontweight="bold")

    ax = axes[1]
    labels, wins, counts = [], [], []
    for name in REGIMES:
        for cell, pairs in sorted(effect.get(name, {}).items()):
            if len(pairs) < 3:
                continue
            arr = np.asarray(pairs, dtype=float)
            labels.append(f"{name}\n{SHORT.get(cell, cell)}")
            wins.append(float(np.mean(arr[:, 0] < arr[:, 1])))
            counts.append(len(arr))
    if labels:
        xs = np.arange(len(labels))
        ax.bar(xs, wins, width=0.6, color="#b91c1c", edgecolor=INK, linewidth=0.7)
        for x, w, n in zip(xs, wins, counts):
            ax.text(x, w + 0.02, f"{w:.0%}\nn={n}", ha="center", fontsize=7.8, color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0.5, color=INK, lw=1.0, ls=(0, (4, 3)), alpha=0.75)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("share of retrains that beat doing nothing")
    ax.set_title("D-6a, now split per mode", fontsize=10, loc="left", fontweight="bold")

    fig.suptitle(
        "EWC anchor strength, and the retrain effect on the registered substrate",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"ewc_force.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'ewc_force.pdf'}")

    for name in REGIMES:
        vals = np.asarray(ratios.get(name, []), dtype=float)
        if not len(vals):
            continue
        med = float(np.median(vals))
        verdict = (
            "NEGLIGIBLE -- an anchor fix is not worth building"
            if med < 0.01
            else "comparable -- the anchor is a real term"
        )
        print(
            f"  {name:<11} |EWC|/|task| median {med:.3e} over {len(vals)} retrains "
            f"[{vals.min():.1e}, {vals.max():.1e}] -> {verdict}"
        )


def main() -> None:
    integrity()
    figure(*collect())


if __name__ == "__main__":
    main()
