"""D-6e figure: holdout error over the course of the stream, with the retrains marked.

Answers the question that decides which repair gets built:

  ACCUMULATION -> the curve climbs and stays up. Each retrain leaves a permanent mark, the final
                  model is the worst one, and the repair is an ANCHOR that holds the weights near a
                  known-good state.
  WANDERING    -> the curve moves up and down and the ending is unremarkable among the points
                  visited. Nothing is permanently destroyed; we simply report wherever we stopped.
                  The repair is then SELECTION -- keep the best state seen, judged against an
                  out-of-era reference -- and an anchor would be aimed at the wrong failure.

The discriminator drawn on the figure is deliberately blunt: where does the FINAL error sit in the
distribution of everything the run passed through? Near the top means the ending was unlucky rather
than inevitable, and the gap between "best seen" and "final" is exactly what a selection rule could
have recovered.

Inputs : plots/holdout_trajectory/trajectory_seed*_f*.json
Outputs: artifacts/graphics/diagnostics/holdout_trajectory.{pdf,png}

Run under the local dev env (``.venv/bin/python``) after pulling the probe output.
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
TRAJ_DIR = Path(os.environ.get("XFEL_TRAJ_DIR", str(ROOT / "plots" / "holdout_trajectory")))
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
LINE = "#b91c1c"
CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
SHORT = {"sase|SXR|SC": "sase (dominant)", "xleap|SXR|SC": "xleap (rare)"}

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


def collect() -> list[dict]:
    files = sorted(TRAJ_DIR.glob("trajectory_seed*_f*.json"))
    if not files:
        raise SystemExit(
            f"no trajectories under {TRAJ_DIR} -- submit "
            "scripts/probe_holdout_trajectory_array.sbatch and pull the results first"
        )
    runs = [json.loads(p.read_text()) for p in files]
    print(f"read {len(runs)} trajectory file(s): " + ", ".join(p.name for p in files))
    return sorted(runs, key=lambda r: r["start_fraction"])


def figure(runs: list[dict]) -> None:
    cells = [c for c in CELLS if c in runs[0]["final_diagonal"]]
    fig, axes = plt.subplots(
        len(cells), 1, figsize=(7.8, 3.1 * len(cells)), sharex=False, squeeze=False
    )

    verdicts = []
    for row, cell in enumerate(cells):
        ax = axes[row][0]
        for run in runs:
            traj = run["trajectory"]
            xs = [t["n_retrains"] for t in traj]
            ys = [t["diagonal"][cell] for t in traj]
            label = f"stream start {run['start_fraction']:.0%}"
            (line,) = ax.plot(xs, ys, lw=1.5, marker="o", ms=3.2, alpha=0.9, label=label)
            # Mark the warm start and the ending: the whole question is where the ending sits
            # relative to everything the run passed through.
            ax.scatter(
                [xs[0]],
                [ys[0]],
                s=52,
                facecolor="white",
                edgecolor=line.get_color(),
                zorder=4,
                linewidths=1.5,
            )
            ax.scatter([xs[-1]], [ys[-1]], s=52, color=line.get_color(), marker="X", zorder=4)

            arr = np.asarray(ys, dtype=float)
            steps = np.diff(arr)
            verdicts.append(
                {
                    "cell": cell,
                    "start": run["start_fraction"],
                    "warm": arr[0],
                    "best": arr.min(),
                    "final": arr[-1],
                    # Where the ending sits among everything visited.
                    "pct": float((arr <= arr[-1]).mean()),
                    # Monotone? (share of steps that go up) and trending? (rank of error vs time)
                    "frac_up": float((steps > 0).mean()) if len(steps) else float("nan"),
                    "rho": (
                        float(np.corrcoef(np.arange(len(arr)), arr)[0, 1]) if len(arr) > 2 else 0.0
                    ),
                    "moving": bool(np.ptp(arr) > 1e-9),
                }
            )

        ax.set_ylabel("holdout RMSE (scaled)")
        ax.set_title(SHORT[cell], fontsize=10, loc="left", fontweight="bold")
        if row == 0:
            ax.legend(fontsize=7.8, framealpha=0.92, loc="best")
        ax.set_xlabel("retrains completed")

    # Three-way, not binary: the first run of this probe showed a real upward TREND carried by a
    # trajectory that is nowhere near monotone (only ~45% of steps rise, and the model recovers to
    # near its warm start repeatedly). Calling that "accumulation" would imply each retrain leaves a
    # permanent mark, which the recoveries disprove; calling it "wandering" would hide the drift.
    # Series that never move (a cell whose head is almost never retrained) carry no shape and are
    # excluded rather than counted as a degenerate 100%.
    sase = [v for v in verdicts if v["cell"] == CELLS[0] and v["moving"]] or verdicts
    med_pct = float(np.median([v["pct"] for v in sase]))
    med_up = float(np.median([v["frac_up"] for v in sase]))
    med_rho = float(np.median([v["rho"] for v in sase]))
    recoverable = float(np.median([v["final"] - v["best"] for v in sase]))
    if med_up > 0.8:
        shape = "MONOTONE ACCUMULATION: every retrain leaves a permanent mark"
    elif med_rho > 0.2 and med_pct > 0.7:
        shape = "WANDERS, BUT DRIFTS UPWARD — and the ending lands in the bad tail"
    else:
        shape = "WANDERING: the ending is unremarkable among the states visited"
    fig.suptitle(
        f"Holdout error during the stream — {shape}",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    fig.text(
        0.0,
        -0.02,
        f"Open circle = warm start (zero adaptation);  X = final model, the only point any reported "
        f"number has ever used.\nOn {SHORT[CELLS[0]].split(' ')[0]}: only {med_up:.0%} of steps go "
        f"up (so the damage is NOT permanent — the model recovers), yet error trends upward "
        f"(r={med_rho:+.2f}) and the ending is worse than {med_pct:.0%} of states visited.\n"
        f"Keeping the best state seen would have recovered {recoverable:.3f} RMSE.",
        fontsize=7.6,
        color=INK,
        va="top",
        linespacing=1.5,
    )
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"holdout_trajectory.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'holdout_trajectory.pdf'}")

    for v in verdicts:
        flat = "" if v["moving"] else "  [FLAT -- head barely retrained, no shape to read]"
        print(
            f"  {v['cell']:<16} start {v['start']:.0%} | warm {v['warm']:.4f} -> final "
            f"{v['final']:.4f} | best seen {v['best']:.4f} | worse than {v['pct']:.0%} of visited "
            f"| steps up {v['frac_up']:.0%} | trend r={v['rho']:+.2f} | "
            f"recoverable {v['final'] - v['best']:+.4f}{flat}"
        )
    print(f"\n  VERDICT: {shape}")


def main() -> None:
    figure(collect())


if __name__ == "__main__":
    main()
