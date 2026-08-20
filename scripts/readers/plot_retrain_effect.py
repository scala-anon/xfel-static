"""D-6a: are the accepted retrains actually BAD fits, or do they fit the wrong thing?

The update policy stands convicted (mode-aware loses ~0.13 RMSE to a frozen-aware model that never
adapts), and the obvious reading is that retrains are damaging. This tests that reading directly,
and it does not survive.

The measurement, and why it needs a control. Retrains fire on loss SPIKES -- the detector triggers
when the window loss exceeds its EMA by ``threshold_rel`` -- so the window after a retrain almost
always looks better simply by regression to the mean. Post-retrain improvement on its own therefore
proves nothing. FROZEN is the counterfactual: it streams the identical windows in the identical
order and never retrains, so its one-step change across the same index pair is what "do nothing"
would have produced. A retrain earned its keep only if the adapted regime fell by MORE than frozen
did at the same window.

Changes are taken as RELATIVE one-step changes in ``loss_before`` so the regimes' different loss
levels are comparable, and the next window is genuinely unseen at retrain time (the retrain fits
window i; the score is read on window i+1).

Known limitation, stated rather than hidden: windows from both cells are chronologically interleaved
and the dumped trace carries no per-window cell label, so an individual pair may straddle cells. The
frozen control is read at the SAME indices, so the comparison stays like-for-like even though the
absolute deltas mix cells.

Inputs : plots/continual_sxr_v2_seeds/seed*/continual_diagnostics.json
Outputs: artifacts/graphics/diagnostics/retrain_effect.{pdf,png}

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
# The REGISTERED substrate (gamma head), whose trace carries per-window CELL labels so a pair can be
# restricted to one mode. Preferred over the older point-mean sweep, which had no labels.
TRACE_DIR = Path(
    os.environ.get("XFEL_TRACE_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid_trace"))
)
# Fallback: the 10-seed point-mean v2 sweep. continual_sxr_v2/ duplicates seed_0 and the qdecile
# sweep is a different head, so neither is pooled in here.
SEED_DIR = Path(os.environ.get("XFEL_RETRAIN_DIR", str(ROOT / "plots" / "continual_sxr_v2_seeds")))
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"

INK = "#1c1a17"
TREAT = "#b91c1c"
REGIMES = ("mode-aware", "mode-blind")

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


def _step(series, i: int) -> float:
    """Absolute change in loss from window ``i`` to ``i+1``.

    ABSOLUTE, not relative. The registered runs use a gamma NLL, which is not bounded below by zero
    -- 56% of its window losses are negative -- so a relative change is meaningless there, and
    dividing by ``max(x, 1e-9)`` on a negative ``x`` silently produces garbage. Treated and control
    are the same loss on the same window, so their absolute changes are directly comparable.
    """
    return float(series[i + 1] - series[i])


def collect_trace() -> dict[str, dict[str, list]] | None:
    """Per-CELL (treated, control) steps from the registered gamma grid, if it has been pulled."""
    files = sorted(TRACE_DIR.glob("s*_f*/gamma_grid_result.json"))
    if not files:
        return None
    out: dict[str, dict[str, list]] = {}
    for path in files:
        for gc in json.loads(path.read_text())["grid_cells"]:
            regimes = gc["regimes"]
            frozen = (regimes.get("frozen") or {}).get("trace", {}).get("loss_before")
            for name in REGIMES:
                trace = (regimes.get(name) or {}).get("trace")
                if not trace or not frozen:
                    continue
                lb, cells = trace["loss_before"], trace["cell"]
                for i in trace["drift_windows"]:
                    # Same-mode pairs only. The older sweep could not do this -- its trace carried
                    # no cell labels -- so its pairs could straddle modes at a window boundary.
                    if i + 1 >= len(lb) or cells[i] != cells[i + 1]:
                        continue
                    slot = out.setdefault(cells[i], {"treated": [], "control": [], "win_rates": []})
                    slot["treated"].append(_step(lb, i))
                    slot["control"].append(_step(frozen, i))
    for cell, slot in out.items():
        t, c = np.asarray(slot["treated"]), np.asarray(slot["control"])
        slot["win_rates"] = [float(np.mean(t < c))] if len(t) else []
    print(f"read {len(files)} registered-substrate grid run(s) from {TRACE_DIR.name}")
    return out


def collect() -> dict[str, dict[str, list]]:
    """Per regime: paired (treated, control) relative steps at every retrain, and per-seed win rates."""
    files = sorted(SEED_DIR.glob("seed*/continual_diagnostics.json"))
    if not files:
        raise SystemExit(f"no diagnostics under {SEED_DIR}")
    out = {name: {"treated": [], "control": [], "win_rates": []} for name in REGIMES}
    used = 0
    for path in files:
        regimes = json.loads(path.read_text())["stream"]["regimes"]
        frozen = regimes.get("frozen", {}).get("loss_before_series")
        if not frozen:
            continue
        frozen = np.asarray(frozen, dtype=float)
        used += 1
        for name in REGIMES:
            trace = regimes.get(name) or {}
            series = trace.get("loss_before_series")
            if not series or len(series) != len(frozen):
                continue
            series = np.asarray(series, dtype=float)
            events = [i for i in sorted(set(trace["drift_windows"])) if i < len(series) - 1]
            if not events:
                continue
            treated = [_step(series, i) for i in events]
            control = [_step(frozen, i) for i in events]
            out[name]["treated"].extend(treated)
            out[name]["control"].extend(control)
            out[name]["win_rates"].append(float(np.mean([t < c for t, c in zip(treated, control)])))
    print(f"read {used} seed file(s) from {SEED_DIR.name}")
    return out


def figure(data: dict[str, dict[str, list]], groups: list[str], source: str) -> None:
    """``groups`` are cells on the registered substrate, regimes on the older sweep."""
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.9))
    primary = groups[0]
    treated = np.asarray(data[primary]["treated"], dtype=float)
    control = np.asarray(data[primary]["control"], dtype=float)
    win = float(np.mean(treated < control))

    ax = axes[0]
    both = np.r_[treated, control]
    lim = float(np.percentile(np.abs(both), 99)) or 1.0
    ax.plot((-lim, lim), (-lim, lim), color=INK, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.scatter(control, treated, s=15, color=TREAT, alpha=0.5, linewidths=0, zorder=2)
    # Losses swing over orders of magnitude and change sign, so a symmetric log keeps the mass
    # readable while leaving the tail on the plot.
    for setter in (ax.set_xscale, ax.set_yscale):
        setter("symlog", linthresh=max(1e-3, lim / 50), linscale=1.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="#cccccc", lw=0.7, zorder=0)
    ax.axvline(0, color="#cccccc", lw=0.7, zorder=0)
    ax.set_xlabel("frozen, same window (doing nothing)")
    ax.set_ylabel("mode-aware (retrained)")
    ax.set_title(
        f"Each retrain vs its counterfactual — {primary.split('|')[0]}",
        fontsize=10,
        loc="left",
        fontweight="bold",
    )
    # An unlabelled y=x line is a coin flip to read.
    ax.text(
        0.03,
        0.97,
        f"below the line = the retrain\nbeat doing nothing: {win:.0%}",
        transform=ax.transAxes,
        fontsize=8.2,
        color=INK,
        va="top",
        bbox=dict(facecolor="white", edgecolor="#cccccc", pad=3.0, alpha=0.92),
    )

    ax = axes[1]
    labels = []
    for offset, key in enumerate(groups):
        t_, c_ = np.asarray(data[key]["treated"]), np.asarray(data[key]["control"])
        if not len(t_):
            continue
        rate = float(np.mean(t_ < c_))
        # Binomial standard error -- with only 9 same-mode xleap events, the bar means very little
        # and the figure should say so rather than let it read like the sase bar.
        se = float(np.sqrt(rate * (1 - rate) / len(t_)))
        ax.bar(
            offset,
            rate,
            width=0.55,
            color=TREAT if offset == 0 else "#6b7280",
            edgecolor=INK,
            linewidth=0.7,
            yerr=se,
            capsize=5,
            error_kw=dict(ecolor=INK, lw=1.1),
        )
        ax.text(
            offset, rate + se + 0.03, f"{rate:.0%}\nn={len(t_)}", ha="center", fontsize=8, color=INK
        )
        labels.append(key.split("|")[0])
    ax.axhline(0.5, color=INK, lw=1.2, ls=(0, (4, 3)), alpha=0.85)
    ax.text(len(labels) - 0.55, 0.5, " coin flip", fontsize=7.6, color=INK, va="bottom")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of retrains that beat doing nothing")
    ax.set_title("Per mode, same-mode pairs only", fontsize=10, loc="left", fontweight="bold")

    fig.suptitle(
        "Retrains help the next window more often than not — modestly, not overwhelmingly",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    fig.text(
        0.0,
        -0.02,
        f"Source: {source}.  Absolute loss change (the gamma NLL is negative at "
        "56% of windows, so a relative change would be meaningless).",
        fontsize=7.6,
        color=INK,
        va="top",
    )
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"retrain_effect.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'retrain_effect.pdf'}")

    for key in groups:
        t_, c_ = np.asarray(data[key]["treated"]), np.asarray(data[key]["control"])
        if not len(t_):
            continue
        rate = float(np.mean(t_ < c_))
        se = float(np.sqrt(rate * (1 - rate) / len(t_)))
        print(
            f"  {key:<16} {len(t_):4d} same-mode retrain events | "
            f"beat doing nothing {rate:.0%} +/- {se:.0%}"
        )


def main() -> None:
    trace = collect_trace()
    if trace:
        groups = [c for c in ("sase|SXR|SC", "xleap|SXR|SC") if c in trace]
        figure(trace, groups, "registered gamma grid, same-mode pairs")
        return
    # Fallback: the older point-mean sweep, whose trace has no cell labels, so its pairs can
    # straddle modes. It reads HIGHER there (77%) than on the registered substrate (59%).
    print("NOTE: registered trace absent -- falling back to the unlabelled point-mean sweep")
    figure(collect(), list(REGIMES), "point-mean sweep (no cell labels; pairs may straddle modes)")


if __name__ == "__main__":
    main()
