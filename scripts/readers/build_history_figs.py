"""Figures for ``artifacts/reports/history/project-history.md``.

WHY THIS SCRIPT EXISTS. The history document is a causal narrative, not a results dump, so its
figures have to carry *arguments*, not tables: which explanations were eliminated and by what test,
which claims died and what replaced them, and what the one surviving positive claim measures. Each
figure below has exactly one message, stated in its caption in the document.

SOURCES. Numbers are read from the run dumps where a dump exists and hard-coded (with the source
named beside the constant) where the number lives only in ``CLAUDE.md``. Three figures are
recomputed live so they cannot drift:

* the staleness bars and the walk-forward panel read ``plots/class_vs_cadence_raw``,
  ``plots/class_vs_cadence_taper`` and ``plots/campaign_walkforward``;
* the campaign blocked-level reference is computed here with
  :func:`xfel.evaluate.freshness.blocked_level`, because ``probe_campaign_walkforward`` dumps
  per-row predictions and leaves the reference to the reader (that is the point of the module --
  baselines are free from the dumps).

Run: ``.venv/bin/python scripts/readers/build_history_figs.py``
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

REPO = Path(__file__).resolve().parents[2]  # scripts/readers/ -> scripts/ -> repo root
sys.path.insert(0, str(REPO / "src"))

from xfel.evaluate.freshness import (  # noqa: E402
    blocked_level,
    bootstrap_delta_r2,
    common_mask,
    metric_set,
)

OUT = REPO / "artifacts" / "reports" / "history"
PLOTS = REPO / "plots"

# One restrained palette, five hues, all distinguishable by lightness in greyscale.
INK = "#1a1a1a"
GREY = "#767676"
FAINT = "#dcdcdc"
BLUE = "#1b4965"  # the surviving / live arm
RUST = "#a4373a"  # the dead / retracted arm
SAND = "#b8860b"  # the intermediate arm
TEAL = "#2c7a7b"  # references / baselines

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8,
    }
)


def _load(path: Path) -> dict:
    with path.open() as fh:
        return json.load(fh)


# --------------------------------------------------------------------------------------
# Figure 1 -- what we believed vs what survived
# --------------------------------------------------------------------------------------
# Source: CLAUDE.md north-star section + the D-10/D-11/D-13 status bullets + the two 2026-08
# handoffs. Each row is (date the belief was held, belief, what replaced it, still alive?).
BELIEFS: list[tuple[str, str, str]] = [
    (
        "2026-07-18\nregistered",
        "Mode-aware continual learning beats a\nfrozen model on both cells",
        "NOT CONFIRMED, 0/20 grid cells.\nCRPS skill vs climatology -5.55 / -0.73",
    ),
    (
        "2026-08-05",
        "Architecture cleared, update policy convicted\n(per-mode heads beat pooled by ~9% on xleap)",
        "Both halves retracted. Over 5 seeds x 2 starts\nheads LOSE to pooled: +11.4% / +0.9% worse",
    ),
    (
        "2026-08-08",
        "The per-cell GBT's +0.151 on xleap\nIS the mode-aware methodology claim",
        "D-10: per_mode - pooled = -0.058 on xleap;\nthe mode flag is inert. Skill was CLASS, not mode",
    ),
    (
        "2026-08-09\nD-12",
        "We have a working model:\nGBT R2 0.81 sase / 0.54 xleap",
        "sase half retracted -- ties a rolling mean (0.827\nvs 0.828), loses in era 0 (0.729 vs 0.762)",
    ),
    (
        "2026-08-09\nD-11",
        "gbt_rolling beats target history\nby +0.144 all / +0.041 era 0",
        "DEAD (D-13). A w=200 rolling mean scores\n0.682 / 0.754; the 500-row window was stale",
    ),
    (
        "2026-08-09\nD-11",
        "Trees beat nets on xleap:\nclass gap +0.311, era 0 +0.699",
        "DEAD. A tuned (L-BFGS + L2) MLP collapses\nthe gap to +0.026. It was misconfiguration",
    ),
    (
        "everything\nbefore 08-09",
        "y_true is what the detector measured",
        "Target WINSORIZED at 0.859267 mJ, fences fit on\ntrain+holdout before the split. Era 0: 0% censored",
    ),
    (
        "everything\nbefore 08-10",
        "The corpus is one machine (SC),\npinned by data.pin_machine",
        "Cu -> SC -> Cu, human-confirmed. ~87k copper rows\nsit inside the TRAINING block",
    ),
    (
        "everything\nbefore 08-11",
        "The xleap cell is XLEAP",
        "use_taper never ran on v2. On relabel only\n61.7% (85,401 / 138,430) is beam-confirmed",
    ),
]


def fig_beliefs() -> Path:
    n = len(BELIEFS)
    fig, ax = plt.subplots(figsize=(11.2, 0.98 * n + 1.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n)
    ax.axis("off")

    ax.text(0.05, n + 0.22, "WHEN", fontsize=8.5, fontweight="bold", color=GREY)
    ax.text(1.35, n + 0.22, "WHAT WE BELIEVED", fontsize=8.5, fontweight="bold", color=RUST)
    ax.text(
        5.85, n + 0.22, "WHAT SURVIVED THE CONTROL", fontsize=8.5, fontweight="bold", color=BLUE
    )

    for i, (when, belief, replacement) in enumerate(BELIEFS):
        y = n - i - 0.5
        if i % 2 == 0:
            ax.add_patch(
                Rectangle((0, y - 0.5), 10, 1.0, facecolor="#f6f6f6", edgecolor="none", zorder=0)
            )
        ax.text(0.05, y, when, fontsize=7.4, color=GREY, va="center", linespacing=1.35)
        ax.text(1.35, y, belief, fontsize=8.2, color=RUST, va="center", linespacing=1.35)
        ax.add_patch(
            FancyArrowPatch(
                (5.42, y),
                (5.78, y),
                arrowstyle="-|>",
                mutation_scale=9,
                color=INK,
                lw=0.9,
                zorder=3,
            )
        )
        ax.text(5.85, y, replacement, fontsize=8.2, color=BLUE, va="center", linespacing=1.35)

    ax.set_title(
        "Nine beliefs, nine controls: every claim that died was killed by a control on its own arm",
        loc="left",
        pad=30,
    )
    path = OUT / "fig1_beliefs_vs_survived.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Figure 2 -- elimination of the candidate explanations
# --------------------------------------------------------------------------------------
# (candidate, the decisive test, the number, killed?)
CANDIDATES: list[tuple[str, str, str, bool]] = [
    (
        "Model capacity",
        "D-1: score each regime on its OWN warm-start block",
        "trains to 0.090 vs a constant predictor's 0.346\n-> the entire loss is generalization",
        True,
    ),
    (
        "Training-set size",
        "D-3: 7 sizes x 3 seeds, every size ending at the same instant",
        "600x more sase rows buys 22%; on xleap more data is HARMFUL\n-> which era the rows come from beats how many",
        True,
    ),
    (
        "How mode is delivered",
        "D-4 / D-9: split heads (A) vs one head + mode flag (B) vs separate model (C)",
        "B >= C > A on both cells; what we shipped (A) is the worst\n-> the shared trunk starves the rare cell",
        True,
    ),
    (
        "Mode conditioning at all",
        "D-10: pooled vs flag vs per_mode GBT, identical rows",
        "per_mode - pooled = -0.058 on xleap; the flag is inert\n-> conditioning does not pay in ANY class we tested",
        True,
    ),
    (
        "The update policy",
        "D-6a..e + D-6 gate + D-8 era split",
        "3 of 4 repairs killed by measurement; the gate works but does not\nflip the verdict; most of the penalty was cross-shutdown scoring",
        True,
    ),
    (
        "Model class (trees vs nets)",
        "D-11 at matched cadence, then the raw rerun with a TUNED MLP",
        "sase gap 0.018 at matched cadence; on xleap a tuned MLP collapses\nthe gap +2.020 -> +0.026 -> it was misconfiguration",
        True,
    ),
    (
        "REFIT CADENCE",
        "D-11 2x2 + the cadence dose-response (refit every 50 / 200 / 1000 rows)",
        "a GBT fit ONCE collapses to 0.094 (sase all); refit -> 0.827.\nMonotone in staleness on both cells",
        False,
    ),
    (
        "The data layer itself",
        "audit addendum, taper coverage probe, momentum-vs-label check",
        "target winsorized at 0.859 mJ; corpus is Cu -> SC -> Cu;\nxleap never beam-confirmed -> reframes every row above",
        False,
    ),
]


def fig_elimination() -> Path:
    n = len(CANDIDATES)
    fig, ax = plt.subplots(figsize=(12.8, 1.02 * n + 1.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n)
    ax.axis("off")

    for i, (name, test, result, killed) in enumerate(CANDIDATES):
        y = n - i - 0.5
        colour = RUST if killed else BLUE
        ax.add_patch(
            Rectangle(
                (0, y - 0.46),
                10,
                0.92,
                facecolor="#f6f6f6" if killed else "#eef3f7",
                edgecolor="none",
                zorder=0,
            )
        )
        ax.plot([0, 0], [y - 0.46, y + 0.46], color=colour, lw=3.2, solid_capstyle="butt", zorder=2)
        ax.text(0.16, y + 0.05, "✗" if killed else "✓", fontsize=13, color=colour, va="center")
        ax.text(0.52, y + 0.20, name, fontsize=9.2, fontweight="bold", color=colour, va="center")
        ax.text(
            0.52,
            y - 0.18,
            textwrap.fill(test, 58),
            fontsize=7.6,
            color=GREY,
            va="center",
            style="italic",
            linespacing=1.35,
        )
        ax.text(5.15, y, result, fontsize=8.1, color=INK, va="center", linespacing=1.4)

    ax.text(
        0.0,
        n + 0.30,
        "✗ eliminated by measurement          ✓ still standing",
        fontsize=8.2,
        color=GREY,
    )
    ax.set_title(
        "Six candidate explanations were eliminated by their own controls; "
        "cadence and the data layer survive",
        loc="left",
        pad=32,
    )
    path = OUT / "fig2_elimination.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Figure 3 -- the three confirmed staleness-bridging slices
# --------------------------------------------------------------------------------------
def _campaign_delta(stem: str, block: int = 200, n_boot: int = 400, seed: int = 0) -> dict:
    """Rolling-refit GBT vs the matched-freshness blocked level, on one campaign boundary."""
    z = np.load(PLOTS / "campaign_walkforward" / f"{stem}__rolling.npz", allow_pickle=True)
    y, p = z["y_true"], z["y_pred"]
    ref = blocked_level(y, window=int(z["window"]), refit_every=int(z["refit_every"]))
    m = common_mask(p, ref)
    a, b = metric_set(y[m], p[m]), metric_set(y[m], ref[m])
    bs = bootstrap_delta_r2(y[m], p[m], ref[m], block=block, n_boot=n_boot, seed=seed)
    return {
        "delta": a["r2"] - b["r2"],
        "lo": bs["lo"],
        "hi": bs["hi"],
        "p": bs["p_le_zero"],
        "n": a["n"],
    }


def fig_staleness() -> tuple[Path, dict]:
    raw = _load(PLOTS / "class_vs_cadence_raw" / "raw_rerun_summary.json")
    tap = _load(PLOTS / "class_vs_cadence_taper" / "raw_rerun_summary.json")
    camp = _campaign_delta("xleap_SXR_SC__pair1")

    bars = [
        (
            "XLEAP, era 0\ncalendar label\n(raw-target rerun)",
            raw["xleap"]["significance"]["era0_b200"],
            BLUE,
        ),
        (
            "XLEAP, era 0\nbeam-confirmed label\n(taper relabel)",
            tap["xleap"]["significance"]["era0_b200"],
            BLUE,
        ),
        (
            "XLEAP, campaign\n2025-06 → 2025-10\n(walk-forward, SC→SC)",
            {
                "delta": camp["delta"],
                "lo": camp["lo"],
                "hi": camp["hi"],
                "p": camp["p"],
                "n": camp["n"],
            },
            BLUE,
        ),
        (
            "SASE, era 0\ncalendar label\n(raw-target rerun)",
            raw["sase"]["significance"]["era0_b200"],
            GREY,
        ),
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    xs = np.arange(len(bars))
    for i, (label, d, colour) in enumerate(bars):
        delta = d["delta"]
        lo, hi = d["lo"], d["hi"]
        p = d.get("p", d.get("p_le_zero"))
        ax.bar(
            i,
            delta,
            width=0.56,
            color=colour,
            edgecolor=INK,
            linewidth=0.7,
            hatch="" if colour == BLUE else "///",
            zorder=2,
        )
        ax.errorbar(
            i, delta, yerr=[[delta - lo], [hi - delta]], color=INK, capsize=5, lw=1.2, zorder=3
        )
        ax.text(
            i,
            hi + 0.022,
            f"ΔR² = {delta:+.3f}\nP(Δ≤0) = {p:.3f}\nn = {d['n']:,}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            linespacing=1.35,
        )

    ax.axhline(0, color=INK, lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars], fontsize=8, linespacing=1.35)
    ax.set_ylabel("$\\Delta R^2$ vs the matched-freshness blocked level")
    ax.set_ylim(-0.06, 0.78)
    ax.set_title(
        "The controls pay where target history has gone stale, and nowhere else",
        loc="left",
        pad=10,
    )
    fig.text(
        0.0,
        -0.13,
        "Reference = mean of the same 500 labels the refit consumed, held for the same 200 rows.\n"
        "Bars are a moving-block bootstrap, block 200. Zero censored rows in every slice shown.",
        fontsize=7.4,
        color=GREY,
        va="top",
        linespacing=1.4,
    )
    path = OUT / "fig3_staleness_bridging.png"
    fig.savefig(path)
    plt.close(fig)
    return path, {
        "raw_xleap_era0": raw["xleap"]["significance"]["era0_b200"],
        "taper_xleap_era0": tap["xleap"]["significance"]["era0_b200"],
        "campaign_xleap_pair1": camp,
        "raw_sase_era0": raw["sase"]["significance"]["era0_b200"],
    }


# --------------------------------------------------------------------------------------
# Figure 4 -- cadence vs class, on the clean slice
# --------------------------------------------------------------------------------------
def fig_cadence_class() -> Path:
    raw = _load(PLOTS / "class_vs_cadence_raw" / "raw_rerun_summary.json")

    def era0(cell: str, arm: str) -> float:
        return float(raw[cell]["headline"][arm]["era0"]["r2"])

    def era0_extra(cell: str, group: str, arm: str) -> float:
        return float(raw[cell][group][arm]["r2_era0"])

    cells = ["sase", "xleap"]
    series = [
        ("GBT", BLUE, [(era0(c, "gbt_once_s42"), era0(c, "gbt_w500_r200_s42")) for c in cells]),
        (
            "MLP (untuned Adam)",
            SAND,
            [(era0(c, "mlp_once_s42"), era0(c, "mlp_w500_r200_s42")) for c in cells],
        ),
        (
            "MLP (tuned L-BFGS)",
            TEAL,
            [(np.nan, era0_extra(c, "tuned", "mlp_tuned_w500_r200_s42")) for c in cells],
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    floor = -2.0
    for ci, (cell, ax) in enumerate(zip(cells, axes, strict=True)):
        width = 0.24
        for si, (name, colour, vals) in enumerate(series):
            for xi, v in enumerate(vals[ci]):
                x = xi + (si - 1) * width
                if np.isnan(v):
                    continue
                shown = max(v, floor)
                ax.bar(
                    x,
                    shown,
                    width=width * 0.9,
                    color=colour,
                    edgecolor=INK,
                    lw=0.6,
                    label=name if (xi == 1 and ci == 0) else None,
                    zorder=2,
                )
                if v < floor:
                    ax.plot([x], [floor + 0.06], marker="v", ms=6, color=INK, zorder=4)
                    ax.text(
                        x, floor + 0.14, f"{v:.1f}", ha="center", fontsize=7, color=INK, rotation=90
                    )
                else:
                    off = 0.05 if v >= 0 else -0.16
                    ax.text(x, v + off, f"{v:.2f}", ha="center", fontsize=7.4, color=INK)
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(
            ["fit ONCE\non the train block", "REFIT every 200 rows\non the trailing 500"]
        )
        ax.set_title(f"{cell.upper()}, era 0 (uncensored)", loc="left")
        ax.set_ylim(floor, 1.05)
        if ci == 0:
            ax.set_ylabel("$R^2$ on the holdout, era 0")

    axes[0].legend(loc="upper left", ncols=1)
    fig.suptitle(
        "Cadence moves R² by ~2 points; model class moves it by ~0 once the network is tuned",
        x=0.005,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.005,
        -0.03,
        "Raw-target rerun (no cap), seed 42. Bars below −2 are clipped and annotated: "
        "mlp_once era 0 is −7.25 (sase) and −57.05 (xleap).",
        fontsize=7.4,
        color=GREY,
    )
    path = OUT / "fig4_cadence_vs_class.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Figure 5 -- campaign walk-forward
# --------------------------------------------------------------------------------------
def fig_walkforward() -> tuple[Path, dict]:
    res = _load(PLOTS / "campaign_walkforward" / "campaign_walkforward_result.json")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    floor = -2.0
    summary: dict = {}

    for ax, cell_key, title in zip(
        axes,
        ["sase|SXR|SC", "xleap|SXR|SC"],
        ["SASE — 6 campaign boundaries", "XLEAP — 3 campaign boundaries"],
        strict=True,
    ):
        pairs = res["cells"][cell_key]["pairs"]
        labels, arms = [], {"frozen": [], "cumulative": [], "rolling": [], "blocked": []}
        stem = cell_key.split("|")[0] + "_SXR_SC"
        for pr in pairs:
            labels.append(
                f"{pr['train_end'][:7]}\n→ {pr['test_start'][:7]}\n{pr['gap_days']:.0f} d"
            )
            for arm in ("frozen", "cumulative", "rolling"):
                arms[arm].append(pr["metrics"][arm]["r2"])
            z = np.load(
                PLOTS / "campaign_walkforward" / f"{stem}__pair{pr['index']}__rolling.npz",
                allow_pickle=True,
            )
            y = z["y_true"]
            ref = blocked_level(y, window=int(z["window"]), refit_every=int(z["refit_every"]))
            m = common_mask(z["y_pred"], ref)
            arms["blocked"].append(metric_set(y[m], ref[m])["r2"])
        summary[cell_key] = {k: [round(v, 4) for v in vv] for k, vv in arms.items()}

        xs = np.arange(len(labels))
        style = [
            ("frozen", "fit once, then frozen", RUST, "s", -12),
            ("cumulative", "refit on ALL history", SAND, "^", -23),
            ("blocked", "blocked level (matched freshness)", GREY, "D", -12),
            ("rolling", "refit every 200 rows", BLUE, "o", -12),
        ]
        for key, label, colour, marker, dy in style:
            vals = np.array(arms[key], float)
            shown = np.maximum(vals, floor)
            ax.plot(
                xs,
                shown,
                marker=marker,
                ms=6.5,
                lw=1.1,
                color=colour,
                label=label,
                mec=INK,
                mew=0.5,
                zorder=3,
            )
            for x, v, s in zip(xs, vals, shown, strict=True):
                if v < floor:
                    ax.annotate(
                        f"{v:.1f}",
                        (x, s),
                        textcoords="offset points",
                        xytext=(0, dy),
                        ha="center",
                        fontsize=7,
                        color=colour,
                    )
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=7.4, linespacing=1.3)
        ax.set_ylim(floor - 0.42, 1.05)
        ax.set_title(title, loc="left")

    axes[0].set_ylabel("$R^2$ on the NEXT campaign")
    axes[1].axvspan(0.55, 1.45, color=FAINT, zorder=0)
    axes[1].text(
        1.0,
        0.92,
        "SC → SC: the ONE boundary\nthat does not also change\nthe accelerator",
        ha="center",
        va="top",
        fontsize=7.2,
        color=GREY,
        linespacing=1.35,
    )
    axes[1].legend(loc="center left", ncols=1, fontsize=7.6)
    fig.suptitle(
        "Nothing transfers across a campaign boundary: freezing loses 9/9, and accumulating history "
        "is worse still",
        x=0.005,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.text(
        0.005,
        -0.16,
        "Values below −2 are clipped and annotated. The XLEAP 2025-06 → 2025-10 boundary is the "
        "only one that does NOT also change accelerator;\nthere the cumulative arm scores −20.71 "
        "while the freshly-refit arm beats the matched-freshness reference by +0.256.",
        fontsize=7.4,
        color=GREY,
        linespacing=1.4,
    )
    path = OUT / "fig5_campaign_walkforward.png"
    fig.savefig(path)
    plt.close(fig)
    return path, summary


# --------------------------------------------------------------------------------------
# Figure 6 -- the censored target
# --------------------------------------------------------------------------------------
# Source: CLAUDE.md censored-target banner (verified independently against the raw corpus:
# the raw fraction above 0.859267 mJ is byte-identical to the clipped point mass).
CENSORING = {
    "SASE": {"era 0": 0.0, "whole holdout": 24.15, "post-shutdown": 40.1},
    "XLEAP": {"era 0": 0.0, "whole holdout": 8.88, "post-shutdown": 11.8},
}


def fig_censoring() -> Path:
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    slices = ["era 0", "whole holdout", "post-shutdown"]
    xs = np.arange(len(slices))
    width = 0.34
    for i, (cell, colour, hatch) in enumerate([("SASE", BLUE, ""), ("XLEAP", SAND, "///")]):
        vals = [CENSORING[cell][s] for s in slices]
        ax.bar(
            xs + (i - 0.5) * width,
            vals,
            width=width * 0.92,
            color=colour,
            edgecolor=INK,
            lw=0.7,
            hatch=hatch,
            label=cell,
            zorder=2,
        )
        for x, v in zip(xs + (i - 0.5) * width, vals, strict=True):
            ax.text(
                x,
                v + 0.8,
                "0%" if v == 0 else f"{v:g}%",
                ha="center",
                fontsize=8,
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(slices)
    ax.set_ylabel("% of rows pinned at the 0.859267 mJ ceiling")
    ax.set_ylim(0, 46)
    ax.legend(loc="upper left")
    ax.set_title(
        "The target was winsorized before the split — but era 0 has zero censored rows",
        loc="left",
    )
    fig.text(
        0.0,
        -0.06,
        "Tukey fences were computed on train+holdout COMBINED, then applied to the target. "
        "A level-tracking baseline earns exact zero error on a\ncensored row, so the censoring "
        "inflated precisely the arms under comparison. Era 0 is the only slice where it cannot.",
        fontsize=7.4,
        color=GREY,
        linespacing=1.4,
    )
    path = OUT / "fig6_censored_target.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# Figure 7 -- the registered verdict, every one of the 20 grid cells
# --------------------------------------------------------------------------------------
GRID = PLOTS / "continual_sxr_v2_gamma_grid"
# Registered tolerance, echoed into every grid cell's own result json (results.py:339 applies it as
# aware <= min(frozen, blind) + tol, in physical mJ).
REGISTERED_TOL_MJ = 0.01

CELL_LABEL = {"sase|SXR|SC": "SASE", "xleap|SXR|SC": "XLEAP"}


def _grid_points(cell: str) -> list[dict]:
    """Per registered grid cell: the point margin in mJ and the mode-aware CRPS skill.

    Both registered conditions in one place. ``margin`` must be <= +0.01 mJ and ``crps_skill``
    must be > 0 for that grid cell to pass; a cell passes only if BOTH hold (results.py:334-341).
    """
    out: list[dict] = []
    for d in sorted(GRID.glob("s*_f*")):
        f = d / "gamma_grid_result.json"
        if not f.exists():
            continue
        j = _load(f)
        div = float(j["code"]["target_divisor"])
        gc = j["grid_cells"][0]
        reg = gc["regimes"]
        aware = reg["mode-aware"]["diagonal"][cell] * div
        rival = min(reg["frozen"]["diagonal"][cell], reg["mode-blind"]["diagonal"][cell]) * div
        out.append(
            {
                "seed": int(gc["seed"]),
                "start": float(gc["start_fraction"]),
                "margin": aware - rival,
                "crps_skill": float(reg["mode-aware"]["gamma_diag"][cell]["crps_skill"]),
            }
        )
    return out


def fig_verdict() -> tuple[Path, dict]:
    cells = ["sase|SXR|SC", "xleap|SXR|SC"]
    data = {c: _grid_points(c) for c in cells}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.3))
    counts = {}
    for ax, cell in zip(axes, cells, strict=True):
        pts = data[cell]
        xs = np.array([p["margin"] for p in pts])
        ys = np.array([p["crps_skill"] for p in pts])
        n_pass = int(((xs <= REGISTERED_TOL_MJ) & (ys > 0)).sum())
        counts[cell] = {"n_pass": n_pass, "n_total": len(pts)}

        xlo = min(xs.min(), 0.0) - 0.02
        xhi = max(xs.max(), REGISTERED_TOL_MJ) + 0.02
        ylo = ys.min() - 0.8
        yhi = max(ys.max(), 0.0) + 0.8
        # The pass region: both conditions satisfied at once.
        ax.add_patch(
            Rectangle(
                (xlo, 0.0),
                REGISTERED_TOL_MJ - xlo,
                yhi - 0.0,
                facecolor=TEAL,
                alpha=0.13,
                edgecolor=TEAL,
                lw=0.9,
                zorder=1,
            )
        )
        ax.text(
            xlo + (REGISTERED_TOL_MJ - xlo) * 0.5,
            yhi * 0.45 if yhi > 0 else 0.2,
            "registered\npass region",
            ha="center",
            va="center",
            fontsize=8,
            color=TEAL,
            zorder=2,
        )
        starts = sorted({p["start"] for p in pts})
        markers = ["o", "s", "^", "D"]
        for st, mk in zip(starts, markers, strict=False):
            sel = [p for p in pts if p["start"] == st]
            ax.scatter(
                [p["margin"] for p in sel],
                [p["crps_skill"] for p in sel],
                s=42,
                marker=mk,
                facecolor=RUST,
                edgecolor=INK,
                lw=0.7,
                zorder=4,
                label=f"start {st:g}",
            )
        ax.axvline(REGISTERED_TOL_MJ, color=INK, lw=0.9, ls="--", zorder=3)
        ax.axhline(0.0, color=INK, lw=0.9, zorder=3)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("point margin, mode-aware $-$ best rival (mJ)\n$\\leftarrow$ pass    fail →")
        if cell == cells[0]:
            ax.set_ylabel("CRPS skill vs climatology\n(> 0 required)")
        ax.set_title(
            f"{CELL_LABEL[cell]} — {n_pass} of {len(pts)} grid cells pass", loc="left", pad=8
        )
    axes[0].legend(loc="lower left", ncol=2, fontsize=7.5)
    fig.suptitle(
        "The registered criterion failed on both conditions, in all 20 cells, on both modes",
        x=0.005,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.text(
        0.0,
        -0.09,
        "5 seeds x 4 stream starts. A cell passes only if the mode-aware arm beats climatology on "
        "CRPS AND its diagonal RMSE is within\n0.01 mJ of both frozen and mode-blind. No cell "
        "satisfies either condition, so the two failures are independent rather than marginal.",
        fontsize=7.4,
        color=GREY,
        va="top",
        linespacing=1.4,
    )
    fig.tight_layout()
    path = OUT / "fig7_registered_verdict.png"
    fig.savefig(path)
    plt.close(fig)
    return path, counts


# --------------------------------------------------------------------------------------
# Figure 8 -- one time axis for every claim that is really about time
# --------------------------------------------------------------------------------------
def _month_axis(start: str, end: str) -> list[np.datetime64]:
    months = []
    cur = np.datetime64(start, "M")
    last = np.datetime64(end, "M")
    while cur <= last:
        months.append(cur)
        cur = cur + np.timedelta64(1, "M")
    return months


def fig_timeline() -> tuple[Path, dict]:
    t = _load(PLOTS / "taper_coverage" / "taper_coverage.json")
    per = {m["month"]: m for m in t["per_month"]}
    mom = t["momentum_per_month"]
    months = _month_axis("2022-02", "2026-06")

    rows = np.array([per.get(str(m), {}).get("n_rows", 0) for m in months], dtype=float)
    conf = np.array([per.get(str(m), {}).get("n_taper_confirmed", 0) for m in months], dtype=float)
    p_med = np.array([mom.get(str(m), {}).get("median", np.nan) for m in months], dtype=float)

    populated = int((rows > 0).sum())
    conf_total = conf.sum()
    top5 = np.sort(conf)[::-1][:5].sum()

    # The holdout block starts at the first scored row of the sase holdout dump.
    z = np.load(
        PLOTS / "class_vs_cadence_raw" / "gbt_w500_r200_s42__sase_SXR_SC.npz", allow_pickle=True
    )
    holdout_start = np.datetime64(int(z["ts_ns"].min()), "ns").astype("datetime64[D]")

    xs = np.array([m.astype("datetime64[D]") for m in months])
    width = np.timedelta64(24, "D")

    fig, axes = plt.subplots(3, 1, figsize=(9.6, 6.6), sharex=True)
    ax0, ax1, ax2 = axes

    ax0.bar(xs, rows, width=width, color=BLUE, edgecolor=INK, lw=0.4, zorder=2)
    ax0.set_ylabel("rows per month\n(1 Hz, all modes)")
    ax0.set_title(
        f"The corpus is {populated} populated months out of {len(months)}, and every claim below "
        "lives somewhere on this axis",
        loc="left",
        pad=8,
    )

    ax1.bar(xs, conf, width=width, color=SAND, edgecolor=INK, lw=0.4, zorder=2)
    ax1.set_ylabel("beam-confirmed\nXLEAP rows")

    ax2.plot(xs, p_med, marker="o", ms=3.4, lw=1.0, color=INK, zorder=3)
    ax2.axhspan(3.2, 4.0, color=TEAL, alpha=0.18, zorder=1)
    ax2.axhspan(4.0, 10.8, color=RUST, alpha=0.09, zorder=1)
    ax2.text(xs[1], 9.6, "copper", fontsize=8, color=RUST, fontweight="bold")
    ax2.text(
        np.datetime64("2023-04"),
        3.42,
        "superconducting",
        fontsize=8,
        color=TEAL,
        fontweight="bold",
    )
    ax2.set_ylabel("median final beam\nmomentum (GeV)")
    ax2.set_ylim(2.9, 11.0)

    for ax in axes:
        ax.axvline(holdout_start, color=INK, lw=1.1, ls="--", zorder=5)
        ax.axvspan(
            np.datetime64("2025-10-30"),
            np.datetime64("2025-12-15"),
            color=BLUE,
            alpha=0.10,
            zorder=1,
        )
    ax0.text(
        holdout_start + np.timedelta64(12, "D"),
        ax0.get_ylim()[1] * 0.82,
        "holdout starts",
        fontsize=8,
        color=INK,
    )
    ax1.annotate(
        "era 0",
        xy=(np.datetime64("2025-11-20"), ax1.get_ylim()[1] * 0.52),
        xytext=(np.datetime64("2025-04-01"), ax1.get_ylim()[1] * 0.80),
        fontsize=8,
        color=BLUE,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9},
    )
    fig.text(
        0.0,
        -0.045,
        f"The 2022-05 to 2024-03 gap is the LCLS-II dark period, not a failed pull. "
        f"{100 * top5 / conf_total:.1f}% of beam-confirmed XLEAP rows sit in five months. "
        "The momentum panel is\nwhy `pin_machine` was wrong: the corpus runs copper, then "
        "superconducting, then copper, and the copper rows from 2022 sit inside the training "
        "block. Era 0 is superconducting throughout.",
        fontsize=7.4,
        color=GREY,
        va="top",
        linespacing=1.4,
    )
    fig.tight_layout()
    path = OUT / "fig8_corpus_timeline.png"
    fig.savefig(path)
    plt.close(fig)
    return path, {
        "populated_months": populated,
        "months_spanned": len(months),
        "top5_confirmed_share": float(top5 / conf_total),
        "holdout_start": str(holdout_start),
    }


# --------------------------------------------------------------------------------------
# Figure 9 -- the taper gate is bimodal by month, not a threshold artifact
# --------------------------------------------------------------------------------------
def fig_taper() -> tuple[Path, dict]:
    """Two instruments on the same months. The clean separation is in the undulator count.

    The per-month CONFIRMATION RATE is not cleanly bimodal: two small months land between the
    clusters. The MEDIAN NUMBER OF TAPERED UNDULATORS is -- it is 6 to 9 in the confirming months
    and exactly 0 in every other one, with nothing in between. The figure shows both so the weaker
    instrument is not mistaken for the stronger one.
    """
    z = np.load(PLOTS / "taper_coverage" / "xleap_cell_taper.npz", allow_pickle=True)
    ts = z["ts_ns"].astype("datetime64[ns]").astype("datetime64[M]")
    det, nund = z["detected"], z["n_lasing_und"]

    months = np.unique(ts)
    rate = np.array([det[ts == m].mean() for m in months])
    med = np.array([np.median(nund[ts == m]) for m in months])
    size = np.array([int((ts == m).sum()) for m in months])
    conf = np.array([int(det[ts == m].sum()) for m in months])
    labels = [str(m) for m in months]

    hi = rate > 0.5
    share_top = conf[hi].sum() / conf.sum()

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.9, 4.4))

    order = np.argsort(rate)
    axa.barh(
        np.arange(len(order)),
        rate[order] * 100,
        color=[BLUE if med[i] > 0 else RUST for i in order],
        edgecolor=INK,
        lw=0.5,
        zorder=2,
    )
    axa.set_yticks(np.arange(len(order)))
    axa.set_yticklabels([labels[i] for i in order], fontsize=7.5)
    axa.set_xlabel("% of scheduled, delivering XLEAP rows confirmed")
    axa.set_xlim(0, 106)
    for j, i in enumerate(order):
        if 0.06 < rate[i] < 0.5:
            axa.annotate(
                f"{100 * rate[i]:.0f}%, n={size[i]:,}",
                (rate[i] * 100, j),
                textcoords="offset points",
                xytext=(6, -3),
                fontsize=7,
                color=GREY,
            )
    axa.set_title("Confirmation rate: mostly split, two exceptions", loc="left", pad=8)

    axb.scatter(
        med,
        rate * 100,
        s=np.clip(size / 90.0, 18, 300),
        facecolor=[BLUE if m > 0 else RUST for m in med],
        edgecolor=INK,
        lw=0.7,
        alpha=0.85,
        zorder=3,
    )
    axb.axvspan(0.4, 5.6, color=GREY, alpha=0.14, zorder=1)
    axb.text(3.0, 50, "no month has a\nmedian in here", ha="center", fontsize=8, color=GREY)
    for i, lab in enumerate(labels):
        if med[i] > 0 or (0.05 < rate[i] < 0.5):
            axb.annotate(
                lab,
                (med[i], rate[i] * 100),
                textcoords="offset points",
                xytext=(6, 3),
                fontsize=7,
                color=GREY,
            )
    axb.set_xlabel("median tapered undulators in the month")
    axb.set_ylabel("% confirmed")
    axb.set_xlim(-0.8, 10.5)
    axb.set_ylim(-5, 108)
    axb.set_title("Undulator count: cleanly separated", loc="left", pad=8)

    fig.text(
        0.0,
        -0.10,
        "Marker area is the month's row count. Five months carry a median of 6 to 9 tapered "
        f"undulators and confirm at 61 to 100%; they hold {100 * share_top:.1f}% of all\n"
        "beam-confirmed rows. Every other month has a median of exactly 0, and no month anywhere "
        "has a median between 1 and 5. On confirmation rate alone the\nsplit is less clean: twelve "
        "of the remaining months confirm at 5.3% or below, but two small ones (793 and 765 rows, "
        "both with a median of 0 undulators) sit at\n31% and 16%. Between them they are 0.4% of "
        "all confirmed rows.",
        fontsize=7.4,
        color=GREY,
        va="top",
        linespacing=1.4,
    )
    fig.tight_layout()
    path = OUT / "fig9_taper_bimodality.png"
    fig.savefig(path)
    plt.close(fig)
    return path, {
        "n_months": len(months),
        "n_confirming": int(hi.sum()),
        "confirmed_row_share_top": float(share_top),
        "rate_max_below": float(rate[~hi].max()),
        "rate_min_above": float(rate[hi].min()),
        "median_und_confirming": sorted(med[hi].tolist()),
        "median_und_other": sorted(set(med[~hi].tolist())),
        "intermediates": [
            {"month": labels[i], "rate": float(rate[i]), "n": int(size[i]), "med": float(med[i])}
            for i in np.argsort(rate)
            if 0.05 < rate[i] < 0.5
        ],
    }


# --------------------------------------------------------------------------------------
# Figure 10 -- the cadence dose-response behind the surviving cadence claim
# --------------------------------------------------------------------------------------
def fig_dose() -> tuple[Path, dict]:
    raw = _load(PLOTS / "class_vs_cadence_raw" / "raw_rerun_summary.json")
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    out: dict = {}
    for cell, colour, mk in (("sase", BLUE, "o"), ("xleap", SAND, "s")):
        head, dose = raw[cell]["headline"], raw[cell]["dose"]
        pts = [
            (50, dose["gbt_w500_r50_s42"]["r2_era0"]),
            (200, head["gbt_w500_r200_s42"]["era0"]["r2"]),
            (1000, dose["gbt_w500_r1000_s42"]["r2_era0"]),
        ]
        once = head["gbt_once_s42"]["era0"]["r2"]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            marker=mk,
            ms=6,
            lw=1.4,
            color=colour,
            label=f"{cell.upper()}, refit every N rows",
            zorder=3,
        )
        ax.scatter(
            [3200], [once], marker=mk, s=64, facecolor="white", edgecolor=colour, lw=1.6, zorder=4
        )
        ax.annotate(
            f"fit once\n$R^2 = {once:.2f}$",
            (3200, once),
            textcoords="offset points",
            xytext=(8, -4),
            fontsize=7.6,
            color=colour,
        )
        out[cell] = {"dose": pts, "once": once}
    ax.set_xscale("log")
    ax.set_xticks([50, 200, 1000, 3200])
    ax.set_xticklabels(["50", "200", "1000", "never"])
    ax.set_xlabel("rows between refits (trailing 500-row window), era 0")
    ax.set_ylabel("$R^2$ in era 0")
    ax.axhline(0, color=INK, lw=0.9)
    ax.legend(loc="lower left")
    ax.set_title(
        "Accuracy is monotone in staleness on both cells, and never refitting goes negative",
        loc="left",
        pad=8,
    )
    fig.text(
        0.0,
        -0.10,
        "Controls-only arms on the uncensored rerun, era 0, so no censored rows enter. The "
        "open markers at the right are the same model never refit,\non the same axis: -1.30 on "
        "SASE and -0.38 on XLEAP, both worse than predicting a constant. The x positions are "
        "spaced for legibility,\nnot to scale. This is the dose-response behind the cadence "
        "claim, and it is why the claim is about staleness rather than about any\nparticular "
        "refit interval.",
        fontsize=7.4,
        color=GREY,
        va="top",
        linespacing=1.4,
    )
    fig.tight_layout()
    path = OUT / "fig10_cadence_dose.png"
    fig.savefig(path)
    plt.close(fig)
    return path, out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [fig_beliefs(), fig_elimination()]
    p3, stale = fig_staleness()
    paths.append(p3)
    paths.append(fig_cadence_class())
    p5, wf = fig_walkforward()
    paths.append(p5)
    paths.append(fig_censoring())
    p7, verdict = fig_verdict()
    p8, tl = fig_timeline()
    p9, tap = fig_taper()
    p10, dose = fig_dose()
    paths += [p7, p8, p9, p10]
    for p in paths:
        print(f"wrote {p.relative_to(REPO)}")
    print("\nstaleness slices (recomputed):")
    print(json.dumps(stale, indent=1))
    print("\nwalk-forward R^2 per boundary (recomputed blocked level):")
    print(json.dumps(wf, indent=1))
    print("\nregistered verdict (recounted from the 20 grid-cell dumps):")
    print(json.dumps(verdict, indent=1))
    print("\ncorpus timeline:")
    print(json.dumps(tl, indent=1))
    print("\ntaper bimodality:")
    print(json.dumps(tap, indent=1))
    print("\ncadence dose-response:")
    print(json.dumps(dose, indent=1))


if __name__ == "__main__":
    main()
