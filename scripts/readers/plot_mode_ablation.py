"""D-4 figure + table: does a mode FLAG on the inputs do the job that per-mode HEADS do?

Renders the static ablation (`xfel ablation ablation-sxr-v2`) as a grouped bar per cell, with
the trivial baselines drawn as reference lines. The baselines are the point of the figure as
much as the arms are: a reader who sees only "B beats A" concludes we found something that
works, when in fact BOTH arms sit at or above the constant predictor on both cells.

Prefers ``ablation_result.json`` (per-seed arm RMSEs, written by the stage since 2026-08-07) and
falls back to parsing the SLURM log. The first SXR ablation predates the dump, and for that run the
log is the only record: it carries the printed mean/std but not the individual seeds, so the figure
drops the per-seed dots rather than inventing them.

Inputs : plots/ablation_sxr_v2/ablation_result.json  (preferred)
         plots/ablation_sxr_v2/xfel-ablation-sxr-v2_*.log  (fallback)
         plots/continual_sxr_v2_gamma_grid/verdict.txt   (baselines only; optional)
Outputs: artifacts/graphics/diagnostics/mode_ablation.{pdf,png}
         artifacts/reports/diagnostics/table_ablation.tex

Run under the local dev env (``.venv/bin/python``) after pulling the log.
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
# XFEL_ABL_DIR points the renderer at a scratch dir (e.g. a synthetic ablation_result.json) so the
# per-seed layout can be checked before a GPU run ever produces one.
LOG_DIR = Path(os.environ.get("XFEL_ABL_DIR", str(ROOT / "plots" / "ablation_sxr_v2")))
VERDICT = ROOT / "plots" / "continual_sxr_v2_gamma_grid" / "verdict.txt"
FIG_OUT = ROOT / "artifacts" / "graphics" / "diagnostics"
TEX_OUT = ROOT / "artifacts" / "reports" / "diagnostics"

INK = "#1c1a17"
ARM_A = "#b45309"  # per-cell heads -- what we actually shipped
ARM_B = "#2a78d6"  # one head + mode one-hot -- the flag Auralee asked about
ARM_C = "#15803d"  # one COMPLETELY separate model per cell -- the NN analogue of the per-cell GBT
CELL_LABEL = {"sase|SXR|SC": "sase (dominant mode)", "xleap|SXR|SC": "xleap (rare mode)"}
# Bars sit at x=0,1; the baseline reference labels live in the gutter to the right of them.
LABEL_X = 1.62

# "cell  a_mean +/- a_std   b_mean +/- b_std   delta" -- the AblationComparison.summary() row.
ROW = re.compile(
    r"^\s+(\S+\|\S+\|\S+)\s+"
    r"([\d.eE+-]+)\s+\+/-\s+([\d.eE+-]+)\s+"
    r"([\d.eE+-]+)\s+\+/-\s+([\d.eE+-]+)\s+"
    r"([+-][\d.eE+-]+)\s*$",
    re.MULTILINE,
)
SEEDS = re.compile(r"\[xfel ablation x(\d+) seeds \[([^\]]*)\]")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#999999",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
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


def load_results() -> tuple[dict[str, dict], int, bool]:
    """Per-cell arm statistics, preferring the per-seed JSON and falling back to the SLURM log.

    Returns ``(rows, n_seeds, per_seed)``. ``per_seed`` says whether individual seeds were
    recovered -- runs before the stage persisted anything (the 2026-08-06 SXR ablation) have only
    the printed mean/std, so the figure draws whiskers alone for those.
    """
    result_json = LOG_DIR / "ablation_result.json"
    if result_json.exists():
        payload = json.loads(result_json.read_text())
        rows = {
            cell: {
                "a": float(np.mean(arms["arm_a_rmse"])),
                "a_std": float(np.std(arms["arm_a_rmse"], ddof=1)),
                "a_seeds": [float(v) for v in arms["arm_a_rmse"]],
                "b": float(np.mean(arms["arm_b_rmse"])),
                "b_std": float(np.std(arms["arm_b_rmse"], ddof=1)),
                "b_seeds": [float(v) for v in arms["arm_b_rmse"]],
                # Arm C is absent from runs that predate it -- an empty list keeps those rendering
                # as the original 2-arm figure rather than erroring or drawing a phantom bar.
                **(
                    {
                        "c": float(np.mean(arms["arm_c_rmse"])),
                        "c_std": float(np.std(arms["arm_c_rmse"], ddof=1)),
                        "c_seeds": [float(v) for v in arms["arm_c_rmse"]],
                    }
                    if arms.get("arm_c_rmse")
                    else {}
                ),
            }
            for cell, arms in payload["per_cell"].items()
        }
        n_seeds = len(payload["seeds"])
        print(f"read {result_json.name}: {len(rows)} cell(s), {n_seeds} seed(s), per-seed values")
        return rows, n_seeds, True
    rows, n_seeds = parse_log()
    return rows, n_seeds, False


def parse_log() -> tuple[dict[str, dict[str, float]], int]:
    """Per-cell arm means/stds and the seed count, from the newest ablation log."""
    logs = sorted(LOG_DIR.glob("xfel-ablation-sxr-v2_*.log"))
    if not logs:
        raise SystemExit(
            f"no ablation log under {LOG_DIR} -- run scripts/jobs/ablation_sxr_v2.sbatch on S3DF "
            "and pull the log first"
        )
    text = logs[-1].read_text()
    # POOLED is a summary row, not a cell; its "cell" field has no pipes, so ROW skips it.
    rows = {
        m.group(1): {
            "a": float(m.group(2)),
            "a_std": float(m.group(3)),
            "b": float(m.group(4)),
            "b_std": float(m.group(5)),
        }
        for m in ROW.finditer(text)
    }
    if not rows:
        raise SystemExit(f"{logs[-1]} has no parseable comparison rows -- did the run finish?")
    seed_match = SEEDS.search(text)
    n_seeds = int(seed_match.group(1)) if seed_match else 0
    print(f"read {logs[-1].name}: {len(rows)} cell(s), {n_seeds} seed(s)")
    return rows, n_seeds


def figure(rows: dict[str, dict], base: dict, n_seeds: int, per_seed: bool) -> None:
    cells = [c for c in CELL_LABEL if c in rows]
    fig, axes = plt.subplots(1, len(cells), figsize=(7.4, 3.9))
    axes = [axes] if len(cells) == 1 else list(axes)

    # Per-cell axes rather than one shared one: the two cells have different baselines, and a
    # shared y-scale would compress xleap's spread into the sase panel's range.
    for ax, cell in zip(axes, cells):
        r = rows[cell]
        has_c = "c" in r
        heights = [r["a"], r["b"]] + ([r["c"]] if has_c else [])
        errs = [r["a_std"], r["b_std"]] + ([r["c_std"]] if has_c else [])
        colors = [ARM_A, ARM_B] + ([ARM_C] if has_c else [])
        labels = ["per-mode heads\n(shipped)", "one head +\nmode flag"] + (
            ["separate model\nper mode"] if has_c else []
        )
        xs = np.arange(len(heights))
        ax.bar(
            xs,
            heights,
            width=0.56,
            color=colors,
            edgecolor=INK,
            linewidth=0.7,
            yerr=errs,
            capsize=5,
            error_kw=dict(ecolor=INK, lw=1.1),
        )
        # Per-seed points when the run persisted them: five bars-with-whiskers hide whether the
        # spread is one outlier or a genuine distribution, and on xleap the std is large enough
        # that the distinction matters.
        top = list(heights)
        for x, key in zip(xs, ("a_seeds", "b_seeds", "c_seeds")):
            seeds = r.get(key)
            if not seeds:
                continue
            jitter = np.linspace(-0.13, 0.13, len(seeds))
            ax.scatter(
                x + jitter, seeds, s=13, color=INK, zorder=3, alpha=0.8, linewidths=0, clip_on=False
            )
            top[int(x)] = max(top[int(x)], max(seeds))

        for i, (x, h, e) in enumerate(zip(xs, heights, errs)):
            ax.text(x, max(h + e, top[i]) + 0.012, f"{h:.3f}", ha="center", fontsize=8.6, color=INK)

        for name, style, label in (
            ("const", (0, (4, 3)), "constant predictor"),
            ("rollmean", (0, (1, 2)), "42-min rolling mean"),
        ):
            value = base.get(cell, {}).get(name)
            if value is not None:
                ax.axhline(value, color=INK, lw=1.0, ls=style, alpha=0.8)
                # In the right-hand gutter (see xlim), NOT over the bars: on sase the arm-B bar
                # top and the constant-predictor line coincide to 0.002, so a label sitting on
                # the line would land on the bar and on the bar's value label.
                ax.text(
                    LABEL_X,
                    value,
                    label,
                    fontsize=7.4,
                    color=INK,
                    va="bottom",
                    ha="left",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0),
                )

        delta = r["b"] - r["a"]
        rel = delta / r["a"] if r["a"] else float("nan")
        ax.text(
            0.0,
            1.02,
            f"flag is {abs(rel):.0%} {'better' if delta < 0 else 'worse'} ({delta:+.3f} RMSE)",
            transform=ax.transAxes,
            ha="left",
            fontsize=8.2,
            color=INK,
        )
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_xlim(-0.62, LABEL_X + 1.35)
        # Headroom for the value labels, the seed points and the upper baseline text.
        ax.set_ylim(0, max([*top, *base.get(cell, {}).values()]) * 1.3)
        ax.set_title(CELL_LABEL[cell], fontsize=10.5, loc="left", fontweight="bold", pad=22)

    axes[0].set_ylabel("holdout RMSE (scaled units)")
    spread = "mean ± seed std, one dot per seed" if per_seed else "mean ± seed std"
    fig.suptitle(
        f"Mode as an input flag vs mode as a routed head — {spread}, {n_seeds} seeds",
        fontsize=10.5,
        y=1.0,
    )
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_OUT / f"mode_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"figure -> {FIG_OUT / 'mode_ablation.pdf'}")


def table(rows: dict[str, dict], base: dict, n_seeds: int) -> None:
    """LaTeX fragment: the head-to-head numbers the figure shows, plus the baseline column."""
    out = []
    for cell in (c for c in CELL_LABEL if c in rows):
        r = rows[cell]
        const = base.get(cell, {}).get("const")
        const_str = f"{const:.3f}" if const is not None else "--"
        out.append(
            f"{CELL_LABEL[cell]} & "
            f"{r['a']:.3f} $\\pm$ {r['a_std']:.3f} & "
            f"{r['b']:.3f} $\\pm$ {r['b_std']:.3f} & "
            f"{r['b'] - r['a']:+.3f} & {const_str} \\\\"
        )
    TEX_OUT.mkdir(parents=True, exist_ok=True)
    # \bottomrule closes the fragment (matching build_figs.py): \input leaves a trailing token
    # after the last \\, so a \bottomrule in the parent lands in a non-empty row and trips
    # "Misplaced \noalign".
    (TEX_OUT / "table_ablation.tex").write_text("\n".join(out) + "\n\\bottomrule\n")
    print(f"table  -> {TEX_OUT / 'table_ablation.tex'} ({n_seeds} seeds)")


def main() -> None:
    rows, n_seeds, per_seed = load_results()
    base = baselines()
    figure(rows, base, n_seeds, per_seed)
    table(rows, base, n_seeds)


if __name__ == "__main__":
    main()
