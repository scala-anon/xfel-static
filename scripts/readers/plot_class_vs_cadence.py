"""D-11 reader: does MODEL CLASS or REFIT CADENCE carry the result?

THE QUESTION THIS CLOSES. A causally-refit GBT reached R^2 0.81 (sase) / 0.54 (xleap) while every
neural regime sat below zero in the deployment era. That was read as "the limit is model class" -- but
the two setups differed in TWO ways at once (tree vs net, AND refit-every-200-rows vs warm-start-once)
and only the first had ever been varied. ``probe_class_vs_cadence.py`` fills the missing corners.

⚠ R^2 IS SCALE-INVARIANT under an affine target transform (both MSE and Var pick up the same a^2, and
b cancels), so the R^2 values here are directly comparable to the mJ table in ``print_metrics_table.py``
despite this probe running in prepared units. RMSE is NOT -- it is multiplied by the scale below.

⚠ ERA SPLIT (D-8). The holdout straddles a multi-month shutdown; 60% of sase rows and 75% of xleap
rows are on the far side, after the machine returned at ~3x intensity. The ``era 0`` panel is the
contiguous run period -- the only situation you would ever deploy into -- and is where a fit-once
model has its least unfair test. If cadence still dominates inside era 0, the effect is not an
artefact of asking a static model to survive a shutdown.

Usage:  .venv/bin/python scripts/readers/plot_class_vs_cadence.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from xfel.evaluate.freshness import format_era_windows

ROOT = Path.home() / "xfel"
D11 = Path(os.environ.get("XFEL_D11_DIR", str(ROOT / "plots" / "class_vs_cadence")))
GRID = Path(os.environ.get("XFEL_GRID_DIR", str(ROOT / "plots" / "continual_sxr_v2_gamma_grid")))
OUT = ROOT / "artifacts" / "graphics" / "diagnostics" / "class_vs_cadence.pdf"
CELLS = ("sase", "xleap")
CLASSES = ("gbt", "mlp")
CADENCES = ("once", "rolling")
ERA_GAP_DAYS = 30.0
# ⚠ MUST mirror probe_class_vs_cadence.py. The blocked-level baseline is only "matched information"
# if it consumes the same window on the same refit instants the model did; drift these apart and the
# comparison silently becomes unfair in one direction or the other.
WINDOW = 500
REFIT_EVERY = 200


def era0_mask(ts_ns: np.ndarray) -> np.ndarray:
    """True for rows in the era contiguous with training -- eras cut at gaps > 30 d (D-8)."""
    era = np.concatenate([[0], np.cumsum(np.diff(ts_ns) / 1e9 / 86400.0 > ERA_GAP_DAYS)])
    return era == 0


def scale_to_mj(cell: str, y_scaled: np.ndarray, ts_ns: np.ndarray) -> float:
    """Slope of ``y_mJ = a * y_scaled`` fitted against the registered grid's own mJ dump.

    Not assumed -- fitted on the identical rows and rejected if it is not affine, the same guard
    ``print_metrics_table.py`` uses. Only RMSE/MAE need it; R^2 is invariant.
    """
    z = np.load(GRID / f"s0_f0/frozen__{cell}_SXR_SC.npz", allow_pickle=True)
    og, ob = np.argsort(z["ts_ns"]), np.argsort(ts_ns)
    a, b = np.polyfit(y_scaled[ob], z["y_true"][og], 1)
    resid = float(np.max(np.abs(np.polyval([a, b], y_scaled[ob]) - z["y_true"][og])))
    if resid > 1e-4:
        raise SystemExit(
            f"{cell}: scaled->mJ map is not affine (resid {resid:.2e}) -- do not trust"
        )
    return float(a)


def nn_reference(cell: str, regime: str = "frozen") -> dict[str, float]:
    """Median R^2 of an NN regime over the 20 registered grid cells, all-holdout and era 0."""
    import glob

    z = np.load(GRID / f"s0_f0/{regime}__{cell}_SXR_SC.npz", allow_pickle=True)
    e0 = era0_mask(np.sort(z["ts_ns"]))
    got: dict[str, list[float]] = {"all": [], "era0": []}
    for path in sorted(glob.glob(str(GRID / f"s*_f*/{regime}__{cell}_SXR_SC.npz"))):
        zz = np.load(path, allow_pickle=True)
        oo = np.argsort(zz["ts_ns"])
        y, p = zz["y_true"][oo], zz["y_pred"][oo]
        got["all"].append(r2(y, p))
        got["era0"].append(r2(y[e0], p[e0]))
    return {k: float(np.median(v)) for k, v in got.items()}


def r2(y: np.ndarray, p: np.ndarray) -> float:
    var = float(np.var(y))
    return float(1.0 - np.mean((p - y) ** 2) / var) if var > 0 else float("nan")


def blocked_level_ref(y: np.ndarray, window: int = WINDOW, every: int = REFIT_EVERY) -> np.ndarray:
    """MATCHED-INFORMATION reference: mean(y[t-window:t]) held constant for the next `every` rows.

    ⚠ THIS IS THE ONLY FAIR HISTORY BASELINE, and getting it wrong killed a claim (audit 2026-08-09).
    A rolling refit absorbs the recent target LEVEL through its own labels, so "refitting wins" can
    look like "the controls work" when it is really "recent history is the signal". To separate them
    the reference must consume *exactly* the labels the refit consumed -- same window, same staleness,
    refreshed at the same instants. Nothing fresher.

    The original version of this function used a *fresh* 500-row mean recomputed every row, which is
    strictly MORE information than the model had. It happened to be roughly fair on sase (a 500-row
    window spans ~46 min there) and was a strawman on xleap, where sparse delivery makes the same 500
    rows span a median of 123 min and a p90 of ~5 days. Against a merely-retuned history model
    (w=200) the xleap GBT LOSES by 0.197; against this matched-freshness one it WINS by 0.454.
    """
    out = np.full(len(y), np.nan)
    for t in range(window, len(y), every):
        out[t : t + every] = y[t - window : t].mean()
    return out


def fresh_history_ref(y: np.ndarray, window: int) -> np.ndarray:
    """Causal mean of the previous `window` samples, recomputed EVERY row.

    Context only, never a target: it uses fresher supervision than any model here, so beating it is
    not required and losing to it is not a defect. Reported so the figure cannot be read as "we beat
    target history" -- with a shorter window, or plain persistence, history wins outright on both
    cells (xleap persistence R^2 = 0.965).
    """
    import pandas as pd

    return pd.Series(y).shift(1).rolling(window, min_periods=1).mean().to_numpy()


def collect(cell: str) -> tuple[dict[str, dict[str, dict[str, float]]], int, int]:
    """``{arm: {slice: {r2, rmse_mj}}}`` plus era-0 / post-shutdown row counts."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    scale = None
    n0 = n1 = 0
    for kind in CLASSES:
        for cadence in CADENCES:
            arm = f"{kind}_{cadence}"
            z = np.load(D11 / f"{arm}__{cell}_SXR_SC.npz", allow_pickle=True)
            oo = np.argsort(z["ts_ns"])
            ts, y, p = z["ts_ns"][oo], z["y_true"][oo], z["y_pred"][oo]
            if scale is None:
                scale = scale_to_mj(cell, z["y_true"], z["ts_ns"])
                e0_all = era0_mask(ts)
                n0, n1 = int(e0_all.sum()), int((~e0_all).sum())
            e0 = era0_mask(ts)
            # The rolling arms carry a cold-start NaN over the first window; drop it consistently.
            ok = np.isfinite(p)
            out[arm] = {}
            for name, sel in (("all", ok), ("era0", ok & e0), ("post", ok & ~e0)):
                yy, pp = y[sel], p[sel]
                out[arm][name] = {
                    "r2": r2(yy, pp),
                    "rmse_mj": float(np.sqrt(np.mean((pp - yy) ** 2)) * scale),
                    "n": int(sel.sum()),
                }
    # History-only references on the identical rows. `blocked_level` is the matched-information one
    # and the only fair comparison; the fresh means are context, deliberately advantaged.
    z = np.load(D11 / f"gbt_once__{cell}_SXR_SC.npz", allow_pickle=True)
    oo = np.argsort(z["ts_ns"])
    ts, y = z["ts_ns"][oo], z["y_true"][oo]
    e0 = era0_mask(ts)
    for name, pred in (
        ("blocked_level", blocked_level_ref(y)),
        ("fresh_w500", fresh_history_ref(y, 500)),
        ("fresh_w200", fresh_history_ref(y, 200)),
        ("persistence", fresh_history_ref(y, 1)),
    ):
        ok = np.isfinite(pred)
        out[name] = {
            s: {
                "r2": r2(y[sel], pred[sel]),
                "rmse_mj": float(np.sqrt(np.mean((pred[sel] - y[sel]) ** 2)) * float(scale)),
                "n": int(sel.sum()),
            }
            for s, sel in (("all", ok), ("era0", ok & e0), ("post", ok & ~e0))
        }
    return out, n0, n1


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {c: collect(c) for c in CELLS}
    frozen = {c: nn_reference(c) for c in CELLS}

    print("\nD-11: MODEL CLASS vs REFIT CADENCE.  R^2 vs the holdout mean (scale-invariant);")
    print("RMSE in mJ.  'era 0' = the contiguous run period, i.e. the deployment case (D-8).\n")
    for cell in CELLS:
        rows, n0, n1 = data[cell]
        print(f"=== {cell.upper()}   era 0 {n0:,} rows | post-shutdown {n1:,} rows")
        # S1a: the split is per-cell by row count, so "era 0" is a DIFFERENT calendar period on
        # each cell -- state each cell's windows so the side-by-side cannot read as contemporaneous.
        z = np.load(D11 / f"gbt_once__{cell}_SXR_SC.npz", allow_pickle=True)
        print(f"    [windows] {format_era_windows(np.sort(z['ts_ns']), ERA_GAP_DAYS)}")
        print(
            f"  {'arm':<14}{'R2 all':>9}{'R2 era0':>10}{'R2 post':>10}{'RMSE all':>11}{'RMSE e0':>10}"
        )
        print(f"  {'-' * 14}{'-' * 9}{'-' * 10}{'-' * 10}{'-' * 11}{'-' * 10}")
        for kind in CLASSES:
            for cadence in CADENCES:
                m = rows[f"{kind}_{cadence}"]
                print(
                    f"  {kind + '_' + cadence:<14}{m['all']['r2']:>9.3f}{m['era0']['r2']:>10.3f}"
                    f"{m['post']['r2']:>10.3f}{m['all']['rmse_mj']:>11.4f}{m['era0']['rmse_mj']:>10.4f}"
                )
        for key, label in (
            ("blocked_level", "blocked level *"),
            ("fresh_w500", "fresh roll w=500"),
            ("fresh_w200", "fresh roll w=200"),
            ("persistence", "persistence"),
        ):
            m = rows[key]
            print(
                f"  {label:<14}{m['all']['r2']:>9.3f}{m['era0']['r2']:>10.3f}"
                f"{m['post']['r2']:>10.3f}{m['all']['rmse_mj']:>11.4f}{m['era0']['rmse_mj']:>10.4f}"
            )
        print(f"  {'NN frozen (ref)':<14}{frozen[cell]['all']:>9.3f}{frozen[cell]['era0']:>10.3f}")
        print("  * the only MATCHED-INFORMATION baseline; the fresh rolls see fresher labels")
        for sl in ("all", "era0"):
            cad_g = rows["gbt_rolling"][sl]["r2"] - rows["gbt_once"][sl]["r2"]
            cad_m = rows["mlp_rolling"][sl]["r2"] - rows["mlp_once"][sl]["r2"]
            cls_r = rows["gbt_rolling"][sl]["r2"] - rows["mlp_rolling"][sl]["r2"]
            vs_blk = rows["gbt_rolling"][sl]["r2"] - rows["blocked_level"][sl]["r2"]
            print(
                f"  [{sl}] cadence effect: gbt {cad_g:+.3f}, mlp {cad_m:+.3f}  |  "
                f"class effect (rolling) {cls_r:+.3f}  |  "
                f"⭐ controls beyond matched-freshness history {vs_blk:+.3f}"
            )
        print()

    # --- figure: a slopegraph per (slice, cell). The cadence axis is the x-axis, so the effect
    # under test is the SLOPE and the class effect is the vertical gap between the two lines.
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.2), sharex=True)
    style = {"gbt": ("#1f77b4", "o", "GBT (trees)"), "mlp": ("#d62728", "s", "MLP (neural net)")}
    for r, sl in enumerate(("all", "era0")):
        for c, cell in enumerate(CELLS):
            ax = axes[r, c]
            rows, n0, n1 = data[cell]
            blk_r2 = rows["blocked_level"][sl]["r2"]
            fresh_r2 = rows["fresh_w200"][sl]["r2"]
            seen = [blk_r2, fresh_r2, frozen[cell][sl], 0.0]
            for kind in CLASSES:
                ys = [rows[f"{kind}_{cad}"][sl]["r2"] for cad in CADENCES]
                seen += ys
                col, mk, lab = style[kind]
                ax.plot([0, 1], ys, color=col, marker=mk, lw=2.2, ms=8, label=lab, zorder=3)
                for xi, yi in zip((0, 1), ys):
                    ax.annotate(
                        f"{yi:+.2f}",
                        (xi, yi),
                        textcoords="offset points",
                        xytext=(-34 if xi == 0 else 34, 4 if kind == "gbt" else -13),
                        ha="center",
                        fontsize=9.5,
                        color=col,
                        fontweight="bold",
                        zorder=6,  # above the reference box, which can reach them on xleap era 0
                    )
            # Reference lines, listed in a corner box rather than labelled inline: on some panels
            # two of them sit ~1% of the axis apart (sase era 0: 0.725 vs 0.793) and any inline text
            # collides no matter how the x offsets are staggered.
            refs = (
                (blk_r2, "#2ca02c", "-.", "history @ MATCHED freshness"),
                (fresh_r2, "#9467bd", (0, (3, 2)), "history, FRESHER (w=200)"),
                (frozen[cell][sl], "0.55", ":", "our NN, frozen"),
                (0.0, "0.35", "--", "constant predictor"),
            )
            for y_ref, colr, lsr, _ in refs:
                ax.axhline(y_ref, color=colr, lw=1.2, ls=lsr, zorder=1)
            # Top-left: the slopegraphs all rise left-to-right, so that corner is free on every
            # panel, while the lower-right sat on top of the mlp_rolling value label.
            ax.text(
                0.015,
                0.98,
                "\n".join(f"{txt}: {y_ref:+.2f}" for y_ref, _, _, txt in refs),
                transform=ax.transAxes,
                fontsize=7.0,
                va="top",
                ha="left",
                linespacing=1.5,
                bbox={"fc": "white", "ec": "0.8", "alpha": 0.88, "pad": 2.5},
                zorder=5,
            )
            lo, hi = min(seen), max(seen)
            pad = 0.14 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(
                ["fit ONCE\non the train block", "REFIT every 200 rows\non trailing 500"]
            )
            ax.set_xlim(-0.30, 1.30)
            n = n0 if sl == "era0" else n0 + n1
            title = "whole holdout" if sl == "all" else "era 0 (deployment case)"
            ax.set_title(f"{cell}  —  {title}   [{n:,} rows]", fontsize=10)
            if c == 0:
                ax.set_ylabel("$R^2$ vs holdout mean")
            ax.grid(alpha=0.25, axis="y")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9.5, frameon=False)
    fig.suptitle(
        "D-11  Accuracy is set by SUPERVISION FRESHNESS, not by architecture\n"
        "identical rows, features and holdout — only the model class and the refit schedule move",
        fontsize=11.5,
    )
    fig.text(
        0.5,
        0.038,
        "Judge the models against the GREEN line (history at the same staleness they had). "
        "sase: the controls add nothing in-era (+0.00); xleap: they add +0.32.\n"
        "The PURPLE line uses fresher labels than any model here — context, never a target: "
        "where a low-latency readback exists, tracking it beats everything.",
        ha="center",
        fontsize=8.0,
        style="italic",
        color="0.25",
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.925))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
