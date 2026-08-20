"""Reader for the RAW-TARGET rerun: does claim B survive on uncensored truth?

WHAT THIS READS. The per-row dumps written by ``probe_class_vs_cadence.py --arms full --raw``.
Every slicing decision lives here, not in the job: era split, cap sensitivity, the
matched-freshness baseline family, and significance are all functions of ``(ts, y_true)`` plus a
prediction vector, so they cost nothing and can be redone without the cluster.

THE FOUR THINGS IT DECIDES (readings fixed in the job spec BEFORE the run, and evaluated
mechanically at the bottom so they cannot be adjudicated after seeing the numbers):

  B1  claim B (cadence >> class) survives iff the cadence effect still dwarfs the class gap at
      matched cadence on sase, on raw targets, in MAE as well as R^2.
  B2  window sweep: MLP within ~0.1 of GBT at w >= 2000 => the xleap class effect was a small-n
      artefact. Gap persists at every window => trees genuinely win that cell.
  B3  seed spread: xleap mlp_rolling seed sd >~ 0.15 => +0.311 is unresolvable at one seed.
  B4  cadence dose: claim B predicts MONOTONE degradation with staleness over refit {50,200,1000}.
      A flat curve breaks the mechanism.

⚠ THREE RULES THIS SCRIPT ENFORCES IN CODE, each because breaking one already cost this project a
retracted claim:

 1. **Common mask.** Arms cold-start at different rows, and the early holdout is the contiguous,
    uncensored, harder era -- so scoring each arm on its own coverage compares them on different
    populations. Every table intersects first.
 2. **Matched freshness.** The reference is the BLOCKED LEVEL: the mean of the same window of labels
    the refit consumed, held for the same horizon. A fixed-window rolling mean is fresher or staler
    depending on the cell's delivery density; treating one as "the" baseline is what killed claim D.
 3. **A window is not a time.** 500 rows is ~46 min on sase but a median ~2 h / p90 ~5 d on xleap.
    Every window is reported in wall-clock minutes next to its row count.

⚠ ERA 0 IS THE LOAD-BEARING SLICE. It has ZERO censored rows even in the old prep, so era-0
conclusions are the ones that cannot move. Whole-holdout and post-restart numbers additionally sit
across a probable ACCELERATOR CHANGE (Run 26 = copper, SC down for LCLS-II-HE) -- that attribution is
circumstantial and unconfirmed, so this script slices by it and labels it, but never relabels on it.

Usage:  .venv/bin/python scripts/readers/plot_class_vs_cadence_raw.py --dir plots/class_vs_cadence_raw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from xfel.evaluate.freshness import (
    blocked_level,
    bootstrap_delta_r2,
    cap_arrays,
    common_mask,
    era_labels,
    format_era_windows,
    metric_set,
    persistence,
    rolling_mean,
    run_labels,
    window_span_minutes,
)

ROOT = Path.home() / "xfel"
OUT = ROOT / "artifacts" / "graphics" / "diagnostics" / "class_vs_cadence_raw.pdf"
CELLS = ("sase", "xleap")
ERA_GAP_DAYS = 30.0
WINDOW, REFIT_EVERY = 500, 200
HISTORY_WINDOWS = (200, 500)  # the baseline family gets a tuning budget too

# Cap sensitivity grid. NOT a prep decision -- prep runs uncapped and these are recomputed from the
# dumps with no refits. The conclusion must be invariant across the grid; if it is not, THAT is the
# finding and it gets reported, not tuned away.
#   0.859267  the OLD Tukey fence -- included so this rerun can reproduce the censored numbers from
#             raw dumps and show exactly what the bug did to each conclusion.
#   4.3       Run 26 copper SXU nominal maximum, from the projected run sheets. CIRCUMSTANTIAL and
#             unconfirmed -- a sensitivity, never a truth.
#   10, 20    the retired placeholders, kept only to span the range. Neither is blessed: the EM1K0
#             validity ceiling is genuinely unknown, which is why no cap is applied in prep.
CAPS: tuple[float | None, ...] = (None, 0.859267, 4.3, 10.0, 20.0)
CENSORING_FENCE = 0.859267


# --- loading -----------------------------------------------------------------
def load_cell(
    dump_dir: Path, cell: str
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """``(preds_by_arm, y_true_mJ, ts_ns, arm_meta)`` for one cell, all on one row order."""
    files = sorted(dump_dir.glob(f"*__{cell}_SXR_SC.npz"))
    if not files:
        raise SystemExit(f"no dumps for {cell} in {dump_dir}")
    preds: dict[str, np.ndarray] = {}
    meta: dict[str, dict] = {}
    y_ref = ts_ref = None
    for path in files:
        z = np.load(path, allow_pickle=True)
        order = np.argsort(z["ts_ns"])
        ts = z["ts_ns"][order]
        divisor = float(z["target_divisor"]) if "target_divisor" in z else 1.0
        offset = float(z["target_offset"]) if "target_offset" in z else 0.0
        y = z["y_true"][order] * divisor + offset
        p = z["y_pred"][order] * divisor + offset
        name = str(z["arm"])
        if y_ref is None:
            y_ref, ts_ref = y, ts
        elif not np.array_equal(ts, ts_ref):
            raise SystemExit(f"{path.name}: row set differs from the other arms -- cannot compare")
        preds[name] = p
        meta[name] = {k: (int(z[k]) if k in z else None) for k in ("window", "refit_every", "seed")}
        meta[name]["section"] = str(z["section"]) if "section" in z else "?"
    return preds, np.asarray(y_ref), np.asarray(ts_ref), meta


def slices(ts: np.ndarray) -> dict[str, np.ndarray]:
    """``{all, era0, post}`` masks, with the run-calendar cut cross-checked against the gap cut."""
    era = era_labels(ts, ERA_GAP_DAYS)
    e0 = era == era.min()
    # S1a: the split is per-cell by row count, so "era 0" is a different calendar period on each
    # cell -- always print what the windows MEAN in time before any side-by-side table.
    print(f"  [windows] {format_era_windows(ts, ERA_GAP_DAYS)}")
    runs = run_labels(ts)
    named = runs[runs != ""]
    if named.size:
        first_run = named[0]
        by_run = runs == first_run
        agree = float(np.mean(by_run == e0))
        note = f"gap cut vs LCLS run calendar: {100 * agree:.2f}% of rows agree"
        if agree < 0.999:
            note += (
                "  ⚠ THEY DISAGREE -- a machine change without a delivery gap; trust the calendar"
            )
        print(f"  [era] {note}")
    return {"all": np.ones(len(ts), bool), "era0": e0, "post": ~e0}


# --- scoring -----------------------------------------------------------------
def score_table(
    y: np.ndarray,
    preds: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    cap: float | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Metrics for every arm on the SHARED finite rows, per slice. Rule 1 lives here."""
    shared = common_mask(*preds.values()) & np.isfinite(y)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, p in preds.items():
        yc, pc = cap_arrays(y, p, cap)
        out[name] = {sl: metric_set(yc[shared & m], pc[shared & m]) for sl, m in masks.items()}
    return out


def baselines_for(y: np.ndarray, window: int, refit_every: int) -> dict[str, np.ndarray]:
    """The matched-freshness reference plus the tuned history family and persistence."""
    refs = {"blocked_level": blocked_level(y, window=window, refit_every=refit_every)}
    for w in HISTORY_WINDOWS:
        refs[f"roll_w{w}"] = rolling_mean(y, w)
    refs["persistence"] = persistence(y)
    return refs


def _row(label: str, m: dict[str, dict[str, float]]) -> str:
    return (
        f"  {label:<22}"
        + "".join(f"{m[sl]['r2']:>9.3f}{m[sl]['mae']:>9.4f}" for sl in ("all", "era0", "post"))
        + f"{m['all']['n']:>10,}"
    )


def _header() -> str:
    head = f"  {'arm':<22}" + "".join(f"{s:>18}" for s in ("ALL", "ERA 0", "POST-RESTART"))
    sub = f"  {'':<22}" + "".join(f"{'R2':>9}{'MAE':>9}" for _ in range(3)) + f"{'n':>10}"
    return head + "\n" + sub + "\n  " + "-" * 76


# --- the sections ------------------------------------------------------------
def headline(cell: str, y, ts, preds, meta, masks) -> dict:
    """Cadence baseline + the registered point + every matched-freshness reference."""
    seed = 42
    arms = {
        n: preds[n]
        for n in (
            f"gbt_once_s{seed}",
            f"mlp_once_s{seed}",
            f"gbt_w{WINDOW}_r{REFIT_EVERY}_s{seed}",
            f"mlp_w{WINDOW}_r{REFIT_EVERY}_s{seed}",
        )
        if n in preds
    }
    refs = baselines_for(y, WINDOW, REFIT_EVERY)
    table = score_table(y, {**arms, **refs}, masks)

    span = window_span_minutes(ts, WINDOW)
    print(f"\n=== {cell.upper()} — headline (w={WINDOW}, refit={REFIT_EVERY}) ===")
    print(
        f"  what {WINDOW} rows MEAN in time on this cell: median {span['median_min']:.0f} min, "
        f"p90 {span['p90_min']:.0f} min, max {span['max_min']:.0f} min"
    )
    print(_header())
    for name in arms:
        print(_row(name, table[name]))
    print("  " + "-" * 76)
    for name in refs:
        star = " *" if name == "blocked_level" else ""
        print(_row(name + star, table[name]))
    print("  * blocked_level is the ONLY matched-information reference: the mean of the same")
    print("    labels the refit consumed, held for the same horizon. The roll_* rows are FRESHER")
    print("    or staler depending on delivery density -- context, never the yardstick.")
    return table


def cap_sensitivity(cell: str, y, preds, masks) -> dict:
    """Recompute the headline comparison at every cap. No refits -- this is free."""
    seed = 42
    gbt = f"gbt_w{WINDOW}_r{REFIT_EVERY}_s{seed}"
    if gbt not in preds:
        return {}
    refs = baselines_for(y, WINDOW, REFIT_EVERY)
    group = {gbt: preds[gbt], "blocked_level": refs["blocked_level"]}
    print(f"\n--- {cell}: cap sensitivity (controls beyond matched-freshness history) ---")
    print(f"  {'cap (mJ)':<12}{'n>cap':>10}{'%':>8}{'delta R2 all':>15}{'delta R2 era0':>15}")
    out = {}
    for cap in CAPS:
        t = score_table(y, group, masks, cap=cap)
        d_all = t[gbt]["all"]["r2"] - t["blocked_level"]["all"]["r2"]
        d_e0 = t[gbt]["era0"]["r2"] - t["blocked_level"]["era0"]["r2"]
        n_over = int(np.sum(y > cap)) if cap is not None else 0
        label = "none" if cap is None else f"{cap:g}"
        flag = "  <- the OLD prep fence" if cap == CENSORING_FENCE else ""
        print(
            f"  {label:<12}{n_over:>10,}{100.0 * n_over / len(y):>7.2f}%"
            f"{d_all:>15.3f}{d_e0:>15.3f}{flag}"
        )
        out[label] = {"delta_all": d_all, "delta_era0": d_e0, "n_over": n_over}
    signs = {np.sign(v["delta_era0"]) for v in out.values() if np.isfinite(v["delta_era0"])}
    print(
        "  VERDICT: era-0 conclusion is "
        + (
            "INVARIANT across the cap grid."
            if len(signs) <= 1
            else "⚠ NOT INVARIANT -- that is the finding; report it, do not tune it away."
        )
    )
    return out


def sweep_table(cell: str, y, ts, preds, meta, masks, section: str, title: str) -> dict:
    """One 1-D section (window or dose), each arm against ITS OWN matched blocked level."""
    arms = {n: p for n, p in preds.items() if meta[n]["section"] == section}
    if not arms:
        return {}
    print(f"\n--- {cell}: {title} ---")
    print(
        f"  {'arm':<24}{'window(min)':>13}{'R2 all':>9}{'R2 era0':>10}{'vs matched':>12}{'n era0':>9}"
    )
    out = {}
    for name in sorted(arms, key=lambda n: (meta[n]["window"], meta[n]["refit_every"], n)):
        w, r = meta[name]["window"], meta[name]["refit_every"]
        ref = blocked_level(y, window=w, refit_every=r)
        t = score_table(y, {name: preds[name], "ref": ref}, masks)
        span = window_span_minutes(ts, w)
        d_e0 = t[name]["era0"]["r2"] - t["ref"]["era0"]["r2"]
        print(
            f"  {name:<24}{span['median_min']:>13.0f}{t[name]['all']['r2']:>9.3f}"
            f"{t[name]['era0']['r2']:>10.3f}{d_e0:>12.3f}{t[name]['era0']['n']:>9,}"
        )
        out[name] = {
            "r2_all": t[name]["all"]["r2"],
            "r2_era0": t[name]["era0"]["r2"],
            "vs_matched_era0": d_e0,
            "window": w,
            "refit_every": r,
            "seed": meta[name]["seed"],
            "n_era0": t[name]["era0"]["n"],
        }
        if t[name]["era0"]["n"] == 0:
            print(f"    ⚠ w={w} cold-starts past the whole of era 0 on this cell -- era-0 is N/A")
    return out


def significance(cell: str, y, preds, masks) -> dict:
    """Moving-block bootstrap vs the matched-freshness level, at every block size.

    'Clearly beats' means the CI excludes zero at EVERY block size -- fixed in the job spec before
    the run, so it cannot be relaxed afterwards.
    """
    seed = 42
    gbt = f"gbt_w{WINDOW}_r{REFIT_EVERY}_s{seed}"
    if gbt not in preds:
        return {}
    ref = blocked_level(y, window=WINDOW, refit_every=REFIT_EVERY)
    print(f"\n--- {cell}: significance vs the matched-freshness level (moving-block bootstrap) ---")
    print(f"  {'slice':<8}{'block':>7}{'delta R2':>11}{'95% CI':>22}{'P(delta<=0)':>13}")
    out = {}
    for sl in ("all", "era0"):
        m = masks[sl]
        for block in (200, 500, 1000):
            b = bootstrap_delta_r2(
                np.where(m, y, np.nan),
                np.where(m, preds[gbt], np.nan),
                np.where(m, ref, np.nan),
                block=block,
                n_boot=400,
                seed=7,
            )
            ci = "[{:+.3f}, {:+.3f}]".format(b["lo"], b["hi"])
            print(f"  {sl:<8}{block:>7}{b['delta']:>11.3f}{ci:>22}{b['p_le_zero']:>13.3f}")
            out[f"{sl}_b{block}"] = b
    for sl in ("all", "era0"):
        cis = [out[f"{sl}_b{b}"] for b in (200, 500, 1000) if f"{sl}_b{b}" in out]
        clear = all(np.isfinite(c["lo"]) and c["lo"] > 0 for c in cis) and bool(cis)
        # The parenthetical must track the verdict. It used to be a fixed string, so a NEGATIVE
        # result printed as "does NOT clearly beat ... (CI excludes zero at every block size)" --
        # a self-contradiction sitting in a results printout, which is exactly where a reader
        # skims and quotes. Name the blocks that failed instead.
        if clear:
            why = "CI excludes zero at every block size"
        else:
            failed = [str(c["block"]) for c in cis if not (np.isfinite(c["lo"]) and c["lo"] > 0)]
            why = f"CI includes zero at block {', '.join(failed)}" if failed else "no blocks scored"
        print(
            f"  VERDICT [{sl}]: {'CLEARLY BEATS' if clear else 'does NOT clearly beat'} "
            f"matched-freshness history ({why})."
        )
        out[f"verdict_{sl}"] = clear
    return out


def readings(cell: str, head: dict, arms: dict) -> None:
    """Evaluate the pre-stated readings mechanically.

    ⚠ Series are selected by PARAMETERS, never by which section a run was filed under. The sections
    dedup the shared registered point (w=500, refit=200, seed 42) into the window sweep, so a
    section-keyed series silently drops a point -- which is how B4's monotonicity check skipped
    without reporting that it had. Anything with too few points now says so out loud.
    """
    seed = 42
    print(f"\n--- {cell}: PRE-STATED READINGS ---")
    gbt_r, mlp_r = f"gbt_w{WINDOW}_r{REFIT_EVERY}_s{seed}", f"mlp_w{WINDOW}_r{REFIT_EVERY}_s{seed}"
    gbt_o = f"gbt_once_s{seed}"
    if all(k in head for k in (gbt_r, gbt_o, mlp_r)):
        for sl in ("all", "era0"):
            cad = head[gbt_r][sl]["r2"] - head[gbt_o][sl]["r2"]
            cls = head[gbt_r][sl]["r2"] - head[mlp_r][sl]["r2"]
            cad_mae = head[gbt_o][sl]["mae"] - head[gbt_r][sl]["mae"]
            cls_mae = head[mlp_r][sl]["mae"] - head[gbt_r][sl]["mae"]
            verdict = (
                "SURVIVES" if abs(cad) > abs(cls) and cad_mae > cls_mae else "DOES NOT survive"
            )
            print(
                f"  B1 [{sl}] cadence {cad:+.3f} R2 / {cad_mae:+.4f} MAE  vs  class {cls:+.3f} / "
                f"{cls_mae:+.4f}  ->  claim B {verdict} on this slice"
            )

    def _match(prefix: str, **fixed) -> dict:
        return {
            n: v
            for n, v in arms.items()
            if n.startswith(prefix) and all(v.get(k) == val for k, val in fixed.items())
        }

    # B2 -- window sweep at the registered cadence/seed.
    mlps = _match("mlp_w", refit_every=REFIT_EVERY, seed=seed)
    gaps = {
        v["window"]: v["r2_era0"] - mlps[n.replace("gbt", "mlp", 1)]["r2_era0"]
        for n, v in _match("gbt_w", refit_every=REFIT_EVERY, seed=seed).items()
        if n.replace("gbt", "mlp", 1) in mlps
    }
    for w, g in sorted(gaps.items()):
        print(
            f"  B2 w={w:<6} GBT-MLP era-0 gap {g:+.3f}"
            + ("  -> within 0.1: small-n artefact" if abs(g) <= 0.1 else "  -> gap persists")
        )

    # B3 -- seed spread at the registered point.
    vals = [v["r2_era0"] for v in _match("mlp_w", window=WINDOW, refit_every=REFIT_EVERY).values()]
    if len(vals) > 1:
        sd = float(np.std(vals, ddof=1))
        print(
            f"  B3 mlp_rolling era-0 R2 seed sd = {sd:.3f} over {len(vals)} seeds"
            + ("  -> ⚠ UNRESOLVABLE at one seed" if sd >= 0.15 else "  -> resolvable")
        )
    else:
        print(f"  B3 SKIPPED -- only {len(vals)} seed(s) present, need >= 2")

    # B4 -- cadence dose at the registered window/seed. Claim B predicts MONOTONE decay.
    pts = sorted(
        (v["refit_every"], v["r2_era0"]) for v in _match("gbt_w", window=WINDOW, seed=seed).values()
    )
    if len(pts) >= 3:
        r2s = [p[1] for p in pts]
        mono = all(a >= b for a, b in zip(r2s, r2s[1:]))
        print(
            f"  B4 dose (refit {[p[0] for p in pts]}) era-0 R2 {[f'{v:+.3f}' for v in r2s]}"
            + ("  -> MONOTONE, mechanism holds" if mono else "  -> ⚠ NOT monotone, breaks B")
        )
    else:
        print(f"  B4 SKIPPED -- only {len(pts)} cadence point(s), need >= 3")


def figure(summary: dict, out: Path) -> None:
    """Two panels per cell: the cadence slopegraph, and the cap-sensitivity invariance strip.

    The second panel is the one this rerun exists for. If the era-0 margin over matched-freshness
    history is a flat line across the cap grid, the conclusion does not depend on where the target's
    tail is cut -- which is the whole question the censoring bug raised. A sloped line is the finding.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = 42
    gbt_r, mlp_r = f"gbt_w{WINDOW}_r{REFIT_EVERY}_s{seed}", f"mlp_w{WINDOW}_r{REFIT_EVERY}_s{seed}"
    gbt_o, mlp_o = f"gbt_once_s{seed}", f"mlp_once_s{seed}"
    style = {"gbt": ("#1f77b4", "o", "GBT (trees)"), "mlp": ("#d62728", "s", "MLP (neural net)")}

    fig, axes = plt.subplots(2, len(CELLS), figsize=(9.0, 7.4))
    for col, cell in enumerate(CELLS):
        head = summary[cell]["headline"]
        ax = axes[0, col]
        seen: list[float] = [0.0]
        for kind, once, roll in (("gbt", gbt_o, gbt_r), ("mlp", mlp_o, mlp_r)):
            if once not in head or roll not in head:
                continue
            ys = [head[once]["era0"]["r2"], head[roll]["era0"]["r2"]]
            seen += ys
            c, mk, lab = style[kind]
            ax.plot([0, 1], ys, color=c, marker=mk, lw=2.2, ms=8, label=lab, zorder=3)
        for key, colr, ls, lab in (
            ("blocked_level", "#2ca02c", "-.", "history @ MATCHED freshness"),
            ("roll_w200", "#9467bd", (0, (3, 2)), "history, FRESHER (w=200)"),
            ("persistence", "#8c564b", ":", "persistence"),
        ):
            if key in head:
                v = head[key]["era0"]["r2"]
                seen.append(v)
                ax.axhline(v, color=colr, lw=1.2, ls=ls, zorder=1, label=lab if col == 0 else None)
        lo, hi = min(seen), max(seen)
        pad = 0.14 * (hi - lo) if hi > lo else 0.1
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["fit ONCE", f"REFIT every {REFIT_EVERY}"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_title(f"{cell} — era 0 (uncensored, deployment case)", fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        if col == 0:
            ax.set_ylabel("$R^2$ vs holdout mean")

        ax = axes[1, col]
        caps = summary[cell]["caps"]
        if caps:
            labels = list(caps)
            d_e0 = [caps[k]["delta_era0"] for k in labels]
            d_all = [caps[k]["delta_all"] for k in labels]
            x = np.arange(len(labels))
            ax.plot(x, d_e0, "o-", color="#1f77b4", lw=2.0, label="era 0 (uncensored)")
            ax.plot(x, d_all, "s--", color="0.55", lw=1.5, label="whole holdout")
            ax.axhline(0.0, color="0.35", lw=1.0, ls="--")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_xlabel("target cap (mJ) — post-hoc sensitivity, never applied in prep")
            ax.grid(alpha=0.25, axis="y")
            if col == 0:
                ax.set_ylabel("$\\Delta R^2$ vs matched-freshness history")
            ax.set_title(f"{cell} — is the conclusion cap-invariant?", fontsize=10)
            if col == 0:
                ax.legend(fontsize=8, frameon=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(
        "Raw-target rerun — does the cadence result survive UNCENSORED truth?\n"
        "target never winsorized; judge every arm against history at its own staleness",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "plots" / "class_vs_cadence_raw"))
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    dump_dir = Path(args.dir)

    print("RAW-TARGET RERUN — claim B, the xleap staleness claim, and the class-effect confound.")
    print("R^2 is scale-invariant; RMSE/MAE/median-AE are in mJ.")
    print("⚠ Era 0 is the only slice with ZERO censored rows even under the old prep, and the only")
    print("  one not spanning the probable Run 25 -> Run 26 accelerator change. Prefer it.\n")

    summary: dict = {}
    for cell in CELLS:
        preds, y, ts, meta = load_cell(dump_dir, cell)
        masks = slices(ts)
        head = headline(cell, y, ts, preds, meta, masks)
        caps = cap_sensitivity(cell, y, preds, masks)
        windows = sweep_table(cell, y, ts, preds, meta, masks, "window", "window sweep (B2)")
        dose = sweep_table(cell, y, ts, preds, meta, masks, "dose", "cadence dose (B4)")
        seeds = sweep_table(cell, y, ts, preds, meta, masks, "seed", "seed spread (B3)")
        tuned = sweep_table(cell, y, ts, preds, meta, masks, "tuned", "tuned small-n MLP")
        sig = significance(cell, y, preds, masks)
        readings(cell, head, {**windows, **dose, **seeds, **tuned})
        summary[cell] = {
            "headline": head,
            "caps": caps,
            "windows": windows,
            "dose": dose,
            "seeds": seeds,
            "tuned": tuned,
            "significance": sig,
        }

    out_json = dump_dir / "raw_rerun_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {out_json}")
    if not args.no_figure:
        figure(summary, OUT)
    print(
        "\nCOROLLARY that belongs in every write-up: persistence scores R^2 ~0.95-0.97 here. Where a\n"
        "low-latency intensity readback exists, a trivial tracker beats every model in this project.\n"
        "The surrogate's niche is horizons and latencies where that readback is NOT available."
    )


if __name__ == "__main__":
    main()
