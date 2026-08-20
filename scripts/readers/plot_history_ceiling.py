"""Reader for the CEILING run: what does the field-standard (history-fed) configuration achieve?

⚠⚠ EVERY NUMBER THIS PRINTS EXCEPT THE ``controls`` AND ``controls_mode`` ROWS COMES FROM A
MONITORING CONFIGURATION (and so do the persistence / rolling-mean / blocked-level references).
Arms with a history block consume recently MEASURED pulse energy at inference time, so they answer
"what is the machine delivering next" and not "what happens if I set X". They bound what is
achievable on this corpus; they do not replace the controls-only work and must not be reported as
if they did. The script prints that sentence again at the end so it cannot fall off a copy-paste.

WHAT IT DECIDES, mechanically, against readings fixed in the sbatch header before the run:

  H1  the ceiling exists            history_controls - controls, era 0, both cells
  H2  ***4 vs 3***                  history_controls_mode - history_controls: does MODE help once
                                    you have history? Bootstrapped at blocks {200, 500, 1000}.
  H3  corroboration (5 vs 2)        history_mode - history: same question without the controls
  H4  scope control                 is the H2 margin ROUTING (hpool only) or physics (both scopes)?
  H5  cadence vs features           does the readback substitute for refitting?
  H6  references                    persistence / tuned rolling means / matched-freshness level
  H8  cap invariance                the H2 verdict at every cap in the grid

THREE RULES ENFORCED IN CODE, each because breaking one already cost this project a retracted claim:
 1. **Common mask.** Arms cold-start at different rows and the early holdout is the harder era, so
    every table intersects the finite rows of every arm first.
 2. **Matched freshness.** The reference is the BLOCKED LEVEL -- the mean of the same window of
    labels a rolling refit consumed, held for the same horizon. A fixed-window rolling mean is
    fresher or staler depending on delivery density; treating one as "the" baseline killed claim D.
 3. **A window is not a time.** Every row window is reported in wall-clock minutes for the cell
    being scored.

⚠ ERA 0 IS THE LOAD-BEARING SLICE: zero censored rows even under the old prep, and it does not span
the probable Run 25 -> Run 26 accelerator change. Prefer it; treat whole-holdout numbers as context.

Usage:  .venv/bin/python scripts/readers/plot_history_ceiling.py --dir plots/history_ceiling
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
    window_span_minutes,
)
from xfel.evaluate.history import CORROBORATING_PAIR, PRIMARY_PAIR

ROOT = Path.home() / "xfel"
OUT = ROOT / "artifacts" / "graphics" / "diagnostics" / "history_ceiling.pdf"
CELLS = ("sase", "xleap")
ERA_GAP_DAYS = 30.0
WINDOW, REFIT_EVERY = 500, 200
HISTORY_WINDOWS = (200, 500)  # the baseline family gets a tuning budget too
BOOTSTRAP_BLOCKS = (200, 500, 1000)
SCOPES = ("hpool", "hcell")

# H2's materiality floor. A delta below this is "detectable but operationally negligible" even when
# its CI excludes zero -- say it in those words rather than calling it a win.
MODE_MATERIAL = 0.02
# H1's threshold: how much era-0 R^2 the history block must add over controls-only.
CEILING_MIN_GAIN = 0.30
# H7's tripwire width on the pooled controls-only arm.
TRIPWIRE = 0.20

CAPS: tuple[float | None, ...] = (None, 0.859267, 4.3, 10.0, 20.0)
CENSORING_FENCE = 0.859267

FEATURE_ORDER = (
    "controls",
    "history",
    "history_controls",
    "history_controls_mode",
    "history_mode",
    "controls_mode",
)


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
        name = str(z["arm"])
        if y_ref is None:
            y_ref, ts_ref = y, ts
        elif not np.array_equal(ts, ts_ref):
            raise SystemExit(f"{path.name}: row set differs from the other arms -- cannot compare")
        preds[name] = z["y_pred"][order] * divisor + offset
        meta[name] = {
            "kind": str(z["kind"]) if "kind" in z else "?",
            "cadence": str(z["cadence"]) if "cadence" in z else "?",
            "features": str(z["features"]) if "features" in z else "?",
            "scope": str(z["history_scope"]) if "history_scope" in z else "none",
            "window": int(z["window"]) if "window" in z else WINDOW,
            "refit_every": int(z["refit_every"]) if "refit_every" in z else REFIT_EVERY,
        }
    return preds, np.asarray(y_ref), np.asarray(ts_ref), meta


def arm_of(meta: dict, *, kind: str, cadence: str, features: str, scope: str | None) -> str | None:
    """Find the dumped arm name matching a (kind, cadence, features, scope) tuple."""
    for name, m in meta.items():
        if m["kind"] != kind or m["cadence"] != cadence or m["features"] != features:
            continue
        if scope is None or m["scope"] in (scope, "none"):
            return name
    return None


def slices(ts: np.ndarray) -> dict[str, np.ndarray]:
    """``{all, era0, post}`` masks. The era windows are printed, never assumed."""
    era = era_labels(ts, ERA_GAP_DAYS)
    e0 = era == era.min()
    print(f"  [windows] {format_era_windows(ts, ERA_GAP_DAYS)}")
    return {"all": np.ones(len(ts), bool), "era0": e0, "post": ~e0}


# --- scoring -----------------------------------------------------------------
def baselines_for(y: np.ndarray) -> dict[str, np.ndarray]:
    """The matched-freshness reference plus the tuned history family and persistence (H6)."""
    refs = {"blocked_level": blocked_level(y, window=WINDOW, refit_every=REFIT_EVERY)}
    for w in HISTORY_WINDOWS:
        refs[f"roll_w{w}"] = rolling_mean(y, w)
    refs["persistence"] = persistence(y)
    return refs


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


def _row(label: str, m: dict[str, dict[str, float]]) -> str:
    return (
        f"  {label:<40}"
        + "".join(f"{m[sl]['r2']:>9.3f}{m[sl]['mae']:>9.4f}" for sl in ("all", "era0", "post"))
        + f"{m['all']['n']:>10,}"
    )


def _header() -> str:
    head = f"  {'arm':<40}" + "".join(f"{s:>18}" for s in ("ALL", "ERA 0", "POST-RESTART"))
    sub = f"  {'':<40}" + "".join(f"{'R2':>9}{'MAE':>9}" for _ in range(3)) + f"{'n':>10}"
    return head + "\n" + sub + "\n  " + "-" * 94


# --- the sections ------------------------------------------------------------
def spans_line(cell: str, ts: np.ndarray) -> None:
    """Rule 3. A fixed row count spans wildly different wall-clock time per cell."""
    print(f"\n  what a ROW WINDOW means in TIME on {cell} (median / p90 / max minutes):")
    for w in (1, 10, 100, 200, WINDOW):
        s = window_span_minutes(ts, w)
        print(
            f"    {w:>5} rows   {s['median_min']:>10.1f} / {s['p90_min']:>10.1f} / "
            f"{s['max_min']:>11.1f}"
        )
    print("    ⚠ a row window is NOT a time window; never label one as the other.")


def headline(cell: str, y, ts, preds, meta, masks) -> dict:
    """Every arm plus every matched-freshness reference, in one table, on shared rows."""
    refs = baselines_for(y)
    table = score_table(y, {**preds, **refs}, masks)

    spans_line(cell, ts)
    print(f"\n=== {cell.upper()} — the ceiling table (w={WINDOW}, refit={REFIT_EVERY}) ===")
    print(_header())
    for cadence in ("once", "rolling"):
        for kind in ("gbt", "mlp_tuned"):
            names = [n for n in preds if meta[n]["cadence"] == cadence and meta[n]["kind"] == kind]
            if not names:
                continue
            names.sort(key=lambda n: (FEATURE_ORDER.index(meta[n]["features"]), meta[n]["scope"]))
            for n in names:
                print(_row(n, table[n]))
            print("  " + "-" * 94)
    for name in refs:
        star = " *" if name == "blocked_level" else ""
        print(_row(name + star, table[name]))
    print("  * blocked_level is the ONLY matched-information reference: the mean of the same")
    print("    labels a rolling refit consumed, held for the same horizon. The roll_* rows are")
    print("    FRESHER or staler depending on delivery density -- context, never the yardstick.")
    print("  ⚠ persistence and the roll_* rows are MONITORING references. A controls engineer")
    print(
        "    asking 'what if I set X' does not have them, because the setting has not been tried."
    )
    return table


def _delta(table: dict, a: str | None, b: str | None, sl: str) -> float:
    if a is None or b is None or a not in table or b not in table:
        return float("nan")
    return table[a][sl]["r2"] - table[b][sl]["r2"]


def mode_test(cell: str, y, preds, meta, masks, table) -> dict:
    """H2/H3/H4 -- the mode question, as a DIFFERENCE, with a bootstrap and both scopes.

    Every pair here differs in exactly the two mode one-hot columns: same rows, same fitting code,
    same cadence, same history scope. That is the only construction in which the difference means
    "mode", and it is the control the GBT reframe did not have.
    """
    print(f"\n--- {cell}: THE MODE TEST (H2 = 4 vs 3, H3 = 5 vs 2) ---")
    print(
        f"  {'pair':<34}{'scope':>7}{'cadence':>9}{'dR2 all':>10}{'dR2 era0':>10}"
        f"{'era0 95% CI':>22}{'P(d<=0)':>10}"
    )
    out: dict[str, dict] = {}
    for label, (hi, lo) in (
        ("H2 mode|history+controls", PRIMARY_PAIR),
        ("H3 mode|history", CORROBORATING_PAIR),
    ):
        for kind in ("gbt", "mlp_tuned"):
            for cadence in ("once", "rolling"):
                for scope in SCOPES:
                    a = arm_of(meta, kind=kind, cadence=cadence, features=hi, scope=scope)
                    b = arm_of(meta, kind=kind, cadence=cadence, features=lo, scope=scope)
                    if a is None or b is None:
                        continue
                    d_all = _delta(table, a, b, "all")
                    d_e0 = _delta(table, a, b, "era0")
                    m = masks["era0"]
                    boot = bootstrap_delta_r2(
                        np.where(m, y, np.nan),
                        np.where(m, preds[a], np.nan),
                        np.where(m, preds[b], np.nan),
                        block=BOOTSTRAP_BLOCKS[1],
                        n_boot=400,
                        seed=7,
                    )
                    ci = "[{:+.3f}, {:+.3f}]".format(boot["lo"], boot["hi"])
                    tag = f"{label} [{kind}]"
                    print(
                        f"  {tag:<34}{scope:>7}{cadence:>9}{d_all:>10.3f}{d_e0:>10.3f}"
                        f"{ci:>22}{boot['p_le_zero']:>10.3f}"
                    )
                    out[f"{label}|{kind}|{cadence}|{scope}"] = {
                        "hi": a,
                        "lo": b,
                        "delta_all": d_all,
                        "delta_era0": d_e0,
                        "bootstrap_era0": boot,
                    }

    # The full block sweep, but only on the primary GBT rolling pair -- "clearly beats" requires the
    # CI to exclude zero at EVERY block size, and that rule is fixed before the run.
    for scope in SCOPES:
        a = arm_of(meta, kind="gbt", cadence="rolling", features=PRIMARY_PAIR[0], scope=scope)
        b = arm_of(meta, kind="gbt", cadence="rolling", features=PRIMARY_PAIR[1], scope=scope)
        if a is None or b is None:
            continue
        print(f"\n  block sweep, H2 primary pair, {scope}, gbt rolling:")
        cis = []
        for sl in ("all", "era0"):
            m = masks[sl]
            for block in BOOTSTRAP_BLOCKS:
                boot = bootstrap_delta_r2(
                    np.where(m, y, np.nan),
                    np.where(m, preds[a], np.nan),
                    np.where(m, preds[b], np.nan),
                    block=block,
                    n_boot=400,
                    seed=7,
                )
                ci = "[{:+.3f}, {:+.3f}]".format(boot["lo"], boot["hi"])
                print(
                    f"    {sl:<6}block {block:<6}dR2 {boot['delta']:+.3f}  {ci}  "
                    f"P(d<=0) {boot['p_le_zero']:.3f}"
                )
                out[f"sweep|{scope}|{sl}|{block}"] = boot
                if sl == "era0":
                    cis.append(boot)
        # "Clearly non-zero" means the CI excludes zero at EVERY block size -- fixed before the run
        # so it cannot be relaxed afterwards. A block the slice is too short to score is tracked
        # separately: too little power is UNMEASURABLE, not refuted, and the two must never be
        # reported with the same words.
        unscorable = [c["block"] for c in cis if not np.isfinite(c["lo"])]
        scored = [c for c in cis if np.isfinite(c["lo"])]
        clear = bool(scored) and not unscorable and all(c["lo"] > 0 for c in scored)
        out[f"verdict_era0|{scope}"] = clear
        out[f"unscorable_era0|{scope}"] = unscorable
        if unscorable:
            print(
                f"    ⚠ era 0 too short to score at block {unscorable} -- UNMEASURABLE there, "
                "not refuted"
            )
    return out


def cap_sensitivity(cell: str, y, preds, meta, masks) -> dict:
    """H8 -- recompute the H2 margin at every cap. No refits; this is free."""
    a = arm_of(meta, kind="gbt", cadence="rolling", features=PRIMARY_PAIR[0], scope="hpool")
    b = arm_of(meta, kind="gbt", cadence="rolling", features=PRIMARY_PAIR[1], scope="hpool")
    if a is None or b is None:
        return {}
    group = {a: preds[a], b: preds[b]}
    print(f"\n--- {cell}: H8 cap sensitivity of the mode margin (hpool, gbt rolling) ---")
    print(f"  {'cap (mJ)':<12}{'n>cap':>10}{'%':>8}{'dR2 all':>12}{'dR2 era0':>12}")
    out = {}
    for cap in CAPS:
        t = score_table(y, group, masks, cap=cap)
        d_all = t[a]["all"]["r2"] - t[b]["all"]["r2"]
        d_e0 = t[a]["era0"]["r2"] - t[b]["era0"]["r2"]
        n_over = int(np.sum(y > cap)) if cap is not None else 0
        label = "none" if cap is None else f"{cap:g}"
        flag = "  <- the OLD prep fence" if cap == CENSORING_FENCE else ""
        print(
            f"  {label:<12}{n_over:>10,}{100.0 * n_over / len(y):>7.2f}%"
            f"{d_all:>12.3f}{d_e0:>12.3f}{flag}"
        )
        out[label] = {"delta_all": d_all, "delta_era0": d_e0, "n_over": n_over}
    signs = {np.sign(v["delta_era0"]) for v in out.values() if np.isfinite(v["delta_era0"])}
    print(
        "  VERDICT: the mode margin is "
        + (
            "SIGN-INVARIANT across the cap grid."
            if len(signs) <= 1
            else "⚠ NOT sign-invariant -- that is the finding; report it, do not tune it away."
        )
    )
    return out


def readings(cell: str, table: dict, meta: dict, mode: dict) -> dict:
    """Evaluate H1, H2, H3, H4, H5, H6, H7 mechanically, in the words fixed before the run."""
    print(f"\n--- {cell}: PRE-STATED READINGS ---")
    verdicts: dict[str, str] = {}

    ctrl = arm_of(meta, kind="gbt", cadence="rolling", features="controls", scope=None)
    hc = arm_of(meta, kind="gbt", cadence="rolling", features="history_controls", scope="hpool")
    gain = _delta(table, hc, ctrl, "era0")
    verdicts["H1"] = "CEILING CONFIRMED" if gain >= CEILING_MIN_GAIN else "NOT CONFIRMED"
    print(
        f"  H1 history_controls - controls, era 0 = {gain:+.3f}  -> {verdicts['H1']}"
        + ("" if gain >= CEILING_MIN_GAIN else "  ⚠ suspect the feature construction first")
    )

    entry = mode.get("H2 mode|history+controls|gbt|rolling|hpool")
    if entry is not None:
        d = entry["delta_era0"]
        clear = bool(mode.get("verdict_era0|hpool"))
        unscorable = mode.get("unscorable_era0|hpool") or []
        if clear and d >= MODE_MATERIAL:
            verdicts["H2"] = "H2a MODE HELPS — in a MONITORING configuration only"
        elif clear and d <= -MODE_MATERIAL:
            verdicts["H2"] = "H2c MODE HURTS — report it, as D-10 reported per_mode"
        elif clear:
            verdicts["H2"] = f"detectable but OPERATIONALLY NEGLIGIBLE (|delta| < {MODE_MATERIAL})"
        elif unscorable:
            verdicts["H2"] = (
                f"UNMEASURABLE at this power (era 0 too short at block {unscorable}) — NOT REFUTED"
            )
        else:
            verdicts["H2"] = "H2b INERT — mode does not earn its keep (CI spans zero)"
        print(f"  H2 4-vs-3, era 0, hpool = {d:+.3f}  -> {verdicts['H2']}")

    h3 = mode.get("H3 mode|history|gbt|rolling|hpool")
    if entry is not None and h3 is not None:
        same = np.sign(h3["delta_era0"]) == np.sign(entry["delta_era0"])
        verdicts["H3"] = "CORROBORATES" if same else "DISAGREES — claim neither"
        print(f"  H3 5-vs-2, era 0, hpool = {h3['delta_era0']:+.3f}  -> {verdicts['H3']}")

    cell_entry = mode.get("H2 mode|history+controls|gbt|rolling|hcell")
    if entry is not None and cell_entry is not None:
        d_pool, d_cell = entry["delta_era0"], cell_entry["delta_era0"]
        routing = abs(d_pool) >= MODE_MATERIAL and abs(d_cell) < MODE_MATERIAL
        verdicts["H4"] = (
            "ROUTING ONLY — the flag stood in for 'whose history is this'"
            if routing
            else "consistent across scopes"
        )
        print(f"  H4 hpool {d_pool:+.3f} vs hcell {d_cell:+.3f}  -> {verdicts['H4']}")

    once = arm_of(meta, kind="gbt", cadence="once", features="history_controls", scope="hpool")
    ctrl_once = arm_of(meta, kind="gbt", cadence="once", features="controls", scope=None)
    if once and hc and ctrl and ctrl_once:
        hist_gap = _delta(table, hc, once, "era0")
        ctrl_gap = _delta(table, ctrl, ctrl_once, "era0")
        verdicts["H5"] = (
            "the readback SUBSTITUTES for refitting"
            if np.isfinite(hist_gap)
            and np.isfinite(ctrl_gap)
            and abs(hist_gap) < 0.5 * abs(ctrl_gap)
            else "cadence still does work the readback does not"
        )
        print(
            f"  H5 once->rolling gap, era 0: with history {hist_gap:+.3f} vs controls-only "
            f"{ctrl_gap:+.3f}  -> {verdicts['H5']}"
        )

    if hc and "persistence" in table:
        d = _delta(table, hc, "persistence", "era0")
        verdicts["H6"] = "beats persistence" if d > 0 else "LOSES to persistence"
        print(
            f"  H6 history_controls - persistence, era 0 = {d:+.3f}  -> {verdicts['H6']}"
            + (
                ""
                if d > 0
                else "  (then the ceiling IS a level-tracker; say so, it is not a run failure)"
            )
        )

    if ctrl and ctrl in table:
        print(
            f"  H7 tripwire: pooled controls-only era-0 R2 = {table[ctrl]['era0']['r2']:+.3f}. "
            f"Compare against the per-cell raw rerun; |diff| > {TRIPWIRE} means diagnose plumbing."
        )
    return verdicts


# --- figure ------------------------------------------------------------------
def figure(summary: dict, out: Path) -> None:
    """Two panels per cell: the ceiling itself, and the mode margin with its CI.

    Panel 1 is the point of the run -- how far above the controls-only arm the history-fed
    configuration sits, with the monitoring references drawn as lines so a reader cannot mistake
    the ceiling for a modelling win. Panel 2 is the control: the mode margin, with a shaded band at
    +/- the materiality floor, so an inert result LOOKS inert instead of looking like a small win.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(CELLS), figsize=(11.0, 8.0), squeeze=False)
    for col, cell in enumerate(CELLS):
        table = summary[cell]["headline"]
        meta = summary[cell]["meta"]
        ax = axes[0][col]
        names = [
            arm_of(meta, kind="gbt", cadence="rolling", features=f, scope="hpool")
            for f in FEATURE_ORDER
        ]
        pairs = [(f, n) for f, n in zip(FEATURE_ORDER, names) if n and n in table]
        vals = [table[n]["era0"]["r2"] for _, n in pairs]
        colors = ["#8c8c8c" if "history" not in f else "#1f77b4" for f, _ in pairs]
        ax.barh(np.arange(len(pairs)), vals, color=colors, height=0.62, zorder=3)
        ax.set_yticks(np.arange(len(pairs)))
        ax.set_yticklabels([f for f, _ in pairs], fontsize=8)
        ax.invert_yaxis()
        for key, colr, ls, lab in (
            ("persistence", "#8c564b", ":", "persistence (monitoring ref)"),
            ("roll_w200", "#9467bd", (0, (3, 2)), "rolling mean w=200"),
            ("blocked_level", "#2ca02c", "-.", "history @ MATCHED freshness"),
        ):
            if key in table:
                ax.axvline(
                    table[key]["era0"]["r2"],
                    color=colr,
                    lw=1.3,
                    ls=ls,
                    zorder=1,
                    label=lab if col == 0 else None,
                )
        ax.axvline(0.0, color="0.3", lw=1.0)
        ax.grid(alpha=0.25, axis="x")
        ax.set_title(f"{cell} — era 0, GBT refit every {REFIT_EVERY}, pooled history", fontsize=10)
        ax.set_xlabel("$R^2$ vs holdout mean")

        ax = axes[1][col]
        mode = summary[cell]["mode"]
        labels, deltas, los, his = [], [], [], []
        for scope in SCOPES:
            for cadence in ("once", "rolling"):
                e = mode.get(f"H2 mode|history+controls|gbt|{cadence}|{scope}")
                if e is None:
                    continue
                labels.append(f"{scope}\n{cadence}")
                deltas.append(e["delta_era0"])
                b = e["bootstrap_era0"]
                los.append(e["delta_era0"] - b["lo"])
                his.append(b["hi"] - e["delta_era0"])
        if labels:
            x = np.arange(len(labels))
            ax.axhspan(
                -MODE_MATERIAL,
                MODE_MATERIAL,
                color="0.85",
                zorder=0,
                label="operationally negligible" if col == 0 else None,
            )
            ax.errorbar(
                x,
                deltas,
                yerr=[np.abs(los), np.abs(his)],
                fmt="o",
                color="#d62728",
                capsize=4,
                lw=1.6,
                zorder=3,
            )
            ax.axhline(0.0, color="0.3", lw=1.0, ls="--")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_xlim(-0.5, len(labels) - 0.5)
            ax.grid(alpha=0.25, axis="y")
            ax.set_title(f"{cell} — H2: does MODE help once you have history?", fontsize=10)
            if col == 0:
                ax.set_ylabel("$\\Delta R^2$ (arm 4 − arm 3), era 0")
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    h2, l2 = axes[1][0].get_legend_handles_labels()
    fig.legend(handles + h2, labels_ + l2, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle(
        "The CEILING: accuracy with recent measured energy + mode — a MONITORING configuration\n"
        "it bounds what is achievable here; it cannot answer 'what happens if I set X'",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "plots" / "history_ceiling"))
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    dump_dir = Path(args.dir)

    print("THE CEILING RUN — what the field-standard (history-fed) configuration achieves here.")
    print("R^2 is scale-invariant; RMSE/MAE are in mJ. Era 0 is the clean, uncensored slice.\n")

    summary: dict = {}
    for cell in CELLS:
        preds, y, ts, meta = load_cell(dump_dir, cell)
        masks = slices(ts)
        table = headline(cell, y, ts, preds, meta, masks)
        mode = mode_test(cell, y, preds, meta, masks, table)
        caps = cap_sensitivity(cell, y, preds, meta, masks)
        verdicts = readings(cell, table, meta, mode)
        summary[cell] = {
            "headline": table,
            "meta": meta,
            "mode": mode,
            "caps": caps,
            "verdicts": verdicts,
        }

    out_json = dump_dir / "history_ceiling_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwrote {out_json}")
    if not args.no_figure:
        figure(summary, OUT)
    print(
        "\n⚠⚠ SAY THIS WHEREVER THESE NUMBERS APPEAR: every arm with a history block consumes\n"
        "recently MEASURED pulse energy at inference time. That is a MONITORING configuration. It\n"
        "establishes an upper bound and a reference point; it cannot answer 'what happens if I set\n"
        "X', because the setting has not been tried and no recent measurement of it exists. The\n"
        "controls-only work is not superseded by anything in this table."
    )


if __name__ == "__main__":
    main()
