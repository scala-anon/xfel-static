"""Reader for the CURATION RETENTION test: can the models see the machine configuration?

WHAT THIS READS. The per-row dumps written by ``scripts/probes/probe_curation_retention.py`` -- four
feature variants (``base`` / ``retain`` / ``momentum`` / ``indicator``) x three arms x two cells --
plus the usability gate the probe measured in ``configuration_diagnostics.json``.

THE ORDER OF READING IS PART OF THE METHOD, and this script enforces it:

  1. THE GATE FIRST. For each variant, could the arm have used the retained columns at all? A
     rolling refit that never saw a configuration column MOVE inside its 500-row training window
     has no split to make; a slice in which the column takes ONE state cannot show an effect. Nulls
     in those places are UNINFORMATIVE, and this script labels them that way instead of letting them
     read as evidence against the hypothesis.
  2. THE DELTA vs the ``base`` variant -- same rows, same holdout, same target handling, differing
     only in which columns survived curation.
  3. THE MATCHED-FRESHNESS MARGIN. A raw R^2 change is not the test. The reference is the BLOCKED
     LEVEL: the mean of the same 500 labels a refit consumed, held for the same 200 rows. Whether
     retention moves the margin over THAT is the question, because it isolates skill the CONTROLS
     supplied from skill that came from fresher labels.
  4. THE ERA SPLIT. The hypothesis predicts an ASYMMETRY -- retention helps ACROSS a configuration
     boundary (post-restart) and does nothing WITHIN an era. Era 0 is the zero-censoring slice, and
     is also the slice most likely to contain a single configuration state (see rule 1).
  5. CAP SENSITIVITY. Every conclusion must hold at {none, 0.859267, 4.3, 10, 20} mJ.

⚠ COMMON MASK. Arms cold-start at different rows (a rolling refit leaves [0, 500) NaN), and the
early holdout is the contiguous, uncensored, harder era -- so scoring arms on their own coverage
compares them on different populations. Every table intersects across ALL arms, ALL variants and the
references first.

⛔ THE CONFOUND, RESTATED HERE SO IT REACHES THE WRITE-UP. A feature that steps only at configuration
boundaries is also a coarse clock. A positive result licenses "the model can condition on
configuration identity"; it does not license "the model learned the machine change". Nothing in this
design separates the two.

Usage:  .venv/bin/python scripts/readers/plot_curation_retention.py --dir plots/curation_retention
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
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

ROOT = Path.home() / "xfel"
OUT = ROOT / "artifacts" / "graphics" / "diagnostics" / "curation_retention.pdf"
CELLS = ("sase", "xleap")
ERA_GAP_DAYS = 30.0
WINDOW, REFIT_EVERY = 500, 200
BASE = "base"
SLICES = ("all", "era0", "post")
BLOCKS = (200, 500, 1000)
CAPS: tuple[float | None, ...] = (None, 0.859267, 4.3, 10.0, 20.0)
# Pre-stated in the sbatch header. Repeated as constants so the readings are evaluated
# mechanically and cannot be renegotiated once the numbers are visible.
CONFIRM_DELTA = 0.05
NULL_BAND = 0.02


def load_cell(
    dump_dir: Path, cell: str
) -> tuple[dict[tuple[str, str], np.ndarray], np.ndarray, np.ndarray]:
    """``(preds[(arm, variant)], y_true_mJ, ts_ns)`` for one cell, all on one row order."""
    files = sorted(dump_dir.glob(f"*__{cell}_SXR_SC.npz"))
    if not files:
        # A missing cell is skippable (a partial run is still readable). A row MISMATCH below is
        # not, and the two must not share an exception type -- swallowing the second would let the
        # reader quietly drop the one arm whose dumps disagree and print a table anyway.
        raise FileNotFoundError(f"no dumps for {cell} in {dump_dir}")
    preds: dict[tuple[str, str], np.ndarray] = {}
    y_ref = ts_ref = None
    for path in files:
        z = np.load(path, allow_pickle=True)
        order = np.argsort(z["ts_ns"])
        ts = z["ts_ns"][order]
        divisor = float(z["target_divisor"]) if "target_divisor" in z else 1.0
        offset = float(z["target_offset"]) if "target_offset" in z else 0.0
        y = z["y_true"][order] * divisor + offset
        p = z["y_pred"][order] * divisor + offset
        if y_ref is None:
            y_ref, ts_ref = y, ts
        elif not (np.array_equal(ts, ts_ref) and np.allclose(y, y_ref, equal_nan=True)):
            # The probe already refuses to write a variant that moved rows; this is the second
            # gate, on the reader side, because a cross-variant delta on different rows is not a
            # delta at all.
            raise SystemExit(f"{path.name}: row set or truth differs from the other dumps")
        preds[(str(z["arm"]), str(z["variant"]))] = p
    return preds, np.asarray(y_ref), np.asarray(ts_ref)


def slices(ts: np.ndarray) -> dict[str, np.ndarray]:
    """``{all, era0, post}`` masks; prints what each era MEANS in calendar time (audit S1a)."""
    era = era_labels(ts, ERA_GAP_DAYS)
    e0 = era == era.min()
    print(f"  [windows] {format_era_windows(ts, ERA_GAP_DAYS)}")
    return {"all": np.ones(len(ts), bool), "era0": e0, "post": ~e0}


def references(y: np.ndarray) -> dict[str, np.ndarray]:
    """Matched freshness first, then the tuned history family and persistence."""
    refs = {"blocked_level": blocked_level(y, window=WINDOW, refit_every=REFIT_EVERY)}
    for w in (200, 500):
        refs[f"roll_w{w}"] = rolling_mean(y, w)
    refs["persistence"] = persistence(y)
    return refs


def gate(diag: dict, cell_key: str, variant: str) -> dict[str, object]:
    """Is a null even readable here? Returns the usability verdict for one (cell, variant)."""
    cols = diag.get(variant, {}).get(cell_key, {})
    if not cols:
        return {"n_cols": 0, "readable_rolling": True, "readable_era0": True, "note": "control"}
    const = np.array([c["frac_windows_constant"] for c in cols.values()], float)
    outside = np.array([c["frac_holdout_outside_train_range"] for c in cols.values()], float)
    era0_states = np.array([c["n_states_era0"] for c in cols.values()], float)
    readable_rolling = bool(np.nanmedian(const) < 0.95)
    readable_era0 = bool(np.nanmax(era0_states) > 1)
    notes = []
    if not readable_rolling:
        notes.append("rolling arms CANNOT use these columns (constant within the refit window)")
    if not readable_era0:
        notes.append("era 0 is SINGLE-STATE -- a null there is required, not evidence")
    if np.nanmedian(outside) > 0.5:
        notes.append(
            f"{100 * np.nanmedian(outside):.0f}% of holdout values lie OUTSIDE the train range "
            "-- a tree cannot extrapolate there"
        )
    return {
        "n_cols": len(cols),
        "median_frac_windows_constant": float(np.nanmedian(const)),
        "median_frac_outside_train_range": float(np.nanmedian(outside)),
        "max_states_era0": float(np.nanmax(era0_states)),
        "readable_rolling": readable_rolling,
        "readable_era0": readable_era0,
        "note": "; ".join(notes) if notes else "usable on every arm and slice",
    }


def score(y, preds, masks, cap=None) -> dict[tuple[str, str], dict[str, dict[str, float]]]:
    """Metrics per (arm, variant) per slice, on the rows EVERY arm and variant covers."""
    shared = common_mask(*preds.values()) & np.isfinite(y)
    out = {}
    for key, p in preds.items():
        yc, pc = cap_arrays(y, p, cap)
        out[key] = {sl: metric_set(yc[shared & m], pc[shared & m]) for sl, m in masks.items()}
    return out


def delta_table(cell: str, table, arms, variants) -> dict:
    """ΔR^2 vs ``base``, per arm per variant per slice -- section 2."""
    print(f"\n=== {cell.upper()} — ΔR² vs the historical feature set (`{BASE}`) ===")
    head = f"  {'arm / variant':<28}" + "".join(f"{s.upper():>14}" for s in SLICES)
    print(head + "\n  " + "-" * (28 + 14 * len(SLICES)))
    out: dict = defaultdict(dict)
    for arm in arms:
        base_m = table.get((arm, BASE))
        if base_m is None:
            continue
        print(f"  {arm + ' [base R²]':<28}" + "".join(f"{base_m[s]['r2']:>14.3f}" for s in SLICES))
        for variant in variants:
            if variant == BASE or (arm, variant) not in table:
                continue
            m = table[(arm, variant)]
            row = {s: m[s]["r2"] - base_m[s]["r2"] for s in SLICES}
            out[arm][variant] = row
            print(f"    {'+ ' + variant:<26}" + "".join(f"{row[s]:>+14.4f}" for s in SLICES))
    return dict(out)


def freshness_table(cell: str, table, arms, variants) -> dict:
    """Margin over the BLOCKED LEVEL per variant -- section 3, the one that is actually the test."""
    ref = table.get(("blocked_level", "-"))
    if ref is None:
        return {}
    print(f"\n=== {cell.upper()} — margin over the matched-freshness blocked level ===")
    print("  (mean of the same 500 labels the refit consumed, held for the same 200 rows)")
    head = f"  {'arm / variant':<28}" + "".join(f"{s.upper():>14}" for s in SLICES)
    print(head + "\n  " + "-" * (28 + 14 * len(SLICES)))
    out: dict = defaultdict(dict)
    for arm in arms:
        for variant in variants:
            if (arm, variant) not in table:
                continue
            m = table[(arm, variant)]
            row = {s: m[s]["r2"] - ref[s]["r2"] for s in SLICES}
            out[arm][variant] = row
            print(f"  {arm + ' / ' + variant:<28}" + "".join(f"{row[s]:>+14.4f}" for s in SLICES))
    return dict(out)


def significance(cell: str, y, preds, masks, arms, variants) -> dict:
    """Block bootstrap on ΔR²(variant − base), every block size. Section 2's error bars."""
    print(f"\n=== {cell.upper()} — block bootstrap on ΔR²(variant − base) ===")
    out: dict = defaultdict(lambda: defaultdict(dict))
    shared = common_mask(*preds.values()) & np.isfinite(y)
    for arm in arms:
        if (arm, BASE) not in preds:
            continue
        for variant in variants:
            if variant == BASE or (arm, variant) not in preds:
                continue
            for sl, m in masks.items():
                sel = shared & m
                for block in BLOCKS:
                    r = bootstrap_delta_r2(
                        y[sel], preds[(arm, variant)][sel], preds[(arm, BASE)][sel], block=block
                    )
                    out[arm][variant].setdefault(sl, {})[str(block)] = r
                first = out[arm][variant][sl][str(BLOCKS[0])]
                excl = all(
                    out[arm][variant][sl][str(b)]["lo"] > 0
                    or out[arm][variant][sl][str(b)]["hi"] < 0
                    for b in BLOCKS
                )
                print(
                    f"  {arm:<20} {variant:<10} {sl:<6} Δ={first['delta']:+.4f}  "
                    f"CI[{first['lo']:+.3f},{first['hi']:+.3f}]  P(Δ≤0)={first['p_le_zero']:.3f}  "
                    f"n={first['n']:,}  {'CI excludes 0 at every block' if excl else ''}"
                )
    return json.loads(json.dumps(out))


def cap_sensitivity(cell: str, y, preds, masks, arms, variants) -> dict:
    """Is the conclusion invariant to the target cap? It must be; if not, THAT is the finding."""
    print(f"\n=== {cell.upper()} — cap sensitivity on ΔR²(variant − base), whole holdout ===")
    out: dict = defaultdict(dict)
    header = (
        "  "
        + "arm / variant".ljust(28)
        + "".join(f"{('none' if c is None else f'{c:g}'):>12}" for c in CAPS)
    )
    print(header + "\n  " + "-" * (28 + 12 * len(CAPS)))
    for arm in arms:
        for variant in variants:
            if variant == BASE or (arm, variant) not in preds or (arm, BASE) not in preds:
                continue
            row = []
            for cap in CAPS:
                t = score(y, preds, masks, cap)
                row.append(t[(arm, variant)]["all"]["r2"] - t[(arm, BASE)]["all"]["r2"])
                out[f"{arm}/{variant}"][("none" if cap is None else f"{cap:g}")] = row[-1]
            print(f"  {arm + ' / ' + variant:<28}" + "".join(f"{v:>+12.4f}" for v in row))
    return dict(out)


def readings(cell: str, gates: dict, deltas: dict, sig: dict) -> list[str]:
    """Evaluate C1-C4 mechanically. The thresholds are the sbatch header's, fixed before the run."""
    verdicts: list[str] = []
    key_arm = "gbt_once"  # the arm whose training block spans configurations

    def ci_excludes_zero(variant: str, sl: str) -> bool:
        node = sig.get(key_arm, {}).get(variant, {}).get(sl, {})
        return bool(node) and all(node[str(b)]["lo"] > 0 or node[str(b)]["hi"] < 0 for b in BLOCKS)

    d = deltas.get(key_arm, {})
    confirmed = [
        v
        for v, row in d.items()
        if row.get("all", 0.0) >= CONFIRM_DELTA and ci_excludes_zero(v, "all")
    ]
    if confirmed:
        verdicts.append(
            f"C1 CONFIRMED on {cell}: {', '.join(confirmed)} improves {key_arm} by "
            f"≥{CONFIRM_DELTA} R² with the CI excluding zero at every block size ⇒ curation was "
            "deleting usable configuration state. State it as configuration IDENTITY, not physics."
        )
    else:
        nulls = [v for v, row in d.items() if abs(row.get("all", 0.0)) <= NULL_BAND]
        readable = [v for v in d if gates.get(v, {}).get("readable_rolling", True)]
        if len(nulls) == len(d) and d:
            verdicts.append(
                f"C2 on {cell}: every variant is within ±{NULL_BAND} R² of base on {key_arm}"
                + (
                    " — and the gate says the columns ARE usable there, so this is a genuine "
                    "negative: the configuration state carries no usable signal for this target."
                    if readable
                    else " — but check the gate before calling it a negative."
                )
            )
        raw = d.get("retain", {}).get("all", 0.0)
        for one in ("momentum", "indicator"):
            if abs(raw) <= NULL_BAND and d.get(one, {}).get("all", 0.0) >= CONFIRM_DELTA:
                verdicts.append(
                    f"C3 on {cell}: `retain` (42 raw columns) is null but `{one}` (1 column) is "
                    f"+{d[one]['all']:.3f} ⇒ DILUTION/REPRESENTATION, not absence of information. "
                    "The fix is a derived configuration feature, not a threshold change."
                )
    # C4 -- the asymmetry, which is the shape the hypothesis actually predicts.
    for v, row in d.items():
        if row.get("post", 0.0) >= CONFIRM_DELTA and abs(row.get("era0", 0.0)) <= NULL_BAND:
            note = (
                ""
                if gates.get(v, {}).get("readable_era0", True)
                else " ⚠ but era 0 is single-state for this variant, so its null was REQUIRED"
            )
            verdicts.append(
                f"C4 on {cell}: `{v}` helps ACROSS the configuration boundary "
                f"({row['post']:+.3f} post-restart) and does nothing WITHIN era 0 "
                f"({row['era0']:+.3f}){note}"
            )
    return verdicts


def figure(summary: dict, out: Path) -> None:
    """ΔR² vs base, grouped by variant and slice, one panel per cell. Rule: a bar in a slice the
    gate marked unreadable is drawn HOLLOW, so an uninformative null cannot be read as a result."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [c for c in CELLS if c in summary]
    if not cells:
        return
    fig, axes = plt.subplots(1, len(cells), figsize=(6.2 * len(cells), 4.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cell in zip(axes, cells, strict=False):
        deltas = summary[cell]["deltas"].get("gbt_once", {})
        gates = summary[cell]["gate"]
        variants = list(deltas)
        width = 0.8 / max(len(SLICES), 1)
        for j, sl in enumerate(SLICES):
            xs = np.arange(len(variants)) + j * width
            vals = [deltas[v].get(sl, np.nan) for v in variants]
            readable = [
                gates.get(v, {}).get("readable_era0", True) if sl == "era0" else True
                for v in variants
            ]
            ax.bar(
                xs,
                vals,
                width * 0.9,
                label=sl,
                edgecolor="black",
                linewidth=0.8,
                color=[f"C{j}" if r else "none" for r in readable],
            )
        ax.axhline(0.0, color="black", lw=1)
        ax.axhline(CONFIRM_DELTA, color="grey", lw=0.8, ls="--")
        ax.set_xticks(np.arange(len(variants)) + width)
        ax.set_xticklabels(variants)
        ax.set_title(f"{cell} — gbt_once")
        ax.set_ylabel("ΔR² vs the historical 238-feature set")
    axes[0].legend(title="slice", fontsize=8)
    fig.suptitle(
        "Curation retention: does giving the model the machine-configuration state help?\n"
        "Hollow bars = the gate says the feature has ONE state in that slice, so the null was "
        "required and carries no evidence.",
        fontsize=9,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"\n[figure] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "plots" / "curation_retention"))
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    dump_dir = Path(args.dir)

    diag_path = dump_dir / "configuration_diagnostics.json"
    diag = json.loads(diag_path.read_text()) if diag_path.exists() else {}
    if not diag:
        print(
            "⚠ configuration_diagnostics.json missing -- the usability gate cannot be applied, "
            "so every null below is UNINTERPRETABLE. Re-run the probe."
        )

    summary: dict = {}
    all_verdicts: list[str] = []
    for cell in CELLS:
        try:
            preds, y, ts = load_cell(dump_dir, cell)
        except FileNotFoundError as exc:
            print(f"[skip] {exc}")
            continue
        arms = sorted({a for a, _ in preds})
        variants = [BASE] + sorted({v for _, v in preds} - {BASE})
        cell_key = f"{cell}|SXR|SC"

        print(f"\n{'=' * 92}\n{cell.upper()}  —  {len(arms)} arms x {len(variants)} variants")
        masks = slices(ts)
        span = window_span_minutes(ts, WINDOW)
        print(
            f"  [time] {WINDOW} rows = median {span['median_min']:.0f} min / p90 "
            f"{span['p90_min']:.0f} min / max {span['max_min']:.0f} min on this cell"
        )

        print("\n=== THE USABILITY GATE — read before any number below ===")
        gates = {v: gate(diag, cell_key, v) for v in variants}
        for v, g in gates.items():
            print(f"  {v:<12} {g['n_cols']:>3} retained col(s)  {g['note']}")

        refs = references(y)
        scored_preds = {**preds, **{(k, "-"): p for k, p in refs.items()}}
        table = score(y, scored_preds, masks)

        deltas = delta_table(cell, table, arms, variants)
        fresh = freshness_table(cell, table, arms, variants)
        sig = significance(cell, y, preds, masks, arms, variants)
        caps = cap_sensitivity(cell, y, preds, masks, arms, variants)

        print(
            "\n  [reference] blocked_level R²: "
            + ", ".join(f"{s}={table[('blocked_level', '-')][s]['r2']:+.3f}" for s in SLICES)
        )
        print(
            "  [reference] persistence R²: "
            + ", ".join(f"{s}={table[('persistence', '-')][s]['r2']:+.3f}" for s in SLICES)
            + "  ⚠ a MONITORING reference, not a competitor: a controls engineer asking "
            "'what if I set X' does not have it."
        )

        verdicts = readings(cell, gates, deltas, sig)
        all_verdicts += verdicts
        summary[cell] = {
            "gate": gates,
            "deltas": deltas,
            "freshness": fresh,
            "significance": sig,
            "caps": caps,
            "verdicts": verdicts,
        }

    print(f"\n{'=' * 92}\nPRE-STATED READINGS\n{'=' * 92}")
    if all_verdicts:
        for v in all_verdicts:
            print(f"  • {v}")
    else:
        print(
            "  • No reading fired. That is itself a result only where the gate says the retained "
            "columns were usable; where it does not, the run is UNINFORMATIVE, not negative."
        )
    (dump_dir / "curation_retention_readings.json").write_text(json.dumps(summary, indent=2))
    if not args.no_figure:
        figure(summary, OUT)


if __name__ == "__main__":
    main()
