"""THE CURATION RETENTION TEST -- can the models see which machine configuration they are on?

THE FINDING THIS TESTS. Feature curation keeps 238 of 280 candidate PVs. All 42 drops go by the
RELATIVE-IQR rule (``IQR/range`` below 0.01), none by the constant rule, and the identities are
37 quadrupoles, 2 accelerating structures, 2 correctors and the beam-momentum PV
``BEND:DMPS:400:BACT``. Every one shows ``IQR/range ~= 0.0000``: wide overall range, no movement
inside an operating period. That is what a quantity looks like when it is constant *within* a
machine configuration and steps *between* configurations -- and this corpus runs **Cu -> SC -> Cu**,
with the momentum PV that would reveal the change sitting in the dropped list.

THE HYPOTHESIS. The models cannot see which configuration the machine is in. If that is true, one
fact explains three separate negatives at once: the mode flag being byte-inert in a GBT (D-10), the
cross-shutdown failure (D-8), and sase's in-era null (D-13). Nobody has tested it.

THE DESIGN -- four feature variants on IDENTICAL rows, identical holdout, identical target handling:

    base        238 features                     the historical set (the control)
    retain      238 + 42 raw relative-IQR drops  the literal experiment
    momentum    238 + BEND:DMPS:400:BACT only    one column, the one the hypothesis names
    indicator   238 + a derived Cu/not-Cu flag   one column, in-range by construction

crossed with three model arms (``gbt_once``, ``gbt_rolling`` w=500/refit=200, ``mlp_tuned_rolling``)
on two cells = 24 fits. The window / dose / seed axes were answered by the raw rerun and are not
re-asked here.

WHY FOUR VARIANTS AND NOT TWO -- the ladder is what makes the outcomes distinguishable. "The model
cannot use these features" and "these features carry no information" are different findings and a
two-arm run cannot separate them:

  * ``retain`` null, ``momentum``/``indicator`` positive  => DILUTION. 42 near-constant columns among
    280 are unusable; one explicit configuration feature is not. A curation-design finding.
  * ``momentum`` null, ``indicator`` positive             => REPRESENTATION. The holdout's copper
    momenta run 8-10 GeV while the training block's copper rows (2022, pre-upgrade) run 4-6.2 GeV,
    so a tree cannot extrapolate on the RAW column past a split it never saw. A binary flag is
    in-range by construction. This is why the derived indicator is the fairer test, and the probe
    MEASURES the range overlap rather than assuming it.
  * all null where the features actually vary               => the configuration state carries no
    usable signal for this target. A genuine negative, reported as one.

⚠⚠ READ THE USABILITY GATE BEFORE ANY ACCURACY NUMBER. ``configuration_diagnostics.json`` reports,
per cell and per variant, the fraction of w=500 refit windows in which each retained column is
CONSTANT. A rolling refit fits on 500 trailing rows; if a column does not move inside those rows, a
tree has no split to make and a standardized MLP input is a constant bias -- the arm **cannot** use
the feature whatever the metric says, and its null is uninformative rather than evidential. On this
corpus that is expected to be near 1.0, which is precisely why ``gbt_once`` is carried: its training
block spans configurations, so it is the arm that actually tests the hypothesis.

⛔ THE CONFOUND, FIXED BEFORE THE RUN. A feature that steps only at configuration boundaries is also
a coarse CLOCK. A positive result says the model can condition on configuration IDENTITY. It does
not say the model has learned the physics of the machine change, and nothing here can separate the
two. Write the weaker sentence.

⚠ TWO MECHANISM NOTES THAT COST REAL DEBUGGING TIME IF MISSED:
 1. Retained columns are exempt from the Tukey INPUT clip as well as from the drop. A piecewise
    constant column has IQR ~ 0, so the fence collapses onto the modal value and clips every row
    from the other configuration back onto the dominant one -- the column would survive curation and
    arrive carrying nothing. ``preprocessing.preprocess_pipeline`` handles this; the probe asserts it.
 2. Variants change COLUMNS, never ROWS. Filtering, the time split and both scalers are per-row or
    per-column, so every variant sees a byte-identical ``y_true`` on a byte-identical holdout. The
    probe checks that rather than claiming it, because a comparison of R^2 across variants is only
    meaningful if it holds.

Target handling is the raw rerun's: ``--raw`` (``data.clip_targets=false``, no validity cap), so
post-restart truth is uncensored and the cross-configuration slice -- the slice the hypothesis is
about -- is actually readable. Era 0 stays the zero-censoring slice.

This script only FITS and DUMPS. Era split, matched-freshness references, cap sensitivity and
significance are functions of ``(ts, y_true)`` and live reader-side in
``scripts/readers/plot_curation_retention.py``.

Preflight (local, one second):
    .venv/bin/python scripts/probes/probe_curation_retention.py --check
Run on S3DF:
    sbatch scripts/jobs/probe_curation_retention.sbatch
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# One definition of the fitting code, imported rather than copied: the cadence schedule, the
# cold-start NaN and the parallel block layout must be bit-identical to the runs this is compared
# against, and a second copy is how they would drift apart.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_class_vs_cadence as probe  # noqa: E402  -- module object, see LAST_ITER_CAP below
from probe_class_vs_cadence import (  # noqa: E402
    CELLS,
    MOMENTUM_PV,
    REFIT_EVERY,
    WINDOW,
    fit_once,
    fit_rolling,
    metrics,
)

# ⚠ `LAST_ITER_CAP` must be read through the MODULE (`probe.LAST_ITER_CAP`), never imported by
# name: `from x import y` binds the value at import time, so a name-imported copy would stay
# (0, 0) forever and silently report every fit as converged.

# The variants, as DataConfig overrides. Every knob defaults to the historical behaviour, so `base`
# is an empty override set BY CONSTRUCTION -- the control is the absence of the mechanism, not a
# re-implementation of it, which is what keeps the golden test byte-identical.
VARIANTS: dict[str, dict[str, object]] = {
    "base": {},
    "retain": {"retain_configuration_features": True},
    "momentum": {"curation_exempt": [MOMENTUM_PV]},
    "indicator": {"add_machine_indicator": True},
}
BASE_VARIANT = "base"


@dataclass(frozen=True)
class Arm:
    """One fit. ``kind`` selects the estimator, ``cadence`` selects fit-once vs rolling refit."""

    name: str
    kind: str
    cadence: str

    @property
    def window(self) -> int:
        return WINDOW

    @property
    def refit_every(self) -> int:
        return REFIT_EVERY


# Three arms, deliberately. ``gbt_once`` is the arm that can actually use a configuration feature --
# its training block spans Cu -> SC, so it has both states to learn from -- and it is therefore the
# arm the hypothesis is about. The two rolling arms are carried to show the asymmetry, and because
# the registered point (w=500, refit=200) is where every other claim in the project lives.
ARMS: tuple[Arm, ...] = (
    Arm("gbt_once", "gbt", "once"),
    Arm("gbt_rolling", "gbt", "rolling"),
    Arm("mlp_tuned_rolling", "mlp_tuned", "rolling"),
)


def _unique_count(values: np.ndarray, decimals: int = 9) -> int:
    """Distinct finite values, rounded so float noise does not inflate a step function's count."""
    finite = values[np.isfinite(values)]
    return int(np.unique(np.round(finite, decimals)).size) if finite.size else 0


def configuration_diagnostics(
    new_cols: list[str],
    x_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    era: np.ndarray,
    window: int = WINDOW,
    refit_every: int = REFIT_EVERY,
) -> dict[str, dict[str, float]]:
    """Per retained column: can a model use it at all, and does the holdout sit inside train's range?

    THE THREE NUMBERS AND WHAT EACH DECIDES.

    ``frac_windows_constant`` -- fraction of w=500 refit windows in which the column does not move.
    Near 1.0 means the ROLLING arms cannot use it in principle, so their null is uninformative and
    only ``gbt_once`` tests the hypothesis. This is the gate; read it first.

    ``n_states_holdout`` / ``n_states_era0`` -- distinct values in the slice. A slice with ONE state
    cannot show a retention effect no matter what the feature carries, so a null there is REQUIRED,
    not evidence. Era 0 is the zero-censoring slice and is also the most likely to be single-state.

    ``frac_holdout_outside_train_range`` -- fraction of holdout rows whose value lies outside the
    training block's [min, max]. This is the extrapolation check that separates the raw momentum
    column from the derived flag: a tree cannot split past a value it never saw, so a high fraction
    here predicts that the raw column will fail while a binary indicator (0.0 by construction) will
    not. It is measured, not assumed.
    """
    from xfel.preprocess.configuration import window_constancy

    if not new_cols:
        return {}
    constancy = window_constancy(x_te, window=window, refit_every=refit_every)
    era0 = era == 0
    out: dict[str, dict[str, float]] = {}
    for i, col in enumerate(new_cols):
        tr_col, te_col = x_tr[:, i], x_te[:, i]
        finite_tr = tr_col[np.isfinite(tr_col)]
        if finite_tr.size:
            lo, hi = float(np.min(finite_tr)), float(np.max(finite_tr))
            outside = np.isfinite(te_col) & ((te_col < lo) | (te_col > hi))
            frac_outside = float(outside.sum() / max(int(np.isfinite(te_col).sum()), 1))
        else:
            lo = hi = float("nan")
            frac_outside = float("nan")
        out[col] = {
            "frac_windows_constant": float(constancy[i]),
            "n_states_train": _unique_count(tr_col),
            "n_states_holdout": _unique_count(te_col),
            "n_states_era0": _unique_count(te_col[era0]),
            "train_min": lo,
            "train_max": hi,
            "holdout_min": float(np.nanmin(te_col)) if np.isfinite(te_col).any() else float("nan"),
            "holdout_max": float(np.nanmax(te_col)) if np.isfinite(te_col).any() else float("nan"),
            "frac_holdout_outside_train_range": frac_outside,
            "std_train": float(np.nanstd(tr_col)),
            "std_holdout": float(np.nanstd(te_col)),
        }
    return out


def _print_diagnostics(cell_key: str, variant: str, diag: dict[str, dict[str, float]]) -> None:
    """The usability gate, printed before the metrics so it is read in the right order."""
    if not diag:
        print(f"[gate] {cell_key} / {variant}: no retained columns (the control)", flush=True)
        return
    const = np.array([d["frac_windows_constant"] for d in diag.values()], dtype=float)
    outside = np.array([d["frac_holdout_outside_train_range"] for d in diag.values()], dtype=float)
    era0_single = sum(1 for d in diag.values() if d["n_states_era0"] <= 1)
    print(
        f"[gate] {cell_key} / {variant}: {len(diag)} retained column(s); "
        f"median frac of w={WINDOW} refit windows CONSTANT = {np.nanmedian(const):.3f}; "
        f"{era0_single}/{len(diag)} take a SINGLE state in era 0; "
        f"median frac of holdout OUTSIDE the train range = {np.nanmedian(outside):.3f}",
        flush=True,
    )
    if np.nanmedian(const) >= 0.95:
        print(
            "[gate]   -> the ROLLING arms cannot use these columns in principle. Their null is "
            "UNINFORMATIVE; read gbt_once.",
            flush=True,
        )
    if era0_single == len(diag):
        print(
            "[gate]   -> era 0 is SINGLE-STATE for every retained column. A null there is REQUIRED, "
            "not evidence against the hypothesis.",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    ap.add_argument("--out", default="plots/curation_retention")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--variants",
        default=",".join(VARIANTS),
        help="comma-separated subset of " + ",".join(VARIANTS),
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        default=True,
        help="score against UNCENSORED truth (default on: the cross-configuration slice is the "
        "whole point and it is the one the winsorization destroyed)",
    )
    ap.add_argument("--censored", dest="raw", action="store_false", help="restore the old clip")
    ap.add_argument("--check", action="store_true", help="resolve imports + variants, then exit")
    args = ap.parse_args()

    wanted = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in wanted if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; known: {sorted(VARIANTS)}")
    if BASE_VARIANT not in wanted:
        raise SystemExit(
            f"{BASE_VARIANT!r} is the control every delta is measured against -- it cannot be "
            "dropped from the variant list"
        )

    from xfel.core.cell import Cell
    from xfel.core.config import load_recipe
    from xfel.core.config.schema import DataConfig
    from xfel.core.provenance import git_describe
    from xfel.evaluate.census.common import calendar_csv_for
    from xfel.evaluate.freshness import era_labels, format_era_windows
    from xfel.preprocess.configuration import CONFIG_INDICATOR_COL
    from xfel.preprocess.features import target_for
    from xfel.preprocess.prepare import prepare_cells
    from xfel.train.loading import load_and_label

    import sklearn.neural_network  # noqa: F401  -- fail here, not 30 minutes in
    import joblib  # noqa: F401

    if args.check:
        # Every variant must name REAL DataConfig fields; a typo would otherwise be a silently
        # ignored override and the arm would quietly duplicate the control.
        for name, overrides in VARIANTS.items():
            DataConfig(**overrides)
            print(f"[curation] variant {name:<10} -> {overrides or '(historical default)'}")
        print(f"[curation] arms: {[a.name for a in ARMS]}")
        print(
            f"[curation] {len(wanted)} variants x {len(ARMS)} arms x {len(CELLS)} cells = "
            f"{len(wanted) * len(ARMS) * len(CELLS)} fits"
        )
        print("[curation] imports resolve -- safe to sbatch")
        return

    xfel_home = os.environ.get("XFEL_HOME", ".")
    base_overrides = [
        f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
        # Same target transform as the registered path (scale-only); boosting is not scale-invariant.
        "model.distribution=gamma",
        "data.subsample_step=5",
        "data.save_pickle=true",
        f"data.pickle_output_dir={xfel_home}/cache",
    ]
    if args.raw:
        base_overrides.append("data.clip_targets=false")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cells = [Cell.from_key(k) for k in CELLS]

    # Label ONCE. The variants differ only in curation, which runs downstream of labelling, so
    # re-labelling per variant would burn ~20 minutes to reproduce the same frame four times.
    _meta, cfg0 = load_recipe(args.recipe, env=args.env, overrides=base_overrides)
    calendar = str(calendar_csv_for(cfg0.paths.calendar_dir, cells[0].line))
    labeled = load_and_label(cfg0, cells, calendar)
    target = target_for(cells[0].line)
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None

    results: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    curation: dict[str, dict] = {}
    diagnostics: dict[str, dict[str, dict]] = {}
    reference: dict[str, dict[str, np.ndarray]] = {}
    base_cols: list[str] = []
    tgt_offset = tgt_divisor = float("nan")

    for variant in wanted:
        overrides = [f"data.{k}={json.dumps(v)}" for k, v in VARIANTS[variant].items()]
        _meta, cfg = load_recipe(args.recipe, env=args.env, overrides=base_overrides + overrides)
        data = prepare_cells(labeled, cells, cfg)

        input_cols = list(data.input_cols)
        report = dict(data.curation_report)
        retained = list(report.get("retained_low_variability", []))
        if report.get("indicator_report", {}).get("added"):
            retained = [*retained, CONFIG_INDICATOR_COL]
        curation[variant] = report
        if variant == BASE_VARIANT:
            base_cols = list(input_cols)
            scaler = data.target_scaler
            tgt_offset = float(scaler.offset[0]) if scaler is not None else 0.0
            tgt_divisor = float(scaler.scale[0]) if scaler is not None else 1.0

        new_cols = [c for c in input_cols if c not in set(base_cols)]
        print(
            f"\n=== variant {variant}: {len(input_cols)} features "
            f"({len(new_cols)} beyond base), {len(retained)} retained by policy "
            f"{report.get('retention_policy')} ===",
            flush=True,
        )
        # The mechanism check from the module docstring, asserted rather than trusted: a retained
        # column that was Tukey-clipped would still be here and would carry nothing.
        clip_exempt = set(report.get("clip_exempt", []))
        missing_exempt = [c for c in retained if c in input_cols and c not in clip_exempt]
        if missing_exempt:
            raise RuntimeError(
                f"retained columns {missing_exempt[:5]} were NOT exempted from the Tukey input "
                "clip; a piecewise-constant column's fence collapses onto its modal value, so they "
                "would arrive at the model flattened. Refusing to produce a run that looks healthy "
                "and answers the wrong question."
            )

        results[variant] = {}
        diagnostics[variant] = {}
        for cell, (train_df, test_df) in data.per_cell_frames.items():
            tr, te = train_df.sort_index(), test_df.sort_index()
            y_tr = tr[target].to_numpy(dtype=np.float64)
            y_te = te[target].to_numpy(dtype=np.float64)
            ts = np.asarray(te.index.values, dtype="datetime64[ns]").astype("int64")

            # Variants change COLUMNS, never ROWS. If that ever stops being true, every cross-variant
            # delta below is comparing different populations, so it is checked, not assumed.
            if variant == BASE_VARIANT:
                reference[cell.key] = {"y": y_te, "ts": ts}
            else:
                ref = reference[cell.key]
                if not (
                    np.array_equal(ref["y"], y_te, equal_nan=True) and np.array_equal(ref["ts"], ts)
                ):
                    raise RuntimeError(
                        f"variant {variant!r} changed the {cell.key} holdout ROWS "
                        f"({len(ref['y'])} -> {len(y_te)}). Retention must only add columns; a "
                        "cross-variant R^2 delta is meaningless otherwise."
                    )

            era = era_labels(ts)
            diag = (
                configuration_diagnostics(
                    new_cols,
                    tr[new_cols].to_numpy(dtype=np.float64),
                    te[new_cols].to_numpy(dtype=np.float64),
                    era=era,
                )
                if new_cols
                else {}
            )
            diagnostics[variant][cell.key] = diag
            _print_diagnostics(cell.key, variant, diag)
            if variant == BASE_VARIANT:
                print(f"[era ] {cell.key}: {format_era_windows(ts)}", flush=True)

            x_tr = tr[input_cols].to_numpy(dtype=np.float64)
            x_te = te[input_cols].to_numpy(dtype=np.float64)
            results[variant][cell.key] = {}
            for arm in ARMS:
                if arm.cadence == "rolling" and len(x_te) <= arm.window:
                    print(f"[fit ]   {arm.name:<20} SKIPPED -- holdout shorter than the window")
                    continue
                pred = (
                    fit_once(x_tr, y_tr, x_te, arm.kind, args.seed)
                    if arm.cadence == "once"
                    else fit_rolling(
                        x_te,
                        y_te,
                        arm.kind,
                        args.seed,
                        window=arm.window,
                        refit_every=arm.refit_every,
                        n_jobs=n_jobs,
                    )
                )
                m = metrics(y_te, pred)
                results[variant][cell.key][arm.name] = m
                np.savez_compressed(
                    out_dir / f"{arm.name}__{variant}__{cell.key.replace('|', '_')}.npz",
                    ts_ns=ts,
                    y_true=y_te,
                    y_pred=pred,
                    arm=arm.name,
                    variant=variant,
                    cell=cell.key,
                    window=arm.window,
                    refit_every=arm.refit_every,
                    seed=args.seed,
                    n_features=len(input_cols),
                    n_retained=len(new_cols),
                    target_offset=tgt_offset,
                    target_divisor=tgt_divisor,
                    clip_targets=bool(not args.raw),
                )
                base_r2 = (
                    results.get(BASE_VARIANT, {}).get(cell.key, {}).get(arm.name, {}).get("r2")
                )
                delta = f"  d(base)={m['r2'] - base_r2:+.3f}" if base_r2 is not None else ""
                # Replaces sklearn's ConvergenceWarning flood with the number it was trying to
                # convey. Only shown when a fit actually hit the cap, so a clean arm stays quiet.
                n_cap, n_fit = probe.LAST_ITER_CAP
                cap = f"  [{n_cap}/{n_fit} fits hit max_iter]" if n_cap else ""
                print(
                    f"[fit ]   {arm.name:<20} R2={m['r2']:+.3f}  RMSE={m['rmse']:.4f}  "
                    f"MAE={m['mae']:.4f}  medAE={m['medae']:.4f}  n={m['n']:,}{delta}{cap}",
                    flush=True,
                )
            del x_tr, x_te
        del data
        gc.collect()

    payload = {
        "code": {"git_describe": git_describe()},
        "recipe": args.recipe,
        "seed": args.seed,
        "window": WINDOW,
        "refit_every": REFIT_EVERY,
        "clip_targets": bool(not args.raw),
        "target_offset": tgt_offset,
        "target_divisor": tgt_divisor,
        "variants": {k: VARIANTS[k] for k in wanted},
        "arms": [a.name for a in ARMS],
        "n_features": {v: c.get("n_selected") for v, c in curation.items()},
        "curation": curation,
        "results": results,
    }
    (out_dir / "curation_retention_result.json").write_text(
        json.dumps(payload, indent=2, default=str)
    )
    (out_dir / "configuration_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, default=str)
    )

    print(f"\n=== dR^2 vs {BASE_VARIANT} (whole holdout; era split is reader-side) ===")
    for cell_key in sorted(results[BASE_VARIANT]):
        print(f"  {cell_key}")
        print("    " + "variant".ljust(12) + "".join(a.name.rjust(20) for a in ARMS))
        for variant in wanted:
            row = "    " + variant.ljust(12)
            for arm in ARMS:
                cur = results[variant][cell_key].get(arm.name, {}).get("r2")
                ref = results[BASE_VARIANT][cell_key].get(arm.name, {}).get("r2")
                cell_txt = "n/a" if cur is None or ref is None else f"{cur - ref:+.4f}"
                row += cell_txt.rjust(20)
            print(row)
    print(
        f"\nDumps in {out_dir}. Read with:\n"
        f"  .venv/bin/python scripts/readers/plot_curation_retention.py --dir {out_dir}\n"
        "⚠ Read configuration_diagnostics.json FIRST: a null on an arm that could not use the "
        "feature, or in a slice where the feature has one state, is uninformative -- not evidence."
    )


if __name__ == "__main__":
    main()
