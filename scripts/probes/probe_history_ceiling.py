"""THE CEILING: what is achievable when the model is given recent pulse energy AND the mode.

⚠⚠ THIS IS A MONITORING CONFIGURATION, NOT A CONTROL SURROGATE. READ THIS BEFORE QUOTING ANY NUMBER
BELOW. Every arm here except the two controls-only ones (``controls``, ``controls_mode``) consumes
recently *measured* pulse energy as an input feature. A model that does that answers "what is the
machine delivering next, given what it just delivered".
It CANNOT answer the controls-engineer question -- "what happens to the intensity if I set X to
this other value" -- because the setting has not been tried, so no recent measurement of it exists.
This run establishes an UPPER BOUND and a REFERENCE POINT for the controls-only work. It does not
replace it, it is not a better version of it, and it must not be written up as if it were.

WHY IT EXISTS. Every arm in this project so far predicts intensity from machine CONTROL SETTINGS at
the same instant as the target. Against that, trivial references that consume recent measured energy
win outright: a 200-row rolling mean and plain persistence both beat our model on both cells
(persistence R^2 ~0.95-0.97 whole-holdout). Meanwhile the configuration the field actually deploys
-- including the LUME continual-learning setup this repo forked from -- fits *to energy*, i.e. it
has the readback. So a model given recent energy and the mode ought to fit very well. Nicholas wants
that measured, as a demonstration that the field-standard configuration produces a strong fit on
this corpus, and as the ceiling the controls-only numbers should be read against.

THE ARM SET, AND WHY IT HAS SIX ARMS RATHER THAN ONE. This project has already been burned once by
quoting a number with no control: a per-cell GBT's +0.151 was read as evidence for mode-awareness
when it was evidence for MODEL CLASS (the "GBT reframe", killed by D-10 one day later). So the
information sources are separated, and MODE GETS ITS OWN CONTROL:

    1. controls                 machine settings only          <- the current project baseline
    2. history                  recent energy only
    3. history_controls         recent energy + settings
    4. history_controls_mode    recent energy + settings + mode one-hot
    5. history_mode             recent energy + mode           (no settings)
    6. controls_mode            settings + mode                <- integrity: D-10 found this inert

  **4 vs 3 answers "does mode help once you have history?"** -- identical rows, identical fitting
  code, feature blocks identical apart from the two mode columns. 5 vs 2 asks the same question
  with the controls removed and corroborates (or fails to). Nothing else in the table answers it.

PRIOR EXPECTATION, STATED SO IT CAN BE WRONG. Mode conditioning has failed in every form tested:
per-mode heads (D-4, D-9 arm A), a mode flag (D-4 arm B, best of the NN three but still losing to
mode-blind on sase), fully separate models (D-9 arm C), and in a GBT where the flag was BYTE-INERT
and per-mode LOST to pooled by 0.058 on xleap (D-10). It may well fail here too. That is a finding
and it gets reported as one -- see reading H2 in the sbatch header.

TWO HISTORY SCOPES, BECAUSE THE SCOPE IS ITSELF A CONFOUND FOR 4-vs-3:
  ``hpool``  history over the interleaved beamline stream -- the last EM1K0 reading, whatever mode
             was being delivered. Physically what a monitor has.
  ``hcell``  history over that cell's own rows only. Stronger on the rare mode (XLEAP is ~8% of
             delivery, so a pooled lag at an XLEAP row is usually a SASE pulse) but it encodes mode
             identity into the features by construction.
  A mode margin that is large at ``hpool`` and ~0 at ``hcell`` means the flag was supplying ROUTING
  ("whose history is this?"), not physics. Never quote the pooled margin alone.

CAUSALITY. Every history feature at row *t* is built only from rows strictly earlier in time, and
training rows never see a holdout label (the per-cell split cuts each cell at its own row-count
boundary, so the xleap holdout opens ~5 weeks before the sase one and a union-wide build would leak
while still looking causal). Both guarantees live in ``xfel.evaluate.history`` and are pinned by
``tests/test_history_features.py``. ``--check`` re-runs the causality assertion before you submit.

Target handling matches the raw rerun: ``data.clip_targets=false``, no validity cap. Era 0 is the
clean slice (zero censored rows even under the old prep). The fitting helpers are IMPORTED from
``probe_class_vs_cadence`` so the cadence, window and refit schedule are literally the same code as
D-11/D-13; every slicing decision (era split, cap sensitivity, matched-freshness references,
significance) is reader-side and free.

Run on S3DF (needs the corpus + the ``[baselines]`` extra):
    .venv/bin/python scripts/probes/probe_history_ceiling.py --check     # locally first
    sbatch scripts/jobs/probe_history_ceiling.sbatch
Read:
    .venv/bin/python scripts/readers/plot_history_ceiling.py --dir plots/history_ceiling
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Imported, never copied: the schedule (window/refit cadence), the model factories and the two
# fitting functions are the SAME CODE D-11 and the raw rerun used, so a cadence difference between
# this run and those cannot creep in silently. Same for the free label/curation sanity lines.
import probe_class_vs_cadence as probe  # noqa: E402  -- module object, for LAST_ITER_CAP
from probe_class_vs_cadence import (  # noqa: E402
    REFIT_EVERY,
    WINDOW,
    curation_sanity,
    fit_once,
    fit_rolling,
    label_sanity,
    metrics,
)

CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
SCOPES = ("hpool", "hcell")
SCOPE_GROUPED = {"hpool": False, "hcell": True}

# Arms that carry no history block -- their scope is undefined, so they are fitted ONCE rather than
# duplicated per scope.
NO_HISTORY_ARMS = ("controls", "controls_mode")
HISTORY_ARMS = ("history", "history_controls", "history_controls_mode", "history_mode")
# The load-bearing pair. A second model class is run on exactly these two so the 4-vs-3 verdict can
# be checked for class-robustness without reintroducing the class confound anywhere else.
MLP_ARMS = ("history_controls", "history_controls_mode")


@dataclass(frozen=True)
class Arm:
    """One fit: a model class, a refit cadence, a feature set, and a history scope."""

    kind: str  # "gbt" | "mlp_tuned"
    cadence: str  # "once" | "rolling"
    features: str  # a key of xfel.evaluate.history.ARM_BLOCKS
    scope: str | None  # "hpool" | "hcell" | None for the history-free arms

    @property
    def name(self) -> str:
        base = f"{self.kind}_{self.cadence}_{self.features}"
        return base if self.scope is None else f"{base}_{self.scope}"


def build_arms(*, scopes: tuple[str, ...], cadences: tuple[str, ...], with_mlp: bool) -> list[Arm]:
    """The full arm list. History-free arms appear once; history arms appear once per scope."""
    arms: list[Arm] = []
    for cadence in cadences:
        for feats in NO_HISTORY_ARMS:
            arms.append(Arm("gbt", cadence, feats, None))
        for scope in scopes:
            for feats in HISTORY_ARMS:
                arms.append(Arm("gbt", cadence, feats, scope))
    if with_mlp:
        # Rolling only, and only on the primary pair. The tuned lbfgs MLP is the configuration that
        # collapsed the apparent xleap class gap (+2.020 -> +0.026) in the raw rerun -- the untuned
        # 400-iter Adam net was misconfigured at n=500, not losing.
        for scope in scopes:
            for feats in MLP_ARMS:
                arms.append(Arm("mlp_tuned", "rolling", feats, scope))
    return arms


def _pooled_stream(per_cell_frames, cells_sorted, input_cols: list[str], target: str) -> dict:
    """Interleave every cell's train and holdout rows into ONE time-ordered beamline stream.

    Pooling is what makes 4-vs-3 possible at all: mode is constant inside a cell, so a mode flag can
    only be measured against a model that sees both cells' rows. It is also what a monitor actually
    observes -- the machine delivers one mode at a time down one line.
    """
    ts_p, y_p, x_p, owner_p, train_p = [], [], [], [], []
    for i, cell in enumerate(cells_sorted):
        train_df, test_df = per_cell_frames[cell]
        for df, is_train in ((train_df.sort_index(), True), (test_df.sort_index(), False)):
            ts_p.append(np.asarray(df.index.values, dtype="datetime64[ns]").astype("int64"))
            y_p.append(df[target].to_numpy(dtype=np.float64))
            x_p.append(df[input_cols].to_numpy(dtype=np.float64))
            owner_p.append(np.full(len(df), i, dtype=np.int64))
            train_p.append(np.full(len(df), is_train, dtype=bool))

    ts = np.concatenate(ts_p)
    order = np.argsort(ts, kind="stable")
    return {
        "ts": ts[order],
        "y": np.concatenate(y_p)[order],
        "x": np.concatenate(x_p)[order],
        "owner": np.concatenate(owner_p)[order],
        "is_train": np.concatenate(train_p)[order],
    }


def causality_self_check(spec) -> None:
    """Re-run the guarantee the unit tests pin, here, on the machine that will run the job.

    A leak in the history block would produce a spectacular and meaningless R^2 that looks exactly
    like success, so the assertion is cheap enough to repeat at preflight rather than trust.
    """
    from xfel.evaluate.history import build_history_features, build_split_history

    rng = np.random.default_rng(0)
    n = 400
    ts = np.arange(n, dtype="int64") * 5_000_000_000
    y = rng.normal(size=n)
    base = build_history_features(ts, y, spec=spec)
    t = 250
    bumped = y.copy()
    bumped[t] += 17.0
    after = build_history_features(ts, bumped, spec=spec)
    if not np.array_equal(np.nan_to_num(base[: t + 1]), np.nan_to_num(after[: t + 1])):
        raise SystemExit("LEAK: perturbing y[t] changed a history feature at a row <= t")

    is_train = np.zeros(n, dtype=bool)
    is_train[: n // 2] = True
    is_train[n // 2 + 10] = True  # a training row LATER in time than some holdout rows
    split = build_split_history(ts, y, is_train=is_train, spec=spec)
    split_b = build_split_history(ts, bumped, is_train=is_train, spec=spec)
    moved = ~np.isclose(
        np.nan_to_num(split[is_train]), np.nan_to_num(split_b[is_train]), equal_nan=True
    )
    if moved.any():
        raise SystemExit("LEAK: a holdout label reached a training row's history features")
    print("[hist] causality self-check PASSED (no forward read, no holdout label in train rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--recipe",
        default="continual-sxr-v2-taper",
        help="taper-confirmed by default so the xleap cell is beam-confirmed, not calendar-only",
    )
    ap.add_argument("--env", default="s3df")
    ap.add_argument("--out", default="plots/history_ceiling")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lags", default="1,2", help="energy lags, in rows")
    ap.add_argument("--windows", default="10,100", help="trailing-mean windows, in rows")
    ap.add_argument("--no-dt", action="store_true", help="drop dt_prev_min (the staleness column)")
    ap.add_argument("--scopes", default="hpool,hcell")
    ap.add_argument("--cadences", default="once,rolling")
    ap.add_argument(
        "--with-mlp",
        action="store_true",
        help="add a tuned lbfgs MLP on the primary pair -- class-robustness of the 4-vs-3 verdict",
    )
    ap.add_argument(
        "--clip-targets",
        action="store_true",
        help="reproduce the OLD censored prep. Never for headline numbers; the default is raw.",
    )
    ap.add_argument("--check", action="store_true", help="resolve imports, list arms, then exit")
    args = ap.parse_args()

    from xfel.core.cell import Cell
    from xfel.core.config import load_recipe
    from xfel.core.provenance import git_describe
    from xfel.evaluate.census.common import calendar_csv_for
    from xfel.evaluate.freshness import window_span_minutes
    from xfel.evaluate.history import (
        HistorySpec,
        assemble_features,
        build_split_history,
        history_feature_names,
        history_warmup_rows,
        mode_onehot,
    )
    from xfel.preprocess.features import target_for
    from xfel.preprocess.prepare import prepare_cells
    from xfel.train.loading import load_and_label

    import joblib  # noqa: F401  -- fail here, not 40 minutes into a node allocation
    import sklearn.neural_network  # noqa: F401

    spec = HistorySpec(
        lags=tuple(int(v) for v in args.lags.split(",") if v.strip()),
        windows=tuple(int(v) for v in args.windows.split(",") if v.strip()),
        include_dt=not args.no_dt,
    )
    scopes = tuple(s.strip() for s in args.scopes.split(",") if s.strip())
    cadences = tuple(c.strip() for c in args.cadences.split(",") if c.strip())
    for s in scopes:
        if s not in SCOPES:
            raise SystemExit(f"unknown history scope {s!r}; known: {SCOPES}")
    for c in cadences:
        if c not in ("once", "rolling"):
            raise SystemExit(f"unknown cadence {c!r}")
    arms = build_arms(scopes=scopes, cadences=cadences, with_mlp=args.with_mlp)
    warmup = history_warmup_rows(spec)
    if warmup >= WINDOW:
        raise SystemExit(
            f"history warmup ({warmup} rows) must stay below the refit window ({WINDOW}), or the "
            "first rolling fit block contains rows with no history at all"
        )

    if args.check:
        causality_self_check(spec)
        print(f"[hist] features: {history_feature_names(spec)} (warmup {warmup} rows)")
        print(f"[hist] {len(arms)} arms:")
        for arm in arms:
            print(f"[hist]   {arm.name}")
        print("[hist] imports resolve -- safe to sbatch")
        return

    xfel_home = os.environ.get("XFEL_HOME", ".")
    overrides = [
        f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
        # prepare_cells picks the TARGET transform from model.distribution: gamma -> scale-only
        # (z = y/p99). Omitting it silently fits a min-max target and moves every number.
        "model.distribution=gamma",
        "data.subsample_step=5",
        "data.save_pickle=true",
        f"data.pickle_output_dir={xfel_home}/cache",
    ]
    if not args.clip_targets:
        # Uncensored truth, as in the raw rerun. No validity cap is applied in prep either -- the
        # cap is a reader-side sensitivity, so this job does not depend on the unresolved EM1K0
        # ceiling question.
        overrides.append("data.clip_targets=false")

    _meta, cfg = load_recipe(args.recipe, env=args.env, overrides=overrides)
    cells = [Cell.from_key(k) for k in CELLS]
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, cells[0].line))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labeled = load_and_label(cfg, cells, calendar)
    label_report = label_sanity(labeled, cells, out_dir)
    data = prepare_cells(labeled, cells, cfg)
    curation = curation_sanity(data, out_dir)

    target = target_for(data.line)
    input_cols = list(data.input_cols)
    n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) or None
    scaler = data.target_scaler
    tgt_offset = float(scaler.offset[0]) if scaler is not None else 0.0
    tgt_divisor = float(scaler.scale[0]) if scaler is not None else 1.0

    cells_sorted = sorted(data.per_cell_frames)
    stream = _pooled_stream(data.per_cell_frames, cells_sorted, input_cols, target)
    ts, y, owner, is_train = (
        stream["ts"],
        stream["y"],
        stream["owner"],
        stream["is_train"],
    )
    n_ties = int(np.sum(np.diff(ts) <= 0))
    print(
        f"[hist] pooled stream: {len(ts):,} rows over {len(cells_sorted)} cells "
        f"({int(is_train.sum()):,} train / {int((~is_train).sum()):,} holdout), "
        f"{len(input_cols)} control features, {n_ties} non-increasing timestamp steps",
        flush=True,
    )

    # Both scopes are always BUILT (cheap, pure numpy) even when only one is fitted, so the training
    # row mask below is identical across scopes and every arm is fitted on exactly the same rows.
    history = {
        scope: build_split_history(
            ts,
            y,
            is_train=is_train,
            spec=spec,
            group=owner if SCOPE_GROUPED[scope] else None,
        )
        for scope in SCOPES
    }
    hist_ok = np.ones(len(ts), dtype=bool)
    for block in history.values():
        hist_ok &= np.isfinite(block).all(axis=1)

    train_sel = is_train & hist_ok
    test_sel = ~is_train
    dropped = int(is_train.sum() - train_sel.sum())
    print(
        f"[hist] history warmup dropped {dropped:,} training rows "
        f"({100.0 * dropped / max(int(is_train.sum()), 1):.3f}%)",
        flush=True,
    )
    bad_test = int((~hist_ok[test_sel]).sum())
    if bad_test:
        # Structurally impossible (holdout rows follow the whole training block), so this is a bug
        # signal, not a data quirk. Fail rather than quietly scoring a shorter holdout.
        raise SystemExit(
            f"{bad_test:,} holdout rows have non-finite history features -- expected 0. "
            "Do not read any metric from this run until that is explained."
        )

    modes_all = [cells_sorted[i].mode for i in owner]
    mode_hot = mode_onehot(modes_all, [c.mode for c in cells_sorted])

    blocks_tr: dict[str, np.ndarray] = {
        "controls": stream["x"][train_sel],
        "mode": mode_hot[train_sel],
    }
    blocks_te: dict[str, np.ndarray] = {
        "controls": stream["x"][test_sel],
        "mode": mode_hot[test_sel],
    }
    y_tr, y_te = y[train_sel], y[test_sel]
    ts_te, owner_te = ts[test_sel], owner[test_sel]
    del stream["x"]

    # What every window MEANS in wall-clock time, per cell. Recorded at fit time so it can never be
    # left out of a table: a row window is not a time window, and saying otherwise is what killed
    # claim D. Reported for the refit window AND for each history window.
    spans: dict[str, dict[str, dict[str, float]]] = {}
    for i, cell in enumerate(cells_sorted):
        cell_ts = ts_te[owner_te == i]
        spans[cell.key] = {
            f"w{w}": window_span_minutes(cell_ts, w) for w in (*spec.windows, *spec.lags, WINDOW)
        }
        print(f"[hist] {cell.key}: {len(cell_ts):,} holdout rows; what a row window means in TIME:")
        for label, s in spans[cell.key].items():
            print(
                f"[hist]     {label:<8} median {s['median_min']:>9.1f} min | "
                f"p90 {s['p90_min']:>10.1f} min | max {s['max_min']:>11.1f} min",
                flush=True,
            )

    results: dict[str, dict[str, dict[str, float]]] = {c.key: {} for c in cells_sorted}
    arm_meta: dict[str, dict] = {}
    print(f"\n[hist] fitting {len(arms)} arms (window {WINDOW}, refit every {REFIT_EVERY})\n")

    for arm in arms:
        scope_key = arm.scope or SCOPES[0]
        blocks_tr["history"] = history[scope_key][train_sel]
        blocks_te["history"] = history[scope_key][test_sel]
        x_tr = assemble_features(blocks_tr, arm.features)
        x_te = assemble_features(blocks_te, arm.features)

        if arm.cadence == "once":
            # Fit-once is safe on the pooled stream: the training block is 1.3M rows and holds
            # plenty of BOTH cells, so neither is starved.
            pred = fit_once(x_tr, y_tr, x_te, arm.kind, args.seed)
        else:
            # ⚠ REFIT PER CELL, even though the stream is pooled. Pooling is required for the
            # FEATURES -- mode is constant inside a cell, so the 4-vs-3 test needs one stream --
            # but it must NOT extend to the refit SCHEDULE. xleap is 5.2% of holdout rows, so a
            # 500-row POOLED window holds ~26 xleap rows: the model fits sase and is then asked
            # to predict xleap. The first run showed exactly that, R2 -100 with RMSE 0.33, which
            # is the signature of a mismatched model scored on a low-variance slice (the same arm
            # scored -0.001 per-cell in the taper run, on identical rows).
            # Fitted on HOLDOUT rows only, strictly causally: row t is predicted by a model fit on
            # rows [t-window, t) OF ITS OWN CELL. Ordinary online learning, same code as D-11.
            pred = np.full(len(x_te), np.nan)
            for i, cell in enumerate(cells_sorted):
                sel = owner_te == i
                n_cell = int(sel.sum())
                if n_cell <= WINDOW:
                    # Leave NaN rather than fabricate: fit_rolling would raise, and an all-NaN
                    # arm read as "n=0" downstream is worse than an explicit gap.
                    print(
                        f"[hist]   {arm.name}: {cell.mode} has {n_cell:,} rows <= window "
                        f"{WINDOW}, rolling SKIPPED for that cell",
                        flush=True,
                    )
                    continue
                pred[sel] = fit_rolling(
                    x_te[sel],
                    y_te[sel],
                    arm.kind,
                    args.seed,
                    window=WINDOW,
                    refit_every=REFIT_EVERY,
                    n_jobs=n_jobs,
                )
        del x_tr, x_te

        arm_meta[arm.name] = {
            "kind": arm.kind,
            "cadence": arm.cadence,
            "features": arm.features,
            "history_scope": arm.scope,
            "window": WINDOW,
            "refit_every": REFIT_EVERY,
            "seed": args.seed,
        }
        for i, cell in enumerate(cells_sorted):
            sel = owner_te == i
            m = metrics(y_te[sel], pred[sel])
            results[cell.key][arm.name] = m
            np.savez_compressed(
                out_dir / f"{arm.name}__{cell.key.replace('|', '_')}.npz",
                ts_ns=ts_te[sel],
                y_true=y_te[sel],
                y_pred=pred[sel],
                arm=arm.name,
                cell=cell.key,
                kind=arm.kind,
                cadence=arm.cadence,
                features=arm.features,
                history_scope=arm.scope or "none",
                section=arm.features,
                window=WINDOW,
                refit_every=REFIT_EVERY,
                seed=args.seed,
                target_offset=tgt_offset,
                target_divisor=tgt_divisor,
                clip_targets=bool(args.clip_targets),
            )
            # ⚠ read through the MODULE: `from x import y` would bind (0, 0) at import time.
            # Replaces sklearn's ConvergenceWarning flood with the count it was conveying; quiet
            # when nothing hit the cap.
            n_cap, n_fit = probe.LAST_ITER_CAP
            cap = f"  [{n_cap}/{n_fit} fits hit max_iter]" if n_cap else ""
            print(
                f"[hist] {arm.name:<44} {cell.mode:<6} R2={m['r2']:+.4f}  RMSE={m['rmse']:.4f}  "
                f"MAE={m['mae']:.4f}  n={m['n']:,}{cap}",
                flush=True,
            )
        del pred

    payload = {
        "code": {"git_describe": git_describe()},
        "recipe": args.recipe,
        "window": WINDOW,
        "refit_every": REFIT_EVERY,
        "seed": args.seed,
        "clip_targets": bool(args.clip_targets),
        "target_offset": tgt_offset,
        "target_divisor": tgt_divisor,
        "history_spec": {
            "lags": list(spec.lags),
            "windows": list(spec.windows),
            "include_dt": spec.include_dt,
            "feature_names": list(history_feature_names(spec)),
            "warmup_rows": warmup,
        },
        "window_span_minutes": spans,
        "n_train_rows": int(train_sel.sum()),
        "n_holdout_rows": int(test_sel.sum()),
        "n_train_rows_dropped_to_warmup": dropped,
        "arm_meta": arm_meta,
        "label_sanity": label_report,
        "curation": {k: v for k, v in curation.items() if k != "drop_reasons"},
        "prepare_notes": list(data.notes),
        "results": results,
    }
    (out_dir / "history_ceiling_result.json").write_text(json.dumps(payload, indent=2, default=str))

    print(f"\n=== {len(arms)} arms dumped to {out_dir} ===")
    print(
        "Read with: .venv/bin/python scripts/readers/plot_history_ceiling.py --dir "
        f"{out_dir}\nEra split, cap sensitivity, the matched-freshness references (persistence, "
        "tuned rolling\nmean, blocked level) and the 4-vs-3 bootstrap are all reader-side and free."
    )
    print(
        "\n⚠ MONITORING CONFIGURATION. Every arm with a history block consumes measured intensity\n"
        "  at inference time. It bounds what is achievable; it does not answer 'what if I set X'."
    )


if __name__ == "__main__":
    main()
