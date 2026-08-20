"""D-11: is the winning ingredient the MODEL CLASS, or the REFIT CADENCE?

THE PROBLEM. In mJ, a causally-refit GBT reaches R^2 0.81 (sase) / 0.54 (xleap), while every NN
regime sits BELOW ZERO in the deployment era (−1.4 / −2.4, i.e. worse than predicting one number
forever). That looks like "boosted trees beat neural nets on this data". But the two differ in TWO
ways at once:

    GBT  : refits every 200 rows on the trailing 500 rows        <- sees recent (x, y) constantly
    NN   : warm-starts ONCE on the training block, then at most  <- never sees a holdout target
           a few dozen drift-triggered retrains

Nothing in this project has ever varied the second axis. So "the limit is model class" is not
established -- it is one of two live explanations, and the cheaper one to fix operationally (refit
more often) has never been tried.

THE DESIGN. A 2x2 on identical rows, same features, same holdout:

                  | fit ONCE on the train block | refit every 200 rows on trailing 500
      -----------------------------------------------------------------------------
      GBT         |            (a)              |        (b)  = 0.81 / 0.54, known
      MLP         |            (c)              |        (d)
      -----------------------------------------------------------------------------

Reading it:
  (b) high, (a) LOW   -> CADENCE is what matters; the class is close to irrelevant
  (b) high, (a) high  -> CLASS is what matters; our NN pipeline is simply losing something else
  (d) ~ (b)           -> an MLP refit on the same schedule is as good -> the network was never the
                         problem, and the fix is operational (refit often), not architectural
  (d) << (b)          -> genuine class effect: trees beat nets on this tabular, drifting problem

⚠ WHAT THE CADENCE AXIS REALLY BUYS, stated plainly because it is easy to mistake for leakage: the
rolling arms train on PAST HOLDOUT ROWS -- strictly causal (row t is predicted from rows < t), never
row t or later. That is ordinary online learning and it is what an operational surrogate would do.
But it does mean the rolling arms get to see recent MEASURED intensity as training labels, while the
fit-once arms never see any holdout target at all. That is exactly the difference under test.

================================================================================================
THE RAW-TARGET RERUN (2026-08-09) -- ``--arms full --raw``
================================================================================================
The D-11 run above scored against a WINSORIZED target. ``clip_outliers_iqr`` clipped the target with
Tukey fences fit on train+holdout BEFORE the split, pinning 24.15% of the sase holdout (40.1%
post-shutdown) and 8.88% of xleap at 0.859267 mJ. A level-tracking arm earns EXACT ZERO ERROR on a
censored row, so the censoring inflated precisely the arms under comparison. Era 0 has ZERO censored
rows and is therefore the only clean slice.

``--raw`` sets ``data.clip_targets=false`` (Phase-1 knob, default-off so the golden test stays
pinned) and leaves ``target_validity_cap`` unset. **No cap is applied in prep at all** -- the cap is
made non-load-bearing instead: the per-row dumps let the reader recompute every metric at any cap
with no refits, so a physically-motivated cap becomes a reported SENSITIVITY rather than a baked-in
assumption. That also keeps this job independent of the unresolved "was the 2026 SXR beam the copper
linac?" question, which must be answered by a human before any label or cap is treated as truth.

⚠ NEVER substitute a quantile fence fit on a block: train-only p99.9 = 3.11 mJ and drops 9.35% of
the sase holdout, because the post-restart regime is out of the fit block's range BY CONSTRUCTION.
That is the original bug wearing a quantile.

⚠ COLD-START CONSTRAINT on the window sweep: ``fit_rolling`` leaves ``[0, window)`` NaN and xleap
era 0 is only ~6,877 rows, so w=10000 would leave ZERO era-0 coverage on that cell. The sweep is
therefore capped at {500, 2000} for sparse cells; era 0 is the uncensored slice and losing it
defeats the rerun.

This script only FITS and DUMPS. Every slicing decision -- era split, cap sensitivity, the
matched-freshness baselines, significance -- is a function of (ts, y_true) and lives reader-side in
``xfel.evaluate.freshness`` / ``plot_class_vs_cadence.py``, so it is free and rerunnable without the
cluster. Dump the full trace; decide the slicing later.

Metrics printed here are in the prepared target's units; the dumps carry the divisor so the reader
converts to mJ (R^2 is invariant to that affine map; RMSE/MAE/median-AE are not).

Run on S3DF (needs the corpus + the ``[baselines]`` extra for the GBT):
    sbatch scripts/jobs/probe_class_vs_cadence.sbatch          # D-11, censored target (historical)
    sbatch scripts/jobs/probe_class_vs_cadence_raw.sbatch      # the 2026-08-09 raw-target rerun
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW = 500  # trailing rows a rolling refit sees -- the GBT's registered value
REFIT_EVERY = 200  # rolling refit cadence -- the GBT's registered value
CELLS = ("sase|SXR|SC", "xleap|SXR|SC")

# Job-spec sections (1-D cuts through the registered point, not the full cube -- its corners are
# uninformative and it explodes).
WINDOW_SWEEP = (500, 2000, 10000)
WINDOW_SWEEP_SPARSE = (500, 2000)  # xleap: w=10000 cold-starts past the whole of era 0
DOSE_SWEEP = (50, 200, 1000)
SEED_SPREAD = (42, 43, 44)

# The taper-relabel arm list. Deliberately three arms, not seventeen: the window, dose and seed
# questions were ANSWERED by the raw rerun, and re-asking them on a cell with half the era-0 rows
# would add noise, not power. What is under test is one margin -- gbt_rolling minus the blocked
# level, era 0, on a physically confirmed xleap cell -- so the run carries the rolling arm, the
# fit-once anchor that makes the cadence axis readable, and the TUNED MLP (the untuned one was
# misconfigured, not losing, which is what killed the class effect).
# ⚠ w=500 ONLY on xleap. Confirmed era 0 is 3,648 rows, so w=2000 leaves 1,648 usable and w=10000
# leaves ZERO -- an unpruned sweep silently produces empty era-0 arms rather than failing.
TAPER_WINDOW = 500

# Cells whose delivery is sparse enough that a fixed ROW window spans a wildly different amount of
# TIME -- 500 rows is ~46 min on sase but a median 123 min / p90 ~5 d on xleap. The reader reports
# the actual spans; this only caps the sweep so era 0 keeps coverage.
SPARSE_CELLS = ("xleap",)

# The taper detector's own inputs. If curation dropped these, the mode flag could not carry taper
# information even in principle -- one of the job's free label-sanity checks.
TAPER_INPUT_HINTS = ("BEND:DMPS:400:BACT", "USEG:UNDS:")
MOMENTUM_PV = "BEND:DMPS:400:BACT"
# The restart boundary. Any date inside the 2026-01..04 delivery gap gives the same split, so this
# is insensitive; it is written as the Run 25 -> Run 26 boundary because that is what it means.
RESTART_BOUNDARY = "2026-03-01"


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """R^2/RMSE/MAE/median-AE over rows finite in both -- delegates to the shared metric set."""
    from xfel.evaluate.freshness import metric_set

    return metric_set(y, p)


def make_gbt(seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=150, random_state=seed)


def make_mlp(seed: int):
    from sklearn.neural_network import MLPRegressor

    # Comparable in spirit to the project's trunk (a few hundred units, 2 hidden layers). Held fixed
    # across both cadences so the cadence axis is the only thing moving within a class.
    return MLPRegressor(
        hidden_layer_sizes=(256, 128),
        max_iter=400,
        early_stopping=False,
        random_state=seed,
    )


def make_mlp_tuned(seed: int):
    """A small-n-appropriate MLP: L-BFGS + strong L2, for the 'misconfigured, not losing' test.

    The audit found the stock arm's within-block deviations score R^2 = −0.505 on xleap era 0 --
    pure added noise, the signature of an untuned 400-iter Adam net on 500 rows rather than of a
    class that genuinely loses. L-BFGS is a full-batch second-order method that actually converges
    at n=500, and the heavier alpha is the standard small-sample guard.
    """
    from sklearn.neural_network import MLPRegressor

    return MLPRegressor(
        hidden_layer_sizes=(64, 32),
        solver="lbfgs",
        alpha=1.0,
        max_iter=2000,
        random_state=seed,
    )


FACTORIES = {"gbt": make_gbt, "mlp": make_mlp, "mlp_tuned": make_mlp_tuned}


@dataclass(frozen=True)
class Arm:
    """One fit to run. ``section`` records which job-spec question it answers."""

    kind: str
    cadence: str  # "once" | "rolling"
    window: int
    refit_every: int
    seed: int
    section: str

    @property
    def name(self) -> str:
        # The D-11 2x2 keeps its ORIGINAL names so a default run still writes
        # ``gbt_rolling__sase_SXR_SC.npz`` -- ``plot_class_vs_cadence.py`` and the existing
        # ``plots/class_vs_cadence/`` dumps depend on them, and CLAUDE.md cites the reproduce line.
        if self.section == "d11":
            return f"{self.kind}_{self.cadence}"
        if self.cadence == "once":
            return f"{self.kind}_once_s{self.seed}"
        return f"{self.kind}_w{self.window}_r{self.refit_every}_s{self.seed}"

    @property
    def key(self) -> tuple:
        """Identity for de-duplication: the registered point is shared by several sections."""
        return (self.kind, self.cadence, self.window, self.refit_every, self.seed)


def build_arms(*, sparse: bool, full: bool, seed: int, mode: str = "full") -> list[Arm]:
    """The arm list for one cell: the D-11 2x2, the job spec's 1-D sections, or the taper subset.

    Sections intersect at the registered point (w=500, refit=200, seed 42); it is fitted ONCE and
    reused, which is why ``full`` totals ~17 per cell rather than the product of the sweeps.
    """
    arms: list[Arm] = []
    seen: set[tuple] = set()

    def add(arm: Arm) -> None:
        if arm.key not in seen:
            seen.add(arm.key)
            arms.append(arm)

    if mode == "taper":
        add(Arm("gbt", "once", TAPER_WINDOW, REFIT_EVERY, seed, "cadence_baseline"))
        add(Arm("gbt", "rolling", TAPER_WINDOW, REFIT_EVERY, seed, "window"))
        add(Arm("mlp_tuned", "rolling", TAPER_WINDOW, REFIT_EVERY, seed, "tuned"))
        return arms

    if not full:
        for kind in ("gbt", "mlp"):
            add(Arm(kind, "once", WINDOW, REFIT_EVERY, seed, "d11"))
            add(Arm(kind, "rolling", WINDOW, REFIT_EVERY, seed, "d11"))
        return arms

    windows = WINDOW_SWEEP_SPARSE if sparse else WINDOW_SWEEP
    for kind in ("gbt", "mlp"):
        add(Arm(kind, "once", WINDOW, REFIT_EVERY, seed, "cadence_baseline"))
    for kind in ("gbt", "mlp"):
        for w in windows:
            add(Arm(kind, "rolling", w, REFIT_EVERY, seed, "window"))
    for kind in ("gbt", "mlp"):
        for r in DOSE_SWEEP:
            add(Arm(kind, "rolling", WINDOW, r, seed, "dose"))
    for kind in ("gbt", "mlp"):
        for s in SEED_SPREAD:
            add(Arm(kind, "rolling", WINDOW, REFIT_EVERY, s, "seed"))
    add(Arm("mlp_tuned", "rolling", WINDOW, REFIT_EVERY, seed, "tuned"))
    return arms


#: Set by :func:`fit_once` / :func:`fit_rolling` to ``(n_hit_cap, n_fits)`` for the LAST call.
#: A module global rather than a return value so the public signatures stay stable for the four
#: probes that import them; read it immediately after the call or not at all.
LAST_ITER_CAP: tuple[int, int] = (0, 0)


def _hit_iteration_cap(model) -> bool:
    """Did this fit stop because it ran out of iterations rather than because it converged?

    This is the information sklearn's ConvergenceWarning carries. We take it from ``n_iter_``
    instead, because the warning is raised inside joblib WORKER PROCESSES and printing it there
    produced ~300 warnings at six lines each -- 2,000 lines of scroll that buried the results.
    Counting is not silencing: the fraction of fits that hit the cap is reported per arm, and it
    is strictly more informative than the same sentence repeated 300 times.

    ⚠ Gated on ``solver`` and not on ``n_iter_``/``max_iter`` alone. A boosted tree has BOTH of
    those (``HistGradientBoostingRegressor.max_iter`` is the number of boosting rounds), so the
    obvious duck-type reports every completed GBT as a convergence failure -- it did, on the first
    version of this function. Only the neural net carries ``solver``.
    """
    if getattr(model, "solver", None) is None:
        return False
    n_iter = getattr(model, "n_iter_", None)
    max_iter = getattr(model, "max_iter", None)
    return bool(n_iter is not None and max_iter is not None and n_iter >= max_iter)


def fit_once(x_tr, y_tr, x_te, kind: str, seed: int) -> np.ndarray:
    """Fit a single model on the whole training block and predict the entire holdout."""
    global LAST_ITER_CAP
    m = FACTORIES[kind](seed)
    m.fit(x_tr, y_tr)
    LAST_ITER_CAP = (int(_hit_iteration_cap(m)), 1)
    return np.asarray(m.predict(x_te), dtype=float)


def _block(args):
    x, y, t, kind, seed, window, refit_every = args
    m = FACTORIES[kind](seed)
    m.fit(x[t - window : t], y[t - window : t])
    stop = min(t + refit_every, len(x))
    return t, stop, np.asarray(m.predict(x[t:stop]), dtype=float), _hit_iteration_cap(m)


def fit_rolling(
    x: np.ndarray,
    y: np.ndarray,
    kind: str,
    seed: int,
    *,
    window: int = WINDOW,
    refit_every: int = REFIT_EVERY,
    n_jobs: int | None = None,
) -> np.ndarray:
    """Causal rolling refit: predict rows [t, t+refit_every) from a model fit on [t-window, t).

    Mirrors ``rolling_gbt_quantiles`` exactly (same window, same cadence, same cold-start NaN), so a
    GBT run through here reproduces the D-10 protocol and the MLP is held to the identical schedule.
    Blocks are independent -- each depends only on its own trailing window -- so they parallelise.
    ``blocked_level`` in ``xfel.evaluate.freshness`` mirrors this schedule exactly; that alignment is
    what makes it a matched-INFORMATION reference, and a test pins it.
    """
    from joblib import Parallel, delayed

    # Fail loudly rather than returning an all-NaN vector. With len(x) <= window the start list is
    # empty and every prediction stays NaN, which downstream reads as "n=0" and quietly poisons the
    # whole comparison -- a silent nothing is far worse here than a crash.
    if len(x) <= window:
        raise ValueError(
            f"rolling refit needs more than {window} rows, got {len(x)}: every prediction "
            "would be a cold-start NaN"
        )
    global LAST_ITER_CAP
    out = np.full(len(x), np.nan)
    starts = list(range(window, len(x), refit_every))
    jobs = [(x, y, t, kind, seed, window, refit_every) for t in starts]
    n_capped = 0
    for t, stop, pred, capped in Parallel(n_jobs=n_jobs or -1, prefer="processes")(
        delayed(_block)(j) for j in jobs
    ):
        out[t:stop] = pred
        n_capped += int(capped)
    LAST_ITER_CAP = (n_capped, len(starts))
    return out


# --- label sanity (rides along free -- prep runs anyway) ---------------------
def _pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.2f}%" if d else "n/a"


def label_sanity(labeled, cells, out_dir: Path) -> dict:
    """The three free log lines: momentum split at the restart, XLEAP gating, curation coverage.

    ⚠ SCOPE CORRECTION vs the job spec as written. The spec asked for firing rates of
    ``energy_unsteady`` / ``energy_implausible``. Those gates live ONLY in
    ``taper.service.xleap_timeline`` (the SnapshotStore path), and the corpus labeling path does not
    call it: ``fuse.label_archiver`` -> ``taper_label.add_taper_flag`` -> ``detect.lasing_mask``,
    which consults the undulator-K matrix and NOTHING ELSE. So neither gate can fire on this corpus,
    and the worry that an SC-shaped momentum band (2.5-5.5 GeV) silently clears Run 26 copper rows
    to not-XLEAP does not apply to these labels. What ACTUALLY gates xleap here is logged instead:
    the calendar schedule, the K-taper detector, and the 0.05 mJ delivery floor.
    """
    import pandas as pd

    report: dict = {}
    # The corpus index is TZ-AWARE (datetime64[ns, US/Pacific]) -- the archiver pull carries local
    # wall-clock, which is what the program calendar is written in. A naive Timestamp cannot be
    # compared against it (pandas raises rather than guessing), so localize the boundary to whatever
    # zone the frame actually carries instead of hardcoding one.
    boundary = pd.Timestamp(RESTART_BOUNDARY)
    index_tz = getattr(labeled.index, "tz", None)
    if index_tz is not None:
        boundary = boundary.tz_localize(index_tz)

    # 1. Momentum, split at the restart. The highest-value line: if final-linac energy jumps across
    #    the shutdown, "era/drift" acquires a NAMED PHYSICAL MECHANISM from a PV we already pull,
    #    and it is the row-level test of the machine-swap hypothesis. Predicted in advance: SC
    #    values ~3.5-4.0 GeV before, copper values after.
    if MOMENTUM_PV in labeled.columns:
        mom = pd.to_numeric(labeled[MOMENTUM_PV], errors="coerce")
        pre, post = mom[labeled.index < boundary], mom[labeled.index >= boundary]
        report["momentum"] = {
            side: {
                "n": int(s.notna().sum()),
                "mean": float(s.mean()),
                "median": float(s.median()),
                "p10": float(s.quantile(0.10)),
                "p90": float(s.quantile(0.90)),
            }
            for side, s in (("pre_restart", pre), ("post_restart", post))
        }
        print(f"[label] {MOMENTUM_PV} (GeV) -- the machine-swap row-level test:", flush=True)
        for side, st in report["momentum"].items():
            print(
                f"[label]   {side:<13} n={st['n']:>9,}  median={st['median']:.3f}  "
                f"mean={st['mean']:.3f}  p10-p90 {st['p10']:.3f}-{st['p90']:.3f}",
                flush=True,
            )
    else:
        report["momentum"] = {"error": f"{MOMENTUM_PV} not in the labeled frame"}
        print(f"[label] {MOMENTUM_PV} absent -- cannot run the machine-swap test", flush=True)

    # 2. What actually gates XLEAP. Finding C: the sheets put SXR XLEAP at ~20 uJ typical / 50-100
    #    uJ spikes, but the delivery floor is 0.05 mJ = 50 uJ -- at or ABOVE typical XLEAP. So the
    #    floor may be removing most genuine XLEAP delivery and keeping a bright tail that is not
    #    XLEAP-like. That would not kill the surviving xleap claim, but it would change its
    #    REFERENT: "controls bridge staleness on sparse-delivery shifts", not "on the XLEAP mode".
    if "scheduled_mode" in labeled.columns:
        sched = labeled["scheduled_mode"] == "xleap"
        n_sched = int(sched.sum())
        gates: dict = {"n_scheduled_xleap": n_sched}
        if "delivered" in labeled.columns:
            gates["n_scheduled_and_delivered"] = int((sched & labeled["delivered"]).sum())
        if "xleap_detected" in labeled.columns:
            gates["n_scheduled_and_taper_detected"] = int((sched & labeled["xleap_detected"]).sum())
        final = labeled.get("primary_class")
        if final is not None:
            gates["n_final_xleap"] = int((final == "xleap").sum())
            gates["n_scheduled_demoted_to_sase"] = int((sched & (final == "sase")).sum())
        report["xleap_gating"] = gates
        print("[label] XLEAP gating (schedule -> taper -> delivery floor):", flush=True)
        for k, v in gates.items():
            print(f"[label]   {k:<34} {v:>12,}  ({_pct(v, n_sched)} of scheduled)", flush=True)
    else:
        report["xleap_gating"] = {"error": "scheduled_mode absent"}

    # 3. Does the surviving xleap population look like XLEAP? Published typical ~0.02 mJ.
    from xfel.preprocess.features import target_for

    target = target_for(cells[0].line)
    if target in labeled.columns and "primary_class" in labeled.columns:
        yx = pd.to_numeric(
            labeled.loc[labeled["primary_class"] == "xleap", target], errors="coerce"
        )
        yx = yx.dropna()
        if len(yx):
            stats = {
                "n": int(len(yx)),
                "median_mJ": float(yx.median()),
                "mean_mJ": float(yx.mean()),
                "frac_below_0.05mJ": float((yx < 0.05).mean()),
                "frac_below_0.10mJ": float((yx < 0.10).mean()),
            }
            report["xleap_intensity"] = stats
            print(
                f"[label] xleap intensity: n={stats['n']:,} median={stats['median_mJ']:.4f} mJ "
                f"mean={stats['mean_mJ']:.4f} mJ  (published XLEAP ~0.02 mJ typical, "
                f"0.05-0.10 spikes) -> {_pct(int(stats['frac_below_0.10mJ'] * len(yx)), len(yx))} "
                "below 0.10 mJ",
                flush=True,
            )

    (out_dir / "label_sanity.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def curation_sanity(prepared, out_dir: Path) -> dict:
    """Persist the curation report and check the taper label's own PVs survived it.

    Low-variability curation runs over the UNION of cells, so a PV that only moves during XLEAP
    (~8% of rows) has a near-zero relative IQR and can be dropped silently -- which would undercut
    the mode-conditioning thesis by construction. Previously computed and discarded; now recorded.
    """
    report = dict(prepared.curation_report)
    kept = [c for c in prepared.input_cols if any(h in c for h in TAPER_INPUT_HINTS)]
    dropped = [
        c
        for c in report.get("dropped_low_variability", [])
        if any(h in c for h in TAPER_INPUT_HINTS)
    ]
    report["taper_inputs_kept"] = kept
    report["taper_inputs_dropped"] = dropped
    print(
        f"[curate] {report.get('n_selected', '?')} of {report.get('n_available', '?')} available "
        f"features survived ({len(report.get('dropped_low_variability', []))} low-variability "
        f"dropped); taper-label PVs kept={len(kept)} dropped={len(dropped)}",
        flush=True,
    )
    if dropped:
        print(f"[curate]   ⚠ dropped taper inputs: {dropped}", flush=True)
    (out_dir / "curation_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    ap.add_argument("--out", default="plots/class_vs_cadence")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--arms",
        choices=("d11", "full", "taper"),
        default="d11",
        help=(
            "d11 = the original 2x2 (default, reproduces the D-11 run); full = the job-spec "
            "sections; taper = the 3-arm subset for the taper-relabel validity check"
        ),
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="score against UNCENSORED truth: data.clip_targets=false, no validity cap",
    )
    ap.add_argument("--check", action="store_true", help="resolve imports then exit")
    args = ap.parse_args()

    from xfel.core.cell import Cell
    from xfel.core.config import load_recipe
    from xfel.core.provenance import git_describe
    from xfel.evaluate.census.common import calendar_csv_for
    from xfel.preprocess.features import target_for
    from xfel.preprocess.prepare import prepare_cells
    from xfel.train.loading import load_and_label

    import sklearn.neural_network  # noqa: F401  -- fail here, not 30 minutes in
    import joblib  # noqa: F401

    if args.check:
        for sparse in (False, True):
            arms = build_arms(
                sparse=sparse, full=args.arms == "full", seed=args.seed, mode=args.arms
            )
            label = "sparse (xleap)" if sparse else "dense (sase)"
            print(f"[d11] {label}: {len(arms)} arms -> {[a.name for a in arms]}")
        print("[d11] imports resolve -- safe to sbatch")
        return

    xfel_home = os.environ.get("XFEL_HOME", ".")
    overrides = [
        f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
        # Same target transform as the registered path (scale-only). prepare_cells picks the
        # transform from model.distribution, and boosting/NN fits are NOT scale-invariant.
        "model.distribution=gamma",
        "data.subsample_step=5",
        "data.save_pickle=true",
        f"data.pickle_output_dir={xfel_home}/cache",
    ]
    if args.raw:
        # The whole point of the rerun. No validity cap is set: the cap is made non-load-bearing by
        # reader-side sensitivity instead, so this job does not depend on the unresolved
        # copper-linac question.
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

    # The scaled -> mJ map, dumped rather than re-fitted downstream. Gamma mode is scale-only
    # (offset 0, divisor = the train block's p99), so mJ = z * divisor + offset.
    scaler = data.target_scaler
    tgt_offset = float(scaler.offset[0]) if scaler is not None else 0.0
    tgt_divisor = float(scaler.scale[0]) if scaler is not None else 1.0

    results: dict[str, dict[str, dict[str, float]]] = {}
    arm_meta: dict[str, dict] = {}

    for cell, (train_df, test_df) in data.per_cell_frames.items():
        tr, te = train_df.sort_index(), test_df.sort_index()
        x_tr = tr[input_cols].to_numpy(dtype=np.float64)
        y_tr = tr[target].to_numpy(dtype=np.float64)
        x_te = te[input_cols].to_numpy(dtype=np.float64)
        y_te = te[target].to_numpy(dtype=np.float64)
        ts = np.asarray(te.index.values, dtype="datetime64[ns]").astype("int64")

        sparse = cell.mode in SPARSE_CELLS
        arms = build_arms(sparse=sparse, full=args.arms == "full", seed=args.seed, mode=args.arms)
        print(
            f"[d11] {cell.key}: train {len(tr):,} rows, holdout {len(te):,} rows, "
            f"{len(input_cols)} features, {len(arms)} arms"
            + (" (sparse: window sweep capped so era 0 keeps coverage)" if sparse else ""),
            flush=True,
        )

        results[cell.key] = {}
        for arm in arms:
            if arm.cadence == "rolling" and len(x_te) <= arm.window:
                print(
                    f"[d11]   {arm.name:<24} SKIPPED -- holdout shorter than the window", flush=True
                )
                continue
            pred = (
                fit_once(x_tr, y_tr, x_te, arm.kind, arm.seed)
                if arm.cadence == "once"
                else fit_rolling(
                    x_te,
                    y_te,
                    arm.kind,
                    arm.seed,
                    window=arm.window,
                    refit_every=arm.refit_every,
                    n_jobs=n_jobs,
                )
            )
            results[cell.key][arm.name] = metrics(y_te, pred)
            arm_meta[arm.name] = {
                "kind": arm.kind,
                "cadence": arm.cadence,
                "window": arm.window,
                "refit_every": arm.refit_every,
                "seed": arm.seed,
                "section": arm.section,
            }
            np.savez_compressed(
                out_dir / f"{arm.name}__{cell.key.replace('|', '_')}.npz",
                ts_ns=ts,
                y_true=y_te,
                y_pred=pred,
                arm=arm.name,
                cell=cell.key,
                window=arm.window,
                refit_every=arm.refit_every,
                seed=arm.seed,
                section=arm.section,
                target_offset=tgt_offset,
                target_divisor=tgt_divisor,
                clip_targets=bool(not args.raw),
            )
            m = results[cell.key][arm.name]
            print(
                f"[d11]   {arm.name:<24} R2={m['r2']:+.3f}  RMSE={m['rmse']:.4f}  "
                f"MAE={m['mae']:.4f}  medAE={m['medae']:.4f}  n={m['n']:,}",
                flush=True,
            )

    payload = {
        "code": {"git_describe": git_describe()},
        "window": WINDOW,
        "refit_every": REFIT_EVERY,
        "seed": args.seed,
        "arms_mode": args.arms,
        "clip_targets": bool(not args.raw),
        "target_offset": tgt_offset,
        "target_divisor": tgt_divisor,
        "arm_meta": arm_meta,
        "label_sanity": label_report,
        "curation": {k: v for k, v in curation.items() if k != "drop_reasons"},
        "prepare_notes": list(data.notes),
        "results": results,
    }
    (out_dir / "class_vs_cadence_result.json").write_text(
        json.dumps(payload, indent=2, default=str)
    )

    if args.arms == "d11":
        print("\n=== 2x2: does CLASS or CADENCE carry the result? (R^2, prepared-target units) ===")
        for cell_key, r in results.items():
            print(f"  {cell_key}")
            print(f"    {'':<8}{'fit once':>12}{'rolling refit':>16}")
            for kind in ("gbt", "mlp"):
                print(
                    f"    {kind:<8}{r[f'{kind}_once']['r2']:>12.3f}"
                    f"{r[f'{kind}_rolling']['r2']:>16.3f}"
                )
            d_cad = r["gbt_rolling"]["r2"] - r["gbt_once"]["r2"]
            d_cls = r["gbt_rolling"]["r2"] - r["mlp_rolling"]["r2"]
            print(f"    cadence effect (gbt rolling - once)   = {d_cad:+.3f}")
            print(f"    class   effect (gbt - mlp, rolling)   = {d_cls:+.3f}")
    else:
        print(
            f"\n=== {sum(len(v) for v in results.values())} arms dumped to {out_dir} ===\n"
            "Read with: .venv/bin/python scripts/readers/plot_class_vs_cadence.py "
            f"--dir {out_dir} --raw\n"
            "Era split, cap sensitivity, matched-freshness baselines and significance are all\n"
            "reader-side and free -- no refits needed."
        )


if __name__ == "__main__":
    main()
