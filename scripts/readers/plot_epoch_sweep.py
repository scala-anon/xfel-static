"""Read out an epoch sweep: the learning curve, the baselines, and the significance.

WHAT THIS READS. A measurement dump written by ``xfel train --measure DIR`` (see
:mod:`xfel.measure`)::

    <dir>/train/scalars.json                 aggregates + full provenance
    <dir>/train/manifest.json                every artifact, its kind and its format
    <dir>/train/series/train_loss.*          one row per epoch, all of them
    <dir>/train/series/holdout_{epoch,rmse,mae,r2,...}.*   the mid-run curve
    <dir>/train/tables/holdout_residuals.*   every held-out row, with timestamps

Everything below is a function of ``(timestamp, y_true, y_pred)`` plus the curve, so the era
split, the cap sensitivity, the baselines and the significance are FREE and rerunnable without the
cluster. That is the whole reason the residuals are dumped per row rather than summarised.

THREE RULES IT ENFORCES IN CODE, not in prose:

1. **Common mask.** Baselines cold-start at different rows (a w=500 rolling mean leaves 500 rows
   NaN, persistence leaves row 0). Scoring each on its own coverage compares them on different
   populations, and the early holdout is the harder, uncensored era -- so the difference is not
   neutral. Everything is intersected first.
2. **Matched freshness.** The yardstick is ``blocked_level`` -- the mean of the same labels a
   rolling refit would have consumed. Beating a STALE baseline is not skill. Fixed-window rolling
   means are printed as context, never as the reference.
3. **A window is not a time.** Every window is reported in wall-clock minutes as well as rows.
   500 rows is ~46 min on sase and a median of 123 min on xleap.

⚠ WHICH BLOCK THE CURVE SCORED decides how this reads, and it is printed first. With
``data.val_fraction > 0`` the curve is VALIDATION and choosing an epoch from it is legitimate.
Without it the curve is TEST, and any epoch chosen from it is selection on the reported block --
the reader says so loudly rather than letting the table imply otherwise.

Usage:  .venv/bin/python scripts/readers/plot_epoch_sweep.py --dir measurements/epoch_sweep/<tag>
        add --no-figure to print the tables only (what the test drives)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from xfel.evaluate.freshness import (  # noqa: E402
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

#: The epoch budgets the sweep was designed to answer. Read off the curve, not re-run.
BUDGETS = (1000, 5000, 10000)
#: Block sizes for the moving-block bootstrap. A claim must clear ZERO at EVERY size.
BLOCKS = (200, 500, 1000)
#: Fewest eval points that can support a convergence verdict. Below this the reader WITHHOLDS a
#: reading rather than guessing from noise -- see the guards in ``print_learning_curve``.
MIN_EVAL_POINTS = 8
#: Matched-freshness reference: same schedule the cadence probes use.
REF_WINDOW, REF_REFIT = 500, 200
#: Context-only rolling means (NOT the reference -- they are fresher or staler than any refit).
CONTEXT_WINDOWS = (200, 500)
#: Cap-sensitivity grid in mJ. 0.859267 is the old prep fence, kept so the historical censoring is
#: reproducible from raw dumps. The conclusion must be invariant across this grid.
CAPS: tuple[float | None, ...] = (None, 0.859267, 4.3, 10.0, 20.0)


# --- loading ---------------------------------------------------------------------------------
def _read_frame(path: Path):
    import pandas as pd

    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_dump(root: Path) -> dict[str, Any]:
    """Load a ``train`` stage dump. Honours whichever format the recorder actually used."""
    stage = root / "train" if (root / "train").is_dir() else root
    manifest = json.loads((stage / "manifest.json").read_text())
    scalars = json.loads((stage / "scalars.json").read_text())

    series: dict[str, np.ndarray] = {}
    tables: dict[str, Any] = {}
    for art in manifest["artifacts"]:
        # The manifest also carries the scalars entry, which has a path but NO name -- reading it
        # here would be pointless (scalars.json is already loaded above) and the by-name fallback
        # below would raise KeyError on it. Filter by kind BEFORE touching any other field.
        kind = art.get("kind")
        if kind not in ("series", "table"):
            continue
        name = art.get("name")
        if name is None:  # malformed entry; the artifact cannot be addressed either way
            continue
        path = Path(art["path"])
        if not path.is_absolute():
            path = stage / path
        # A dump written on the cluster records ABSOLUTE cluster paths. After an rsync to a
        # laptop those paths do not exist, so every artifact takes this branch -- it is the
        # normal case for any dump read anywhere other than where it was written, not an edge.
        if not path.exists():
            hits = sorted((stage / ("series" if kind == "series" else "tables")).glob(f"{name}.*"))
            if not hits:
                continue
            path = hits[0]
        if kind == "series":
            series[name] = _read_frame(path)[name].to_numpy()
        else:
            tables[name] = _read_frame(path)
    return {
        "scalars": scalars["scalars"],
        "provenance": scalars["provenance"],
        "notes": scalars.get("notes", []),
        "series": series,
        "tables": tables,
        "parquet": manifest.get("parquet_available"),
    }


def _residuals(dump: dict[str, Any]):
    """``(ts_ns, y_true, y_pred)`` from the residual table, sorted in time."""
    import pandas as pd

    table = dump["tables"]["holdout_residuals"]
    if "timestamp" in table.columns:
        table = table.set_index("timestamp")
    # ⚠ .as_unit("ns") is load-bearing. pandas 3 keeps a DatetimeIndex at whatever resolution it
    # was built or round-tripped at -- microseconds, here -- and ``astype("int64")`` then yields
    # MICROseconds. Everything in xfel.evaluate.freshness (era gaps in days, window spans in
    # minutes) assumes nanoseconds, so without this the era splitter sees a 1970 timeline spanning
    # hours and silently reports ONE era. Caught by the reader's own test, not on real data.
    # .astype, not .view(): on pandas 3 a DatetimeIndex view returns a bare ndarray.
    idx = pd.DatetimeIndex(pd.to_datetime(table.index, utc=True, errors="coerce")).as_unit("ns")
    ts = np.asarray(idx.astype("int64"))
    order = np.argsort(ts)
    return (
        ts[order],
        table["y_true"].to_numpy(float)[order],
        table["y_pred"].to_numpy(float)[order],
    )


# --- sections --------------------------------------------------------------------------------
def print_identity(dump: dict[str, Any]) -> None:
    p, s = dump["provenance"], dump["scalars"]
    print("=" * 78)
    print("RUN IDENTITY")
    print("=" * 78)
    print(f"  cell           : {p.get('cell')}   target {p.get('target_pv')}  [{p.get('units')}]")
    print(f"  code           : {p.get('git_describe')}")
    print(
        f"  epochs         : {p.get('recipe_epochs')}   lr {p.get('learning_rate')}   "
        f"batch {p.get('batch_size')}   wd {p.get('weight_decay')}"
    )
    print(
        f"  net            : trunk {p.get('trunk_dims')}  head {p.get('head_dims')}  "
        f"dropout {p.get('dropout')}   dist={p.get('distribution')}"
    )
    print(
        f"  split          : test_fraction {p.get('test_fraction')}  "
        f"val_fraction {p.get('val_fraction')}  embargo {p.get('split_embargo')}"
    )
    print(
        f"  rows           : train {s.get('n_train'):,}  val {p.get('n_val') or 0:,}  "
        f"test {s.get('n_test'):,}   inputs {s.get('input_dim')}"
    )
    print(
        f"  leakage knobs  : selection_on_train={p.get('fit_selection_on_train')}  "
        f"fences_on_train={p.get('fit_fences_on_train')}  "
        f"cell_safe={p.get('cell_safe_fit_block')}"
    )
    imp = (p.get("impute_report") or {}).get("n_imputed", 0)
    print(f"  imputed cells  : {imp:,}   (filled to the train mean; a repair, not a measurement)")
    # ⚠ Cost lives in SCALARS, not provenance. Reading it from the wrong dict silently printed
    # nothing at all -- and this is the one number a timing probe exists to produce.
    if s.get("resumed_from_checkpoint"):
        print("  cost           : NOT MEASURED -- this run RESUMED, so elapsed covers only the")
        print("                   epochs it actually ran. Delete the checkpoint and re-probe.")
    elif s.get("seconds_per_epoch"):
        print(
            f"  cost           : {s['seconds_per_epoch']:.3g} s/epoch"
            f"   -> 1k={s['seconds_per_epoch'] * 1000 / 3600:.1f}h"
            f"  5k={s['seconds_per_epoch'] * 5000 / 3600:.1f}h"
            f"  10k={s['seconds_per_epoch'] * 10000 / 3600:.1f}h"
        )


def print_selection_discipline(dump: dict[str, Any]) -> str:
    """Print -- FIRST -- which block the curve scored. Returns the split name."""
    p = dump["provenance"]
    split = p.get("eval_split", "test")
    print()
    print("=" * 78)
    print("SELECTION DISCIPLINE")
    print("=" * 78)
    print(f"  epoch curve scored : {split.upper()}")
    print(f"  weights reported   : {p.get('weights_reported')}   best_epoch={p.get('best_epoch')}")
    if split == "validation":
        print("  -> An epoch chosen from this curve is chosen on VALIDATION. The test number")
        print("     below is scored once, at those weights. This is the reportable configuration.")
    else:
        print("  ⚠⚠ NO VALIDATION BLOCK (data.val_fraction=0). The curve is on TEST.")
        print("     This is a DIAGNOSTIC ONLY. Choosing an epoch count from it is selection on")
        print("     the block being reported, and the test number would be optimistically biased.")
        print("     Re-run with data.val_fraction>0 before quoting a number from this.")
    return split


def print_learning_curve(dump: dict[str, Any], split: str) -> dict[str, Any]:
    """The core table: train loss and eval error against epoch, read at the sweep's budgets."""
    series = dump["series"]
    loss = np.asarray(series.get("train_loss", []), float)
    ep = np.asarray(series.get("holdout_epoch", []), float)
    rmse = np.asarray(series.get("holdout_rmse", []), float)

    print()
    print("=" * 78)
    print(f"LEARNING CURVE   (train loss = scaled MSE;  {split} RMSE = mJ)")
    print("=" * 78)
    if not len(loss):
        print("  no train_loss series in the dump -- was --measure passed?")
        return {}
    print(f"  epochs recorded  : {len(loss)}")
    print(
        f"  train loss       : first {loss[0]:.6g}   last {loss[-1]:.6g}   "
        f"min {np.nanmin(loss):.6g} @ epoch {int(np.nanargmin(loss)) + 1}"
    )

    out: dict[str, Any] = {"n_epochs": len(loss)}
    if not len(ep):
        print(f"  no {split} curve -- was --eval-every passed?")
        return out

    best_i = int(np.nanargmin(rmse))
    print(f"  {split} RMSE best : {rmse[best_i]:.6g} mJ @ epoch {int(ep[best_i])}")
    print()
    print(f"  {'epoch':>8} {'train loss':>14} {f'{split} RMSE':>16} {'vs best':>10}")
    for budget in BUDGETS:
        if budget > len(loss):
            print(f"  {budget:>8} {'--':>14} {'--':>16} {'(not reached)':>10}")
            continue
        j = int(np.argmin(np.abs(ep - budget)))
        gap = rmse[j] / rmse[best_i] - 1.0
        print(f"  {int(ep[j]):>8} {loss[budget - 1]:>14.6g} {rmse[j]:>16.6g} {gap:>+9.2%}")
    out.update(best_epoch=int(ep[best_i]), best_rmse=float(rmse[best_i]))

    # The verdict the sweep exists to produce, stated mechanically -- but ONLY when the curve can
    # actually support one.
    #
    # ⚠ TWO GUARDS, both learned from the 20-epoch probe on 2026-08-18. That run had 4 eval
    # points and a training loss still falling steeply (0.0599 -> 0.00351, minimum at the LAST
    # epoch), and an earlier version of this function announced "CONVERGED; more epochs buy
    # nothing" -- the exact opposite of the truth, off four noisy points. A confidently wrong
    # reading is worse than none, because it is the line a busy reader takes away.
    print()
    still_falling = bool(len(loss) > 2 and int(np.nanargmin(loss)) >= len(loss) - 2)
    if len(rmse) < MIN_EVAL_POINTS:
        print(f"  READING: WITHHELD -- only {len(rmse)} eval point(s). Need >= {MIN_EVAL_POINTS}")
        print("           to tell a trend from noise. Lower --eval-every or raise the budget.")
        out["reading"] = "withheld:too-few-points"
        return out
    if still_falling:
        print("  READING: TRAIN LOSS IS STILL FALLING at the end of the budget -> UNDERFIT.")
        print(f"           The {split} curve may look flat, but the fit has not finished moving;")
        print("           any 'converged' call here would be an artefact of a short run.")
        out["reading"] = "underfit:train-loss-still-falling"
        return out

    tail = rmse[max(len(rmse) // 2, 1) :]
    still_improving = bool(np.nanargmin(rmse) >= len(rmse) - 2)
    turned_up = bool(len(tail) > 2 and rmse[-1] > np.nanmin(rmse) * 1.02)
    if still_improving:
        print(f"  READING: {split} error still improving at the end -> UNDERFIT, train longer.")
        out["reading"] = "underfit"
    elif turned_up:
        print(
            f"  READING: {split} error bottomed at epoch {int(ep[best_i])} and rose "
            f"{rmse[-1] / rmse[best_i] - 1:.1%} by the end -> OVERFITTING past that point."
        )
        out["reading"] = "overfitting"
    else:
        print(
            f"  READING: flat after epoch {int(ep[best_i])} -> CONVERGED; more epochs buy nothing."
        )
        out["reading"] = "converged"
    out.update(still_improving=still_improving, turned_up=turned_up)
    return out


def print_baselines(ts: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    """Model against the references it must beat, all on ONE common mask."""
    refs = {
        "model": pred,
        f"blocked_level(w={REF_WINDOW},r={REF_REFIT})": blocked_level(
            y, window=REF_WINDOW, refit_every=REF_REFIT
        ),
        "persistence": persistence(y),
        "train_mean": np.full_like(y, float(np.nanmean(y))),
    }
    for w in CONTEXT_WINDOWS:
        refs[f"rolling_mean(w={w})"] = rolling_mean(y, w)

    mask = common_mask(*refs.values())
    print()
    print("=" * 78)
    print(f"BASELINES   n={int(mask.sum()):,} rows common to every arm (of {len(y):,})")
    print("=" * 78)
    print("  The reference is blocked_level -- the mean of the SAME labels a rolling refit would")
    print("  have consumed. Beating a staler baseline is not skill. Rolling means are context.")
    print()
    print(f"  {'arm':<34} {'R2':>9} {'RMSE':>10} {'MAE':>10} {'medAE':>10}")
    rows: dict[str, dict[str, float]] = {}
    for name, p in refs.items():
        m = metric_set(y[mask], np.asarray(p, float)[mask])
        rows[name] = m
        print(
            f"  {name:<34} {m['r2']:>9.4f} {m['rmse']:>10.4g} {m['mae']:>10.4g} {m['medae']:>10.4g}"
        )

    print()
    print("  window spans (a window is not a time):")
    for w in dict.fromkeys((REF_WINDOW, *CONTEXT_WINDOWS)):
        s = window_span_minutes(ts, w)
        print(
            f"    w={w:<6} median {s['median_min']:.1f} min   p90 {s['p90_min']:.1f} min   "
            f"max {s['max_min']:.1f} min"
        )
    return {"mask": mask, "refs": refs, "metrics": rows}


def print_significance(y: np.ndarray, pred: np.ndarray, refs: dict[str, np.ndarray]) -> None:
    """Moving-block bootstrap against the matched-freshness reference, at every block size."""
    ref_name = f"blocked_level(w={REF_WINDOW},r={REF_REFIT})"
    ref = refs[ref_name]
    print()
    print("=" * 78)
    print(f"SIGNIFICANCE   delta R2 = model - {ref_name}")
    print("=" * 78)
    print("  Moving-block bootstrap: 1 Hz rows are autocorrelated and an iid bootstrap would")
    print("  report a CI several times too narrow. The claim must clear zero at EVERY block size.")
    print()
    print(f"  {'block':>7} {'delta R2':>11} {'95% CI':>26} {'P(delta<=0)':>13} {'n':>9}")
    clears = []
    for block in BLOCKS:
        r = bootstrap_delta_r2(y, pred, ref, block=block, n_boot=1000, seed=0)
        ci = f"[{r['lo']:+.4f}, {r['hi']:+.4f}]"
        clears.append(bool(np.isfinite(r["lo"]) and r["lo"] > 0))
        print(f"  {block:>7} {r['delta']:>+11.4f} {ci:>26} {r['p_le_zero']:>13.3f} {r['n']:>9,}")
    print()
    print(
        "  VERDICT: "
        + (
            "clearly beats the matched-freshness reference (CI excludes 0 at every block)"
            if all(clears)
            else "does NOT clear zero at every block size -- not a clean win"
        )
    )


def print_era_split(ts: np.ndarray, y: np.ndarray, pred: np.ndarray) -> None:
    """Era 0 is the only uncensored slice, so it is reported separately, never pooled away."""
    eras = era_labels(ts)
    print()
    print("=" * 78)
    print("ERA SPLIT")
    print("=" * 78)
    print(format_era_windows(ts))
    print()
    print(f"  {'slice':<14} {'n':>10} {'R2':>9} {'RMSE':>10} {'MAE':>10}")
    for era in sorted(set(eras.tolist())):
        sel = eras == era
        if sel.sum() < 2:
            continue
        m = metric_set(y[sel], pred[sel])
        label = "era 0" if era == 0 else f"era {era}"
        print(f"  {label:<14} {m['n']:>10,} {m['r2']:>9.4f} {m['rmse']:>10.4g} {m['mae']:>10.4g}")


def print_cap_sensitivity(y: np.ndarray, pred: np.ndarray) -> None:
    """The conclusion must be invariant across the cap grid; if it is not, THAT is the finding."""
    print()
    print("=" * 78)
    print("CAP SENSITIVITY   (post-hoc only -- never a prep decision)")
    print("=" * 78)
    print(f"  {'cap (mJ)':<12} {'n':>10} {'R2':>9} {'RMSE':>10} {'MAE':>10}")
    for cap in CAPS:
        yc, pc = cap_arrays(y, pred, cap)
        m = metric_set(yc, pc)
        label = "none" if cap is None else f"{cap:g}"
        note = "  <- the old prep fence" if cap == 0.859267 else ""
        print(
            f"  {label:<12} {m['n']:>10,} {m['r2']:>9.4f} {m['rmse']:>10.4g} "
            f"{m['mae']:>10.4g}{note}"
        )


def figure(dump: dict[str, Any], out: Path, split: str) -> None:
    """Two panels: the learning curve, and model-vs-references on the holdout."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = dump["series"]
    loss = np.asarray(series.get("train_loss", []), float)
    ep = np.asarray(series.get("holdout_epoch", []), float)
    rmse = np.asarray(series.get("holdout_rmse", []), float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(np.arange(1, len(loss) + 1), loss, lw=1.0, color="#1a1a1a", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss (scaled MSE)")
    ax1.set_yscale("log")
    if len(ep):
        ax1b = ax1.twinx()
        ax1b.plot(ep, rmse, lw=1.4, color="#c1442a", label=f"{split} RMSE")
        ax1b.set_ylabel(f"{split} RMSE (mJ)", color="#c1442a")
        best_i = int(np.nanargmin(rmse))
        ax1b.axvline(ep[best_i], ls="--", lw=1.0, color="#c1442a", alpha=0.6)
        ax1b.annotate(
            f"best epoch {int(ep[best_i])}\n{rmse[best_i]:.4g} mJ",
            xy=(ep[best_i], rmse[best_i]),
            xytext=(6, 12),
            textcoords="offset points",
            fontsize=8,
            color="#c1442a",
        )
    ax1.set_title(f"learning curve ({len(loss)} epochs)", fontsize=10)

    ts, y, pred = _residuals(dump)
    refs = {
        "model": pred,
        "blocked level": blocked_level(y, window=REF_WINDOW, refit_every=REF_REFIT),
        "persistence": persistence(y),
    }
    mask = common_mask(*refs.values())
    names = list(refs)
    vals = [metric_set(y[mask], np.asarray(refs[n], float)[mask])["rmse"] for n in names]
    ax2.barh(names, vals, color=["#1a1a1a", "#7a7a7a", "#b8b8b8"])
    ax2.set_xlabel("holdout RMSE (mJ)  -- lower is better")
    ax2.set_title(f"model vs matched-freshness references (n={int(mask.sum()):,})", fontsize=10)
    for i, v in enumerate(vals):
        ax2.text(v, i, f"  {v:.4g}", va="center", fontsize=8)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\n[figure] wrote {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="measurement dump root (contains train/)")
    ap.add_argument("--no-figure", action="store_true", help="tables only")
    ap.add_argument("--out", default=None, help="figure path (default <dir>/epoch_sweep.pdf)")
    args = ap.parse_args(argv)

    root = Path(args.dir)
    dump = load_dump(root)

    print_identity(dump)
    split = print_selection_discipline(dump)
    print_learning_curve(dump, split)

    if "holdout_residuals" in dump["tables"]:
        ts, y, pred = _residuals(dump)
        base = print_baselines(ts, y, pred)
        print_significance(y, pred, base["refs"])
        print_era_split(ts, y, pred)
        print_cap_sensitivity(y, pred)
    else:
        print("\n(no residual table in the dump -- baselines and significance skipped)")

    if not args.no_figure:
        out = Path(args.out) if args.out else root / "epoch_sweep.pdf"
        figure(dump, out, split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
