"""The four standard regression diagnostics, on one page, from a measurement dump.

WHAT THIS ADDS OVER THE OTHER READERS. ``plot_agreement`` answers "does prediction track truth"
and ``plot_epoch_sweep`` answers "is it better than a baseline". Neither answers *how* the model
is wrong, and on this corpus that turned out to be the interesting question: the sase run is not
noisy-but-centred, it overshoots for four days and then goes inert. These are the panels that make
that legible, and they are the standard ones a reviewer will expect to see.

    (a) residuals vs predicted    bias and heteroscedasticity. A healthy model is a
                                  structureless band on zero; slope or a fan is a finding.
    (b) residual distribution     is the error centred, and how heavy are the tails?
    (c) rolling error over time   WHEN does it fail, and do the matched baselines fail there
                                  too? A model that only loses during one regime is a
                                  different problem from one that loses everywhere.
    (d) calibration by decile     binned mean prediction vs binned mean truth. Catches the
                                  "predicts the global mean regardless of input" failure that
                                  a parity scatter can hide under overplotting.

⚠ THE BASELINES IN PANEL (c) ARE MATCHED-FRESHNESS, not decoration. ``blocked_level`` is the mean
of the same labels a rolling refit would have consumed, so beating it is skill and beating a
staler reference is not. ``persistence`` is the last observed label carried forward, which on a
1 Hz autocorrelated target is a genuinely strong reference rather than a straw man. Every arm is
scored on the COMMON mask so the comparison is over one population.

⚠ UNITS. Everything here is in the target's own units, taken from ``provenance.target_pv``. The
residual dump is written post-inverse-transform, so it is physical regardless of target scaling.

Usage:  .venv/bin/python scripts/readers/plot_diagnostics.py --dir measurements/epoch_sweep/<tag>
        --out PATH       figure path (default <dir>/diagnostics.png)
        --window N       rolling window in rows for panel (c) (default 2000)
        --max-points N   thin the scatter in panel (a) (default 8000)
        --no-figure      print the tables only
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
    common_mask,
    metric_set,
    persistence,
)

#: Matched-freshness reference schedule, same as the epoch-sweep reader uses.
REF_WINDOW, REF_REFIT = 500, 200
#: Quantile bins for the calibration panel. Deciles are the convention and 10 bins stay legible.
N_BINS = 10


def _read_frame(path: Path):
    import pandas as pd

    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_residuals(root: Path) -> tuple[Any, dict[str, Any]]:
    """``(frame_sorted_by_time, provenance)`` from the dump's residual table."""
    import pandas as pd

    stage = root / "train" if (root / "train").is_dir() else root
    manifest = json.loads((stage / "manifest.json").read_text())
    prov = json.loads((stage / "scalars.json").read_text()).get("provenance", {})

    frame = None
    for art in manifest["artifacts"]:
        if art.get("kind") != "table" or "residual" not in str(art.get("name", "")):
            continue
        path = Path(art["path"])
        if not path.is_absolute():
            path = stage / path
        if not path.exists():  # dump written elsewhere (the cluster) -- resolve by name
            hits = sorted((stage / "tables").glob(f"{art['name']}.*"))
            if not hits:
                continue
            path = hits[0]
        frame = _read_frame(path)
        break
    if frame is None:
        raise SystemExit(f"no residual table under {root} -- was --measure passed?")

    if "timestamp" in frame.columns:
        frame = frame.set_index("timestamp")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True)).as_unit("ns")
    return frame.sort_index(), prov


def _columns(frame) -> tuple[str, str]:
    """Physical columns win when a dump carries both unit systems (the arm-B shape)."""
    for t, p in (("y_true_mJ", "y_pred_mJ"), ("y_true", "y_pred")):
        if t in frame.columns and p in frame.columns:
            return t, p
    raise KeyError(f"no truth/prediction pair in {list(frame.columns)}")


def arms(y: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    """Model plus the matched-freshness references, all on the common mask.

    ``blocked_level`` needs ``REF_WINDOW`` rows of cold start, so on a block shorter than that
    every row is NaN and the common mask empties. Rather than produce an empty figure, drop the
    baselines and return the model alone -- the caller reports that it did so. The residual and
    calibration panels do not need a baseline; only the error-over-time panel does.
    """
    out = {"model": pred}
    if len(y) > REF_WINDOW + REF_REFIT:
        out["persistence"] = persistence(y)
        out[f"blocked_level(w={REF_WINDOW},r={REF_REFIT})"] = blocked_level(
            y, window=REF_WINDOW, refit_every=REF_REFIT
        )
    return out


def effective_window(n_rows: int, requested: int) -> int:
    """The rolling window actually usable on ``n_rows``.

    A window wider than the block yields an all-NaN curve and an empty panel. Shrink to at most a
    fifth of the block so there are always several independent windows to compare, and never below
    10 rows, where an RMSE is noise. The caller prints the effective value: a curve drawn at a
    different window than the one asked for must say so.
    """
    return max(10, min(requested, max(10, n_rows // 5)))


def rolling_rmse(y: np.ndarray, pred: np.ndarray, window: int) -> np.ndarray:
    """Trailing RMSE over ``window`` rows. NaN until the window fills, so early rows are not
    scored on a partial population and made to look artificially good."""
    import pandas as pd

    sq = pd.Series((pred - y) ** 2)
    return np.sqrt(sq.rolling(window, min_periods=window).mean().to_numpy())


def print_diagnostics(frame, prov: dict[str, Any], *, window: int) -> dict[str, Any]:
    """Raw numbers first. Every panel below is a function of what this prints."""
    true_col, pred_col = _columns(frame)
    y = frame[true_col].to_numpy(float)
    pred = frame[pred_col].to_numpy(float)
    ref = arms(y, pred)
    mask = common_mask(*ref.values())
    unit = "mJ" if "milliJoule" in str(prov.get("target_pv", "")) else "target units"

    print("=" * 78)
    print("DIAGNOSTICS   how the model is wrong, not just how much")
    print("=" * 78)
    print(f"  cell        : {prov.get('cell', prov.get('cells', 'single-cell'))}")
    print(f"  target      : {prov.get('target_pv', 'unknown')}  [{unit}]")
    print(f"  rows        : {len(y):,}   common mask {int(mask.sum()):,}")
    span_h = (frame.index[-1] - frame.index[0]).total_seconds() / 3600.0
    print(f"  span        : {span_h:,.1f} h   ({span_h / 24:,.1f} d)")

    resid = pred[mask] - y[mask]
    print("\n  RESIDUAL DISTRIBUTION  (prediction minus truth)")
    print(f"    mean      : {resid.mean():+.5f} {unit}   <- a non-zero mean is systematic bias")
    print(f"    median    : {np.median(resid):+.5f} {unit}")
    print(f"    std       : {resid.std():.5f} {unit}")
    for q in (1, 5, 25, 75, 95, 99):
        print(f"    p{q:<8}: {np.percentile(resid, q):+.5f} {unit}")
    over = float(np.mean(resid > 0))
    print(f"    over-predicts on {over:.1%} of rows")

    window = effective_window(int(mask.sum()), window)
    print(f"\n  ROLLING RMSE  (trailing {window:,} rows), {unit}")
    print(f"    {'arm':<34} {'best':>9} {'median':>9} {'worst':>9}")
    curves: dict[str, np.ndarray] = {}
    for name, p in ref.items():
        r = rolling_rmse(y[mask], p[mask], window)
        curves[name] = r
        fin = r[np.isfinite(r)]
        if fin.size == 0:  # window still wider than the block: report, do not crash
            print(f"    {name:<34} {'--':>9} {'--':>9} {'--':>9}")
            continue
        print(f"    {name:<34} {fin.min():>9.5f} {np.median(fin):>9.5f} {fin.max():>9.5f}")

    if "persistence" in curves and np.isfinite(curves["model"]).any():
        beat = float(np.mean(curves["model"] < curves["persistence"]))
        print(f"\n    the model beats persistence on {beat:.1%} of windows")
    else:
        print(f"\n    ⚠ fewer than {REF_WINDOW + REF_REFIT:,} rows: no matched-freshness")
        print("    baseline is computable, so panel (c) shows the model alone.")

    print(f"\n  CALIBRATION BY TRUTH DECILE, {unit}")
    edges = np.quantile(y[mask], np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-12
    idx = np.clip(np.digitize(y[mask], edges) - 1, 0, N_BINS - 1)
    print(f"    {'bin':>4} {'n':>9} {'mean truth':>12} {'mean pred':>12} {'bias':>10}")
    bins: list[tuple[float, float, int]] = []
    for b in range(N_BINS):
        sel = idx == b
        if not sel.any():
            continue
        mt, mp = float(y[mask][sel].mean()), float(pred[mask][sel].mean())
        bins.append((mt, mp, int(sel.sum())))
        print(f"    {b:>4} {int(sel.sum()):>9,} {mt:>12.5f} {mp:>12.5f} {mp - mt:>+10.5f}")

    if bins:
        spread_t = bins[-1][0] - bins[0][0]
        spread_p = bins[-1][1] - bins[0][1]
        print(f"\n    truth spans {spread_t:.5f} {unit} across the deciles;")
        print(f"    the prediction spans {spread_p:.5f} {unit} ({spread_p / spread_t:.1%} of it).")
        if abs(spread_p) < 0.35 * abs(spread_t):
            print("    READING: the prediction barely moves with the truth. That is the")
            print("    'predict something near the mean regardless of input' failure, and a")
            print("    parity scatter hides it under overplotting.")

    m = metric_set(y[mask], pred[mask])
    print(
        f"\n  overall: R2 {m['r2']:.4f}   RMSE {m['rmse']:.5f}   MAE {m['mae']:.5f}   n {m['n']:,}"
    )
    return {"mask": mask, "curves": curves, "bins": bins, "unit": unit, "resid": resid}


def figure(frame, prov: dict[str, Any], out: Path, *, window: int, max_points: int) -> Path:
    """Four panels, 2x2. Deliberately one file: these are read together or not at all."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    true_col, pred_col = _columns(frame)
    y = frame[true_col].to_numpy(float)
    pred = frame[pred_col].to_numpy(float)
    ref = arms(y, pred)
    mask = common_mask(*ref.values())
    unit = "mJ" if "milliJoule" in str(prov.get("target_pv", "")) else "target"
    ts = frame.index[mask]
    yt, yp = y[mask], pred[mask]
    resid = yp - yt

    window = effective_window(int(mask.sum()), window)
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    cell = prov.get("cell", prov.get("cells", ""))
    fig.suptitle(
        f"Regression diagnostics{f'  --  {cell}' if cell else ''}   (n={len(yt):,})",
        fontsize=14,
        fontweight="bold",
    )

    # (a) residuals vs predicted -------------------------------------------------------------
    step = max(1, len(yt) // max_points)
    a = ax[0][0]
    a.scatter(yp[::step], resid[::step], s=3, alpha=0.25, color="#c1442a", linewidths=0)
    a.axhline(0.0, color="#1a1a1a", lw=1.2)
    edges = np.quantile(yp, np.linspace(0, 1, 21))
    mids, meds = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        sel = (yp >= lo) & (yp < hi)
        if sel.sum() > 20:
            mids.append(0.5 * (lo + hi))
            meds.append(float(np.median(resid[sel])))
    a.plot(mids, meds, color="#1a1a1a", lw=1.8, label="binned median")
    a.set_xlabel(f"prediction ({unit})")
    a.set_ylabel(f"residual = prediction - truth ({unit})")
    a.set_title("(a) residuals vs predicted", fontsize=11, loc="left")
    a.legend(fontsize=9)
    a.grid(alpha=0.15)

    # (b) residual distribution --------------------------------------------------------------
    # A near-constant residual array leaves no room for 120 finite-sized bins and numpy raises,
    # which would take down the whole figure rather than just this panel. Fall back to one bin.
    b = ax[0][1]
    lo, hi = float(np.min(resid)), float(np.max(resid))
    nbins = 120 if (hi - lo) > max(abs(hi), 1e-12) * 1e-9 else 1
    b.hist(resid, bins=nbins, color="#2a5d8f", alpha=0.85)
    b.axvline(0.0, color="#1a1a1a", lw=1.2, label="zero")
    b.axvline(
        float(resid.mean()), color="#c1442a", lw=1.5, ls="--", label=f"mean {resid.mean():+.4f}"
    )
    b.set_xlabel(f"residual ({unit})")
    b.set_ylabel("rows")
    b.set_title("(b) residual distribution", fontsize=11, loc="left")
    b.legend(fontsize=9)
    b.grid(alpha=0.15)

    # (c) rolling error over time, against matched baselines ---------------------------------
    c = ax[1][0]
    styles = {"model": ("#c1442a", 1.8), "persistence": ("#2a5d8f", 1.2)}
    for name, p in ref.items():
        colour, lw = styles.get(name, ("#7a7a7a", 1.2))
        c.plot(ts, rolling_rmse(yt, p[mask], window), color=colour, lw=lw, label=name)
    c.set_ylabel(f"trailing RMSE ({unit})")
    c.set_title(f"(c) rolling error, window {window:,} rows", fontsize=11, loc="left")
    c.legend(fontsize=8.5)
    c.grid(alpha=0.15)
    for lab in c.get_xticklabels():
        lab.set_rotation(20)
        lab.set_ha("right")

    # (d) calibration by truth decile --------------------------------------------------------
    d = ax[1][1]
    q = np.quantile(yt, np.linspace(0, 1, N_BINS + 1))
    q[-1] += 1e-12
    idx = np.clip(np.digitize(yt, q) - 1, 0, N_BINS - 1)
    mt = np.array([yt[idx == i].mean() for i in range(N_BINS) if (idx == i).any()])
    mp = np.array([yp[idx == i].mean() for i in range(N_BINS) if (idx == i).any()])
    lim = [float(min(mt.min(), mp.min())), float(max(mt.max(), mp.max()))]
    d.plot(lim, lim, ls="--", color="#1a1a1a", lw=1.2, label="perfect calibration")
    d.plot(mt, mp, "o-", color="#c1442a", lw=1.8, ms=6, label="binned mean")
    d.set_xlabel(f"mean truth in decile ({unit})")
    d.set_ylabel(f"mean prediction ({unit})")
    d.set_title("(d) calibration by truth decile", fontsize=11, loc="left")
    d.legend(fontsize=9)
    d.grid(alpha=0.15)

    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figure] wrote {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="measurement dump root (contains train/)")
    ap.add_argument("--out", default=None, help="figure path (default <dir>/diagnostics.png)")
    ap.add_argument(
        "--window", type=int, default=2000, help="rolling window in rows (default 2000)"
    )
    ap.add_argument("--max-points", type=int, default=8000, help="thin panel (a) (default 8000)")
    ap.add_argument("--no-figure", action="store_true", help="print the tables only")
    args = ap.parse_args(argv)

    root = Path(args.dir)
    frame, prov = load_residuals(root)
    print_diagnostics(frame, prov, window=args.window)
    if not args.no_figure:
        figure(
            frame,
            prov,
            Path(args.out) if args.out else root / "diagnostics.png",
            window=args.window,
            max_points=args.max_points,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
