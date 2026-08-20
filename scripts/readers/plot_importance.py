"""Permutation importance, from a probe dump: which inputs does the model actually use?

WHAT THIS ANSWERS. Whether the model reads its inputs at all, and if so which ones. The bar is
the RMSE increase when one column is shuffled across rows; the whisker is the spread across
independent shuffles, which is the noise floor any ranking has to clear.

    (a) top-N bars        the columns whose loss hurts most, with their repeat spread
    (b) cumulative curve  how much of the total effect the top k columns account for. A curve
                          that saturates fast means a handful of PVs carry it; a straight
                          diagonal means every column contributes the same nothing.

⚠ TWO REFERENCE LINES DECIDE HOW TO READ IT. The model's own baseline RMSE, and the RMSE of
predicting the block's mean. If the baseline is already at the constant predictor, the ranking is
a ranking of noise and the figure says so rather than letting bars imply meaning.

⚠ CORRELATED INPUTS SHARE CREDIT, so a flat ranking is not proof that the information is absent --
two PVs carrying the same signal each look unimportant alone. Read it with the baseline.

Usage:  .venv/bin/python scripts/readers/plot_importance.py --dir measurements/probes/perm_importance
        --out PATH      figure path (default <dir>/importance.png)
        --top N         bars to draw (default 25)
        --no-figure     print the table only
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


def _read_frame(path: Path):
    import pandas as pd

    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_probe(root: Path) -> dict[str, Any]:
    stage = root / "train" if (root / "train").is_dir() else root
    manifest = json.loads((stage / "manifest.json").read_text())
    doc = json.loads((stage / "scalars.json").read_text())

    table = None
    for art in manifest["artifacts"]:
        if art.get("kind") != "table" or art.get("name") != "importance":
            continue
        path = Path(art["path"])
        if not path.is_absolute():
            path = stage / path
        if not path.exists():  # dump moved off the cluster
            hits = sorted((stage / "tables").glob("importance.*"))
            if not hits:
                continue
            path = hits[0]
        table = _read_frame(path)
        break
    if table is None:
        raise SystemExit(f"no importance table under {root} -- is that a permutation probe dump?")
    return {"table": table, "scalars": doc["scalars"], "provenance": doc["provenance"]}


def print_importance(dump: dict[str, Any], *, top: int) -> None:
    t, s, p = dump["table"], dump["scalars"], dump["provenance"]
    base = float(s["baseline_rmse"])
    const = float(s["constant_predictor_rmse"])
    unit = "mJ" if "milliJoule" in str(p.get("target_pv", "")) else "target units"

    print("=" * 78)
    print("PERMUTATION IMPORTANCE   which inputs does the model actually use?")
    print("=" * 78)
    print(f"  cell        : {p.get('cell')}")
    print(f"  block       : {str(p.get('block', '?')).upper()}")
    print(f"  checkpoint  : epoch {s.get('checkpoint_epoch', '?')}")
    print(
        f"  scored      : {int(s['n_scored']):,} rows x {int(s['n_features'])} inputs, "
        f"{int(s['repeats'])} repeats"
    )
    print(f"\n  model RMSE          : {base:.6f} {unit}")
    print(f"  constant predictor  : {const:.6f} {unit}")
    if base >= const:
        print(f"  -> the model is WORSE than a constant by {base - const:+.6f} {unit}")

    print(f"\n  {'rank':>4} {'delta RMSE':>12} {'+/- sd':>9} {'% base':>8}  feature")
    for i, row in t.head(top).iterrows():
        print(
            f"  {i + 1:>4} {row['delta_rmse_mean']:>+12.6f} {row['delta_rmse_std']:>9.6f} "
            f"{row['pct_of_baseline']:>7.2f}%  {row['feature']}"
        )

    means = t["delta_rmse_mean"].to_numpy(float)
    stds = t["delta_rmse_std"].to_numpy(float)
    clears = int(np.sum(means > 2 * np.maximum(stds, 1e-12)))
    total = float(means[means > 0].sum())
    print(f"\n  columns whose effect clears 2 sd of its own repeat spread: {clears}/{len(means)}")
    if total > 0:
        cum = np.cumsum(np.clip(means, 0, None)) / total
        for frac in (0.5, 0.8, 0.95):
            k = int(np.searchsorted(cum, frac) + 1)
            print(f"    top {k:>3} columns account for {frac:.0%} of the total positive effect")

    if base >= 0.98 * const:
        print("\n  READING: the model's error is at or above the constant predictor, so this is a")
        print("  ranking of noise. It is not using its inputs, and no reordering of these bars")
        print("  changes that.")
    elif means[0] < 0.02 * base:
        print("\n  READING: no single column moves the error by 2% of baseline. Either nothing")
        print("  matters, or correlated columns cover for each other. Group them before")
        print("  concluding the former.")


def figure(dump: dict[str, Any], out: Path, *, top: int) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, s, p = dump["table"], dump["scalars"], dump["provenance"]
    base = float(s["baseline_rmse"])
    const = float(s["constant_predictor_rmse"])
    unit = "mJ" if "milliJoule" in str(p.get("target_pv", "")) else "target"
    head = t.head(top).iloc[::-1]

    fig, (a, b) = plt.subplots(1, 2, figsize=(15, max(6.0, 0.30 * top)), width_ratios=[3, 2])
    fig.suptitle(
        f"Permutation importance  --  {p.get('cell', '')}  ({str(p.get('block', '')).upper()} block)",
        fontsize=14,
        fontweight="bold",
    )

    a.barh(
        range(len(head)),
        head["delta_rmse_mean"],
        xerr=head["delta_rmse_std"],
        color="#2a5d8f",
        ecolor="#1a1a1a",
        capsize=2,
        height=0.72,
    )
    a.set_yticks(range(len(head)))
    a.set_yticklabels(head["feature"], fontsize=7.5)
    a.axvline(0.0, color="#1a1a1a", lw=1.0)
    a.axvline(0.02 * base, ls=":", lw=1.2, color="#c1442a", label="2% of model RMSE")
    a.set_xlabel(f"RMSE increase when shuffled ({unit})")
    a.set_title(f"(a) top {top} inputs", fontsize=11, loc="left")
    a.legend(fontsize=9, loc="lower right")
    a.grid(alpha=0.15, axis="x")

    means = np.clip(t["delta_rmse_mean"].to_numpy(float), 0, None)
    total = float(means.sum())
    b.plot(
        range(1, len(means) + 1),
        np.cumsum(means) / total if total > 0 else np.zeros(len(means)),
        color="#c1442a",
        lw=1.8,
    )
    b.plot([1, len(means)], [0, 1], ls="--", color="#888", lw=1.2, label="every column equal")
    b.set_xlabel("columns, most important first")
    b.set_ylabel("cumulative share of total effect")
    b.set_title("(b) how concentrated is it?", fontsize=11, loc="left")
    b.legend(fontsize=9)
    b.grid(alpha=0.15)

    note = f"model RMSE {base:.5f} {unit}   constant predictor {const:.5f} {unit}"
    if base >= 0.98 * const:
        note += "   <-  model is not beating a constant; this ranking is noise"
    fig.text(0.5, 0.015, note, ha="center", fontsize=10, color="#c1442a", fontweight="600")

    fig.tight_layout(rect=[0, 0.045, 1, 0.95])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figure] wrote {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="permutation-importance probe dump")
    ap.add_argument("--out", default=None, help="figure path (default <dir>/importance.png)")
    ap.add_argument("--top", type=int, default=25, help="bars to draw (default 25)")
    ap.add_argument("--no-figure", action="store_true", help="print the table only")
    args = ap.parse_args(argv)

    root = Path(args.dir)
    dump = load_probe(root)
    print_importance(dump, top=args.top)
    if not args.no_figure:
        figure(dump, Path(args.out) if args.out else root / "importance.png", top=args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
