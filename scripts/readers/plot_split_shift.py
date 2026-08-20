"""Train / validation / test target distributions side by side, from a split-shift probe dump.

WHAT THIS ANSWERS. Whether the holdout is the same operating regime as the block the model was
fit on. If it is not, a bad test score is a statement about the split rather than about the model,
and no amount of retraining fixes it.

    (a) overlaid densities   where each block's target mass sits
    (b) empirical CDFs       with the KS distance marked at the point of maximum separation --
                             that distance IS the KS statistic, drawn rather than quoted
    (c) quantile-quantile    train quantiles against each other block's, on the identity line.
                             A shifted line is a location change; a rotated one is a spread change

⚠ READ THE STATISTIC, NOT THE P-VALUE. At these row counts the KS p-value is below any threshold
for a difference far too small to matter. The reader prints both and says so.

Usage:  .venv/bin/python scripts/readers/plot_split_shift.py --dir measurements/probes/split_shift
        --out PATH      figure path (default <dir>/split_shift.png)
        --no-figure     print the tables only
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

#: Drawn in this order so train is always the reference line under the others.
BLOCK_ORDER = ("train", "validation", "test")
BLOCK_STYLE = {
    "train": ("#1a1a1a", 1.8),
    "validation": ("#2a5d8f", 1.6),
    "test": ("#c1442a", 1.8),
}


def _read_frame(path: Path):
    import pandas as pd

    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_probe(root: Path) -> dict[str, Any]:
    """``{cells: {cell: {block: values}}, scalars, provenance}`` from a split-shift dump."""
    stage = root / "train" if (root / "train").is_dir() else root
    manifest = json.loads((stage / "manifest.json").read_text())
    doc = json.loads((stage / "scalars.json").read_text())

    cells: dict[str, dict[str, np.ndarray]] = {}
    for art in manifest["artifacts"]:
        name = str(art.get("name", ""))
        if art.get("kind") != "series" or not name.startswith("target__"):
            continue
        path = Path(art["path"])
        if not path.is_absolute():
            path = stage / path
        if not path.exists():  # dump moved off the cluster -- resolve by name
            hits = sorted((stage / "series").glob(f"{name}.*"))
            if not hits:
                continue
            path = hits[0]
        # ``target__<slug>__<block>`` where the slug is ITSELF ``__``-joined (sase__SXR__SC), so
        # splitting from the left claims the cell's own separators. The block name never contains
        # ``__``, so the last one is the real boundary.
        slug, block = name.removeprefix("target__").rsplit("__", 1)
        cells.setdefault(slug.replace("__", "|"), {})[block] = _read_frame(path)[name].to_numpy(
            float
        )

    if not cells:
        raise SystemExit(f"no target__* series under {root} -- is that a split-shift probe dump?")
    return {"cells": cells, "scalars": doc["scalars"], "provenance": doc["provenance"]}


def ks_from_samples(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """``(statistic, location, p_value)``. The location is the target value at which the two
    empirical CDFs are furthest apart, so the figure can mark where the blocks disagree most."""
    from scipy.stats import ks_2samp

    grid = np.union1d(a, b)
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / a.size
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / b.size
    idx = int(np.argmax(np.abs(cdf_a - cdf_b)))
    return float(ks_2samp(a, b).statistic), float(grid[idx]), float(ks_2samp(a, b).pvalue)


def print_shift(dump: dict[str, Any]) -> None:
    prov = dump["provenance"]
    unit = "mJ" if "milliJoule" in str(prov.get("target_pv", "")) else "target units"

    print("=" * 78)
    print("SPLIT SHIFT   is the holdout the same regime as the training block?")
    print("=" * 78)
    print(f"  recipe        : {prov.get('recipe')}   sub={prov.get('subsample_step')}")
    print(f"  target        : {prov.get('target_pv')}  [{unit}]")
    print(
        f"  test_fraction : {prov.get('test_fraction')}   val_fraction: {prov.get('val_fraction')}"
    )
    print(f"  embargo       : {prov.get('split_embargo')}")

    for cell, blocks in dump["cells"].items():
        print(f"\n  {cell}")
        print(
            f"    {'block':<12} {'n':>10} {'mean':>10} {'std':>10} {'p05':>10} {'p50':>10} {'p95':>10}"
        )
        for name in BLOCK_ORDER:
            v = blocks.get(name)
            if v is None:
                continue
            print(
                f"    {name:<12} {v.size:>10,} {v.mean():>10.5f} {v.std():>10.5f} "
                f"{np.quantile(v, 0.05):>10.5f} {np.quantile(v, 0.50):>10.5f} "
                f"{np.quantile(v, 0.95):>10.5f}"
            )

        train = blocks.get("train")
        if train is None:
            continue
        print()
        for name in BLOCK_ORDER[1:]:
            other = blocks.get(name)
            if other is None:
                continue
            stat, loc, pval = ks_from_samples(train, other)
            ratio = other.std() / train.std() if train.std() else float("nan")
            print(
                f"    train vs {name:<11} KS {stat:.4f} at {loc:.5f} {unit}   "
                f"p {pval:.3g}   std ratio {ratio:.3f}"
            )

        test = blocks.get("test")
        if test is not None:
            stat, _loc, _p = ks_from_samples(train, test)
            print()
            if stat >= 0.30:
                print(f"    READING: KS {stat:.3f} between train and test is a LARGE distance. The")
                print("    holdout is a materially different target distribution, so a poor test")
                print("    score is partly a statement about the split, not only about the model.")
            elif stat <= 0.10:
                print(f"    READING: KS {stat:.3f} is small. The blocks are close in distribution,")
                print("    so distribution shift does NOT explain a poor test score.")
            else:
                print(
                    f"    READING: KS {stat:.3f} is moderate. Shift is present but is unlikely to"
                )
                print("    account for a large gap on its own. Read it beside the error curve.")
        print("\n    (p-values are near zero at any n this size; read the STATISTIC.)")


def figure(dump: dict[str, Any], out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prov = dump["provenance"]
    unit = "mJ" if "milliJoule" in str(prov.get("target_pv", "")) else "target"
    cells = dump["cells"]

    fig, axes = plt.subplots(len(cells), 3, figsize=(15, 4.4 * len(cells)), squeeze=False)
    fig.suptitle("Target distribution by block", fontsize=14, fontweight="bold")

    for row, (cell, blocks) in enumerate(cells.items()):
        present = [b for b in BLOCK_ORDER if b in blocks]

        a = axes[row][0]
        lo = min(float(np.quantile(blocks[b], 0.001)) for b in present)
        hi = max(float(np.quantile(blocks[b], 0.999)) for b in present)
        grid = np.linspace(lo, hi, 240)
        for b in present:
            colour, lw = BLOCK_STYLE[b]
            a.hist(
                blocks[b],
                bins=grid,
                density=True,
                histtype="step",
                color=colour,
                lw=lw,
                label=f"{b}  (n={blocks[b].size:,})",
            )
        a.set_xlabel(f"target ({unit})")
        a.set_ylabel("density")
        a.set_title(f"(a) {cell} -- densities", fontsize=11, loc="left")
        a.legend(fontsize=8.5)
        a.grid(alpha=0.15)

        c = axes[row][1]
        for b in present:
            colour, lw = BLOCK_STYLE[b]
            v = np.sort(blocks[b])
            c.plot(v, np.arange(1, v.size + 1) / v.size, color=colour, lw=lw, label=b)
        if "train" in blocks and "test" in blocks:
            stat, loc, _p = ks_from_samples(blocks["train"], blocks["test"])
            c.axvline(loc, ls="--", lw=1.1, color="#888")
            c.annotate(
                f"KS = {stat:.3f}",
                xy=(loc, 0.5),
                xytext=(10, 0),
                textcoords="offset points",
                fontsize=10,
                fontweight="600",
                color="#c1442a",
            )
        c.set_xlabel(f"target ({unit})")
        c.set_ylabel("cumulative fraction")
        c.set_title("(b) empirical CDFs, KS distance marked", fontsize=11, loc="left")
        c.legend(fontsize=8.5)
        c.grid(alpha=0.15)

        q = axes[row][2]
        probs = np.linspace(0.01, 0.99, 99)
        if "train" in blocks:
            tq = np.quantile(blocks["train"], probs)
            for b in [x for x in present if x != "train"]:
                colour, lw = BLOCK_STYLE[b]
                q.plot(tq, np.quantile(blocks[b], probs), "o-", ms=3, color=colour, lw=lw, label=b)
            lim = [float(tq.min()), float(tq.max())]
            q.plot(lim, lim, ls="--", color="#1a1a1a", lw=1.2, label="identical")
        q.set_xlabel(f"train quantile ({unit})")
        q.set_ylabel(f"other block's quantile ({unit})")
        q.set_title("(c) quantile-quantile vs train", fontsize=11, loc="left")
        q.legend(fontsize=8.5)
        q.grid(alpha=0.15)

    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[figure] wrote {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="split-shift probe dump")
    ap.add_argument("--out", default=None, help="figure path (default <dir>/split_shift.png)")
    ap.add_argument("--no-figure", action="store_true", help="print the tables only")
    args = ap.parse_args(argv)

    root = Path(args.dir)
    dump = load_probe(root)
    print_shift(dump)
    if not args.no_figure:
        figure(dump, Path(args.out) if args.out else root / "split_shift.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
