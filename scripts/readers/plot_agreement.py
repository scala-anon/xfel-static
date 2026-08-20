"""Truth-vs-prediction agreement plots, regenerated FROM A MEASUREMENT DUMP.

WHAT THIS READS. Any ``xfel train --measure DIR`` dump (single-cell or ``--mode-feature``). It
finds every residual table and renders, per cell:

    <out>/<cell>_agreement_timeseries.png   truth vs prediction over time + residual panel
    <out>/<cell>_agreement_parity.png       predicted vs measured, with the y=x line

WHY IT EXISTS SEPARATELY FROM THE TRAINING RUN. Graphs derive from raw values, never from a rerun.
Because the per-row residuals are dumped with timestamps, every figure here is reproducible by
someone who never touched the cluster -- and a bug in the training run's own plotting can be
repaired without spending GPU hours again. That is exactly what happened on 2026-08-19: the arm-B
driver stemmed both cells' filenames on the shared ``all`` head, so one figure silently overwrote
the other, and it labelled scaled values as mJ. This reader is the fix for dumps already on disk.

⚠ UNITS. Arm-B dumps carry BOTH systems (``y_true_mJ`` / ``y_true_scaled``); single-cell dumps
carry raw mJ as ``y_true``. This reader always plots the PHYSICAL column and says so on the axis.
Never plot the scaled column under an mJ label.

Usage:  .venv/bin/python scripts/readers/plot_agreement.py --dir measurements/mode_feature/<tag>
        --out DIR      where to write (default <dir>/agreement)
        --max-points N thin the scatter (default 6000; the corpus is ~1 Hz)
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

from xfel.evaluate.freshness import metric_set  # noqa: E402
from xfel.evaluate.plots import plot_parity, plot_timeseries  # noqa: E402

#: Column pairs to try, in order. The first present pair wins, so a dump carrying both systems
#: always plots the physical one.
_COLUMN_PAIRS = (("y_true_mJ", "y_pred_mJ"), ("y_true", "y_pred"))


def _read_frame(path: Path):
    import pandas as pd

    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_residual_tables(root: Path) -> dict[str, Any]:
    """Every residual table in the dump, keyed by artifact name."""
    stage = root / "train" if (root / "train").is_dir() else root
    manifest = json.loads((stage / "manifest.json").read_text())
    out: dict[str, Any] = {}
    for art in manifest["artifacts"]:
        if art["kind"] != "table" or "residual" not in art["name"]:
            continue
        path = Path(art["path"])
        if not path.is_absolute():
            path = stage / path
        if not path.exists():  # dump moved since it was written -- resolve by name
            hits = sorted((stage / "tables").glob(f"{art['name']}.*"))
            if not hits:
                continue
            path = hits[0]
        out[art["name"]] = _read_frame(path)
    return out


def _columns(table) -> tuple[str, str]:
    for true_col, pred_col in _COLUMN_PAIRS:
        if true_col in table.columns and pred_col in table.columns:
            return true_col, pred_col
    raise KeyError(
        f"no known truth/prediction column pair in {list(table.columns)}; "
        f"expected one of {_COLUMN_PAIRS}"
    )


def _timestamps(table):
    import pandas as pd

    if "timestamp" in table.columns:
        table = table.set_index("timestamp")
    # .as_unit("ns") -- pandas 3 keeps whatever resolution the file round-tripped at.
    return pd.DatetimeIndex(pd.to_datetime(table.index, utc=True, errors="coerce")).as_unit("ns")


def _cell_label(name: str, fallback: str = "") -> str:
    """``residuals__sase__SXR__SC`` -> ``sase|SXR|SC``.

    A single-cell dump names its one table ``holdout_residuals``, which encodes no cell at all, so
    the name alone would title the figure ``holdout_residuals`` and stem its filename the same way.
    That is not wrong, it is uninformative -- and the training run's own figures for the same rows
    are titled ``sase|SXR|SC``, so the two disagree about what they are showing. ``provenance.cell``
    carries the answer, so use it whenever the table name does not.
    """
    stem = name.removeprefix("residuals__")
    if "__" in stem:
        return stem.replace("__", "|")
    return fallback or stem


def render(root: Path, out_dir: Path, *, max_points: int = 6000, target: str = "") -> list[Path]:
    tables = load_residual_tables(root)
    if not tables:
        raise SystemExit(f"no residual table found under {root} -- was --measure passed?")

    stage = root / "train" if (root / "train").is_dir() else root
    prov = json.loads((stage / "scalars.json").read_text()).get("provenance", {})
    target = target or prov.get("target_pv", "target")

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    print("=" * 78)
    print("AGREEMENT   truth vs prediction, from the dumped per-row residuals")
    print("=" * 78)

    for name, table in sorted(tables.items()):
        true_col, pred_col = _columns(table)
        label = _cell_label(name, str(prov.get("cell", "")))
        idx = _timestamps(table)
        order = np.argsort(np.asarray(idx.astype("int64")))
        y = table[true_col].to_numpy(float)[order]
        p = table[pred_col].to_numpy(float)[order]
        ts = idx[order]

        m = metric_set(y, p)
        span_h = float((ts[-1] - ts[0]).total_seconds() / 3600.0) if len(ts) > 1 else 0.0
        print(
            f"\n  {label}   n={m['n']:,}   span {span_h:,.1f} h   "
            f"R2 {m['r2']:.4f}   RMSE {m['rmse']:.4g}   MAE {m['mae']:.4g}   "
            f"medAE {m['medae']:.4g}   [{true_col} / {pred_col}]"
        )

        stem = label.replace("|", "__")
        ts_path = out_dir / f"{stem}_agreement_timeseries.png"
        plot_timeseries(
            ts,
            y,
            p,
            path=ts_path,
            title=f"{label} -- holdout agreement  (n={m['n']:,}, R2={m['r2']:.3f})",
            ylabel=f"{target} (mJ)",
            max_points=max_points,
        )
        par_path = out_dir / f"{stem}_agreement_parity.png"
        plot_parity(y, p, path=par_path, title=f"{label} -- parity  (RMSE={m['rmse']:.4g} mJ)")
        written += [ts_path, par_path]
        print(f"    -> {ts_path.name}")
        print(f"    -> {par_path.name}")

    print(f"\n[figures] wrote {len(written)} file(s) to {out_dir}")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="measurement dump root (contains train/)")
    ap.add_argument("--out", default=None, help="output dir (default <dir>/agreement)")
    ap.add_argument("--max-points", type=int, default=6000, help="thin the series (default 6000)")
    args = ap.parse_args(argv)

    root = Path(args.dir)
    render(root, Path(args.out) if args.out else root / "agreement", max_points=args.max_points)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
