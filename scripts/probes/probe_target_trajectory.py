"""Dump each SXR cell's FULL target trajectory (2022->2026) so we can SEE the drift the holdout-only
plots hide: is the warm-start/train era genuinely lower-intensity than the latest-era holdout (which
would explain the frozen model's flat, low mean prediction)? Writes one npz per cell with ts + target
over the whole labeled corpus, plus the holdout-boundary timestamp (last test_fraction, by time).

Run on S3DF (reads the sub=5 cache; ~1-2 min, no GPU):
    xa; python scripts/probes/probe_target_trajectory.py --out plots/target_trajectory
Then pull the npz and render locally (matplotlib): raw + rolling target vs time, holdout shaded.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.core.modes import MODE_COL
from xfel.evaluate.census.common import calendar_csv_for
from xfel.preprocess.datasets import select_cell_rows
from xfel.preprocess.features import target_for
from xfel.train.loading import load_and_label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="plots/target_trajectory", help="output dir for the npz")
    args = ap.parse_args()

    # Match the gamma-grid sbatch: sub=5 + the on-disk cache (same data as the runs, cache in seconds).
    xfel_home = os.environ.get("XFEL_HOME", ".")
    _meta, cfg = load_recipe(
        "continual-sxr-v2",
        env="s3df",
        overrides=[
            f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
            "data.subsample_step=5",
            "data.save_pickle=true",
            f"data.pickle_output_dir={xfel_home}/cache",
        ],
    )
    cells = [Cell.from_key("sase|SXR|SC"), Cell.from_key("xleap|SXR|SC")]
    line = cells[0].line
    target = target_for(line)
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, line))
    labeled = load_and_label(cfg, cells, calendar)

    os.makedirs(args.out, exist_ok=True)
    test_fraction = cfg.data.test_fraction
    for cell in cells:
        s = select_cell_rows(labeled, cell, MODE_COL)
        if s.empty:
            print(f"{cell.key}: 0 rows -- skipped")
            continue
        s = s.sort_index()
        y = s[target].to_numpy(dtype="float64")
        ts = s.index.view("int64")  # datetime64[ns] -> int64 ns
        cut = int(round(len(s) * (1.0 - test_fraction)))  # holdout = last test_fraction, by time
        holdout_start_ns = int(ts[cut]) if 0 <= cut < len(ts) else int(ts[-1])
        path = os.path.join(args.out, f"{cell.key.replace('|', '_')}__trajectory.npz")
        np.savez(
            path,
            ts_ns=ts,
            y_true=y,
            holdout_start_ns=np.int64(holdout_start_ns),
            test_fraction=np.float64(test_fraction),
        )
        span = (np.datetime64(int(ts[0]), "ns"), np.datetime64(int(ts[-1]), "ns"))
        print(
            f"{cell.key}: N={len(s)} span={span[0]}..{span[1]}  "
            f"train_mean={y[:cut].mean():.3f} holdout_mean={y[cut:].mean():.3f}  -> {path}"
        )


if __name__ == "__main__":
    main()
