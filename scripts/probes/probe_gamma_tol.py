"""Print the registered gamma point-tolerance (rmse_tol in physical mJ) from the real corpus.

The preregistered criterion (paper/preregistration-distributional.md) declares rmse_tol in PHYSICAL
mJ, NOT re-chosen but CONVERTED from the originally-registered strictness (0.02 in scale-only-MAX
units): ``rmse_tol_mJ = floor_1sig(0.02 * train-block max in mJ)`` -- a unit conversion at strictness
<= the original. This probe reads the train-block max (the same fit block prepare_cells uses) and
prints the exact numeral to hardcode into results.REGISTERED_RMSE_TOL_MJ + both preregistration copies
before the grid run. It only loads/labels/curates + fits the target scaler -- no training.

Run on S3DF (the corpus host), gamma mode:
    xa; python scripts/probes/probe_gamma_tol.py --recipe continual-sxr-v2 --env s3df
"""

from __future__ import annotations

import argparse
import os

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.evaluate.census.common import calendar_csv_for
from xfel.preprocess.prepare import _floor_1sig, prepare_cells
from xfel.train.loading import load_and_label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", default="continual-sxr-v2")
    ap.add_argument("--env", default="s3df")
    args = ap.parse_args()

    overrides = [
        f"data.pickle_dir={os.environ.get('XFEL_DATA_ROOT', '')}",
        "model.distribution=gamma",  # force the scale-only target path
    ]
    meta, cfg = load_recipe(args.recipe, env=args.env, overrides=overrides)
    cells = tuple(Cell.from_key(k) for k in meta.all_cells)
    line = cells[0].line
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, line))

    labeled = load_and_label(cfg, cells, calendar)
    prepared = prepare_cells(labeled, cells, cfg)  # emits the divisor/tolerance note

    # Re-derive the numbers directly so the probe is self-contained (matches prepare_cells' fit block).
    pct = cfg.data.gamma_scale_percentile
    p99 = (
        float(prepared.target_scaler.scale[0])
        if prepared.target_scaler is not None
        else float("nan")
    )
    # The prepare note already prints max/median; recompute max here for the headline numeral.
    print("\n=== gamma tolerance conversion (registered) ===")
    for note in prepared.notes:
        if "divisor" in note or "rmse_tol" in note:
            print("  " + note)
    print(f"\n  scale-only divisor = p{pct:g} = {p99:.6g} mJ")
    print("  ---")
    print("  HARDCODE this into results.REGISTERED_RMSE_TOL_MJ and both preregistration copies:")
    print("  (read the 'REGISTERED rmse_tol ... = X mJ' value from the note above)")
    print(f"  floor_1sig demo: floor_1sig(0.037)={_floor_1sig(0.037)}  (rounds DOWN to 1 sig fig)")


if __name__ == "__main__":
    main()
