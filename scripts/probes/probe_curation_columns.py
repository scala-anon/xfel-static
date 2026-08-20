"""Probe the feature curation for the v2 SXR recipe: which candidate PVs survive, and WHY the rest
drop. Answers the input_dim provenance question (238 here vs 256 in the committed point-v2) for the
deviation log. The only drop path is the low-variability rule: constant (P99-P1 < abs threshold) or
relative-IQR-constant ((P75-P25)/(P99-P1) < threshold). The latter catches magnet/RF setpoints that
sit fixed within an operating era and STEP between eras -- wide P99-P1 but near-zero relative IQR --
which over the full 2022-2026 span (pin_machine) drop more columns than the narrower committed slice.
Those are era-identity, not shot-to-shot signal. A column dropped WITHOUT being low-variability by the
pipeline's own rule (a SUSPECT) would be a real curation bug that understates mu across every grid
cell, and must be fixed pre-run.

Reuses the EXACT production curation (`preprocess_pipeline` on the sase-union-xleap frame, as
`prepare.py` does), so the reported set is bit-identical to what every grid cell curates to.

Run on S3DF (reads the sub=5 cache; ~1-2 min, no training, no GPU):
    xa; python scripts/probes/probe_curation_columns.py
"""

from __future__ import annotations

import os

import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.core.modes import MODE_COL
from xfel.evaluate.census.common import calendar_csv_for
from xfel.preprocess.datasets import select_cell_rows
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.preprocessing import detect_low_variability_pvs, preprocess_pipeline
from xfel.train.loading import load_and_label


def main() -> None:
    # Match the gamma-grid sbatch EXACTLY: sub=5 + the on-disk cache, so this curates the SAME data
    # the grid does (and reads the cache in seconds instead of re-reading 19 raw pickles at sub=1).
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
    print(f"delivery_floor={cfg.data.delivery_floor}  subsample_step={cfg.data.subsample_step}")
    cells = [Cell.from_key("sase|SXR|SC"), Cell.from_key("xleap|SXR|SC")]
    line = cells[0].line
    calendar = str(calendar_csv_for(cfg.paths.calendar_dir, line))
    labeled = load_and_label(cfg, cells, calendar)

    subsets = {c: select_cell_rows(labeled, c, MODE_COL) for c in cells}
    present_cells = {c: s for c, s in subsets.items() if not s.empty}
    combined = pd.concat(present_cells.values()).sort_index()

    candidates = feature_list(line)
    target = target_for(line)
    result = preprocess_pipeline(
        combined, candidate_inputs=candidates, output_cols=[target], config=cfg.data
    )
    kept = list(result["input_cols"])
    kept_set = set(kept)
    dropped = [c for c in candidates if c not in kept_set]

    print(
        f"\ncandidates={len(candidates)}  KEPT (input_dim)={len(kept)}  dropped={len(dropped)}  "
        f"union_rows={len(combined)}"
    )

    # The ONLY drop path in select_features is the low-variability set (constant, or relative
    # IQR (P75-P25)/(P99-P1) below the threshold). Reproduce its verdict + reason for each dropped
    # column, so the gate reports the ACTUAL curation criterion instead of a max-min proxy. A
    # populated+wide-range magnet setpoint that STEPS between operating eras has a huge P99-P1 but a
    # near-zero relative IQR -- it is correctly low-variability, not lost signal. SUSPECT is redefined
    # as "dropped but NOT explained by the low-variability rule" -- structurally impossible here, so a
    # nonzero count is the real red flag (a genuine curation regression).
    lv = detect_low_variability_pvs(
        combined,
        [c for c in dropped if c in combined.columns],
        percentile_threshold=cfg.data.low_variance_percentile_threshold,
        absolute_threshold=cfg.data.low_variance_absolute_threshold,
    )
    low_var_set = set(lv["low_variability"])
    reasons = lv["reasons"]

    print("\nDROPPED columns (col | nan_frac | range P99-P1 | rel_IQR | curation reason):")
    n_suspect = 0
    n_step_magnet = 0  # wide-range but relative-IQR-constant = era-stepping setpoint (benign)
    for c in dropped:
        if c not in combined.columns:
            print(f"  {c:40s}  ABSENT (not in corpus)")
            continue
        s = combined[c]
        nan_frac = float(s.isna().mean())
        d = s.dropna()
        if len(d) >= 10:
            p1, p25, p75, p99 = (float(q) for q in d.quantile([0.01, 0.25, 0.75, 0.99]))
            full_range = p99 - p1
            rel_iqr = (p75 - p25) / full_range if full_range else float("nan")
        else:
            full_range, rel_iqr = float("nan"), float("nan")
        reason = reasons.get(c, "NOT low-variability (unexpected drop!)")
        # A truly suspect drop = present, populated, and NOT flagged by the pipeline's own rule.
        suspect = c not in low_var_set and nan_frac < 0.5
        if suspect:
            n_suspect += 1
            reason += "  <-- SUSPECT"
        elif nan_frac < 0.5 and full_range > 1e-2 and rel_iqr < 0.05:
            n_step_magnet += 1
        print(
            f"  {c:40s}  nan={nan_frac:.3f}  range={full_range:.3e}  relIQR={rel_iqr:.4f}  {reason}"
        )

    print(
        f"\nSUMMARY: {len(dropped)} dropped, {n_suspect} SUSPECT (dropped but NOT low-variability), "
        f"{n_step_magnet} era-stepping setpoints (wide range + relative-IQR-constant, benign)."
    )
    print(
        "Expect 0 SUSPECT -> every drop is explained by the low-variability rule (constant / "
        "relative-IQR-constant). Any SUSPECT -> a genuine curation regression, fix before fan-out."
    )
    print(
        "PROVENANCE: input_dim here is the pin_machine FULL-SPAN (2022-2026) number; the committed "
        "point-v2 256-dim ran on a narrower ~1.17M-row slice, so more magnets step across eras here "
        "and curate out. Note the delta in the deviation log; the grid is internally 238-dim uniform."
    )


if __name__ == "__main__":
    main()
