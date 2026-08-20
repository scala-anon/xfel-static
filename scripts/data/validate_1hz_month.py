"""Validate ONE 1 Hz SXR month before launching the full v2 campaign.

Guardrail check for the pull_sxr_feat.py v2 (1 Hz) corpus: confirm the format contract holds
byte-for-byte except cadence, and -- the thing that actually matters -- that BOTH cells the
continual run needs (``sase|SXR`` and ``xleap|SXR``) still survive labeling on the resampled
month. If either collapses to zero, 1 Hz averaging has erased a mode and the campaign must NOT
run.

Runs in the xfel venv (imports xfel; needs pandas -- NOT the meme env). The pickle is on /sdf,
readable from both boxes:

  .venv/bin/python scripts/data/validate_1hz_month.py \
    /sdf/group/cds/sw/epics/users/mamais/data_samples/sxr_1hz/sxr_1hz_2024-03.pkl

Calendar + taper flag default to the continual_sxr recipe's resolved config; override with
--calendar / --no-taper. Exit 0 = green (safe to run the campaign); non-zero = a contract or
cell-survival failure.
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PV_FILE = os.path.join(HERE, "sxr_feature_pvs.txt")
LINE = "SXR"


def load_pv_list(path: str) -> tuple[list[str], str]:
    """(feature_pvs, target_pv) from the generated PV file -- same source the puller reads."""
    pvs: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                pvs.append(line)
    return pvs[:-1], pvs[-1]


def _resolve_calendar_and_taper(
    cli_cal: str | None, no_taper: bool, env: str | None
) -> tuple[str, bool]:
    """Mirror the pipeline: calendar = <calendar_dir>/sxr_classified_all.csv, taper from config."""
    from pathlib import Path

    # load_recipe resolves a recipe NAME through the packaged preset tree (and applies the
    # env layer); load_config takes a FILE PATH and was raising FileNotFoundError on the bare
    # name. The env layer matters here -- paths.calendar_dir is set by env/<env>.yaml, so
    # loading without it would resolve the calendar against the wrong root.
    from xfel.core.config import load_recipe

    _meta, cfg = load_recipe("continual_sxr", env=env)
    calendar = cli_cal or str(Path(cfg.paths.calendar_dir) / f"{LINE.lower()}_classified_all.csv")
    use_taper = (not no_taper) and bool(getattr(cfg.data, "use_taper", True))
    return calendar, use_taper


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pickle", help="path to the 1 Hz month pickle (sxr_1hz_<YYYY-MM>.pkl)")
    ap.add_argument("--calendar", default=None, help="override classified calendar CSV")
    ap.add_argument("--no-taper", action="store_true", help="disable taper (xleap split) labeling")
    ap.add_argument(
        "--env",
        default=os.environ.get("XFEL_ENV", "s3df"),
        help="config env layer, as passed to the CLI's --env (sets paths.calendar_dir). "
        "default: $XFEL_ENV or s3df",
    )
    args = ap.parse_args()

    features, target = load_pv_list(PV_FILE)
    expected_cols = features + [target]
    df = pd.read_pickle(args.pickle)
    problems: list[str] = []

    # --- format contract (everything but cadence must match v1) ---------------------------
    print(f"[validate] {args.pickle}")
    print(f"[validate] rows={len(df):,}  cols={df.shape[1]}  (expected {len(expected_cols)} cols)")
    print(f"[validate] span {df.index.min()} -> {df.index.max()}")

    if df.index.name != "datetime":
        problems.append(f"index name is {df.index.name!r}, expected 'datetime'")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is None:
        problems.append("index is not a tz-aware DatetimeIndex")
    elif str(df.index.tz) not in ("US/Pacific", "America/Los_Angeles"):
        problems.append(f"index tz is {df.index.tz}, expected US/Pacific")
    if list(df.columns) != expected_cols:
        missing = [c for c in expected_cols if c not in df.columns]
        extra = [c for c in df.columns if c not in expected_cols]
        if missing:
            problems.append(f"{len(missing)} missing cols (first: {missing[:3]})")
        if extra:
            problems.append(f"{len(extra)} unexpected cols (first: {extra[:3]})")
        if not missing and not extra:
            problems.append("columns present but OUT OF ORDER (feature-then-target broken)")
    bad_dtype = [c for c in df.columns if df[c].dtype != "float32"]
    if bad_dtype:
        problems.append(f"{len(bad_dtype)} non-float32 cols (first: {bad_dtype[:3]})")

    # --- the decisive check: do both continual cells survive labeling? --------------------
    calendar, use_taper = _resolve_calendar_and_taper(args.calendar, args.no_taper, args.env)
    print(f"[validate] labeling: line={LINE} taper={use_taper} calendar={calendar}")
    from xfel.preprocess.label.fuse import label_archiver

    labeled = label_archiver(df, calendar, line=LINE, use_taper=use_taper)
    counts = labeled["primary_class"].value_counts()
    print("[validate] primary_class counts:")
    for mode, n in counts.items():
        print(f"    {mode:16s} {n:,}")

    for cell in ("sase", "xleap"):
        if int(counts.get(cell, 0)) == 0:
            problems.append(f"cell {cell}|{LINE} is EMPTY after 1 Hz labeling")

    # --- verdict --------------------------------------------------------------------------
    if problems:
        print("\n[validate] FAIL -- do NOT run the campaign:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\n[validate] PASS -- format contract holds and both sase|SXR + xleap|SXR survive.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
