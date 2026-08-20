"""Pull every SXR month that contains an XLEAP shift -- the targeted training corpus.

The full SXR feature pull is ~3 GB/month, so pulling all of 2020-2026 is wasteful. The
XLEAP mode is the rare one; the months that hold XLEAP shifts also hold sase, so pulling
exactly those months yields both populated cells (sase|SXR + xleap|SXR) for the continual
comparison with the least data.

This driver reads the XLEAP calendar, computes the distinct post-2020 year-months, and
shells out to the tested pull_sxr_feat.py once per month (resumable: months whose
sxr_archiver_<YYYY-MM>.pkl already exists are skipped unless --overwrite). Runs on
dev-epicsgw under the sourced EPICS env (the subprocess needs meme); the driver itself is
stdlib-only.

  python3 pull_sxr_campaign.py                 # dry-run: print the months + commands
  python3 pull_sxr_campaign.py --run           # actually pull each missing month
  python3 pull_sxr_campaign.py --run --calendar .../sxr_sase.csv   # any calendar CSV
"""

import argparse
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PULLER = os.path.join(HERE, "pull_sxr_feat.py")
DATA_ROOT = os.environ.get("XFEL_DATA_ROOT", "/sdf/group/cds/sw/epics/users/mamais/data_samples")
DEFAULT_CAL = os.path.join(DATA_ROOT, "program_calendar_data", "cleaned", "sxr_xleap.csv")
MIN_YEAR = 2020  # pre-2020 archiver data is corrupt (renamed PVs)
# Usable SXR data starts 2022-02. Two boundaries stack here:
#   (1) The target EM1K0:GMD:HPS:milliJoulesPerPulse is not archived until 2020-11 (probe_em1k0_
#       target.py: hard zero through 2020-10 = pre-lasing commissioning, e-beam to the undulators
#       but no photons), so 2020-10 and earlier have no label at all.
#   (2) The 4 beam-code-2 L1 RF PVs (L1S/L1X *_S_AV2/PV2) were not deployed until 2021-12-08 (Matt
#       Gibbs). Pre-deploy they carry only a trickle of stray samples -- present enough to escape
#       the all-NaN "absent" exclusion, yet NaN at ~100% of grid ticks -- so they zero out every
#       tick in the audit's row filter. Confirmed empirically: 2020-12..2021-09 each pull to 0 kept
#       rows ("FATAL: no tick had every present feature known"), compounded by EM1K0 still ~98% NaN
#       (pre-delivery-ramp). Those months are unrecoverable, NOT a bug -- do not "fix" by restoring
#       the un-suffixed L1 PVs (they carry HXR beam-code-1 values).
# First month that actually writes is 2022-02, so the corpus starts there and loses nothing real.
MIN_YM = "2022-02"


def next_month(ym):
    """('2024', '03') -> ('2024-04-01', start-of-next-month ISO for the pull window end)."""
    y, m = int(ym[:4]), int(ym[5:7])
    start = f"{y:04d}-{m:02d}-01"
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    return start, f"{y2:04d}-{m2:02d}-01"


def months_from_calendar(path):
    """Distinct 'YYYY-MM' >= MIN_YEAR from the 'start' column of a calendar CSV, sorted."""
    months = set()
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = [c.strip() for c in next(reader)]
        i_start = header.index("start")
        for row in reader:
            if len(row) > i_start and row[i_start].strip():
                ym = row[i_start].strip()[:7]  # YYYY-MM
                if len(ym) == 7 and ym[:4].isdigit() and int(ym[:4]) >= MIN_YEAR:
                    months.add(ym)
    return sorted(months)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--calendar", default=DEFAULT_CAL, help=f"calendar CSV (default: {DEFAULT_CAL})")
    p.add_argument(
        "--from",
        dest="from_ym",
        default=MIN_YM,
        help=f"earliest 'YYYY-MM' to pull; earlier XLEAP months are dropped as targetless "
        f"(default: {MIN_YM}, the EM1K0 target archiving boundary)",
    )
    p.add_argument(
        "--out-dir", default=DATA_ROOT, help=f"where sxr_archiver_*.pkl land (default: {DATA_ROOT})"
    )
    p.add_argument(
        "--run", action="store_true", help="actually pull (default: dry-run, print only)"
    )
    p.add_argument(
        "--overwrite", action="store_true", help="re-pull months whose pickle already exists"
    )
    args = p.parse_args()

    all_months = months_from_calendar(args.calendar)
    months = [ym for ym in all_months if ym >= args.from_ym]
    dropped = [ym for ym in all_months if ym < args.from_ym]
    print(f"[campaign] {len(months)} XLEAP months >= {args.from_ym} from {args.calendar}:")
    print("  " + " ".join(months))
    if dropped:
        print(
            f"[campaign] dropped {len(dropped)} pre-{args.from_ym} month(s) as targetless "
            f"(no EM1K0 label): {' '.join(dropped)}"
        )

    # v2 (1 Hz) corpus is isolated from the v1 per-shot sxr_archiver_*.pkl files -- separate
    # subdir AND filename prefix so the continual glob can never union the two cadences.
    v2_dir = os.path.join(args.out_dir, "sxr_1hz")
    os.makedirs(v2_dir, exist_ok=True)
    n_ok = n_skip = n_err = 0
    for ym in months:
        out = os.path.join(v2_dir, f"sxr_1hz_{ym}.pkl")
        if os.path.exists(out) and not args.overwrite:
            print(f"[campaign] {ym}: skip (exists)")
            n_skip += 1
            continue
        start, end = next_month(ym)
        cmd = [sys.executable, PULLER, start, end, out]
        if not args.run:
            print("  " + " ".join(cmd))
            continue
        print(f"[campaign] {ym}: {start} -> {end}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc == 0:
            n_ok += 1
        else:
            n_err += 1
            print(f"[campaign] {ym}: pull FAILED (exit {rc})", file=sys.stderr)

    if not args.run:
        print("\nDry run: nothing pulled. Re-run with --run to execute.")
        return
    print(f"\n[campaign] done. pulled={n_ok} skipped={n_skip} errors={n_err}")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
