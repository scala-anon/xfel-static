#!/usr/bin/env python3
"""Pin the archiver timeline of the SXR TARGET ``EM1K0:GMD:HPS:milliJoulesPerPulse`` in 2020.

Why this exists (memory ``sxr-rf-blen-wrong-beamcode``): unlike ``FEATURE_SETS["SXR"]``
(archiver-probed 2026-07-22) the SXR target itself was NEVER archiver-verified and has no
provenance note. ``probe_sxr_beamcode_pvs.py`` saw it EMPTY in 2020-10 while SXR was clearly
delivering -- so the target may have its own era boundary, and **a missing target invalidates
a month outright** (features without a label are unusable). Matt Gibbs says EM1K0 should be
available from "sometime in 2020"; this sweep confirms exactly which month it starts and
whether coverage is continuous from there.

SCOPE = ONE PV, EACH MONTH OF 2020. Deliberately narrow. Every fetch goes through the
archiver's ``firstSample_<n>`` decimator (default 900 s -> ~2900 pts/month), so the whole
year costs ~12 cheap queries. Because ``firstSample`` returns the first *real* sample in each
decimation bin with its true timestamp, the first index of the earliest non-empty month IS
the exact first archived sample -- that timestamp is the boundary we report to Matt.

No beam witness and no correlation here (both belong in the beam-code probe): EM1K0 is the SXR
gas monitor -- it IS the delivery signal -- so its own presence/absence is the answer. Verdicts:

    ERROR    the appliance failed (502 etc) -- retried, then reported, never a verdict
    EMPTY    clean query, no record this month (before the era boundary, or a real gap)
    CONSTANT archived but pinned at one value -> present but suspect (report, don't trust)
    OK       varies, real target signal

Runs on dev-epicsgw ONLY (meme is site-only, not in xfel_venv), same env as the other pulls:

    ssh dev-epics                                        # -> dev-epicsgw
    sourceepics                                          # meme 1.1.2 + pandas rhel7 env
    python probe_em1k0_target.py \
        --out /sdf/group/cds/sw/epics/users/mamais/data_samples/em1k0_timeline_2020.csv

Pre-2020 windows are refused (2019 line rebuild renamed PVs; mirrors MIN_PULL_YEAR in
pull_sxr_feat.py). Use ``--year 2021`` / ``--months`` to extend the sweep past the boundary
once 2020 pins it.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

MIN_PULL_YEAR = 2020  # 2019 line rebuild renamed PVs -> pre-2020 archiver data is corrupt
TZ = "US/Pacific"  # matches pull_sxr_feat.TZ; day counts use site-local dates, not UTC
TARGET = "EM1K0:GMD:HPS:milliJoulesPerPulse"  # SXR gas energy monitor (target_for("SXR"))
DATA_ROOT = os.environ.get("XFEL_DATA_ROOT", "/sdf/group/cds/sw/epics/users/mamais/data_samples")


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python probe_em1k0_target.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--out",
        default="em1k0_timeline_2020.csv",
        help="CSV report path (land on /sdf). default: ./em1k0_timeline_2020.csv",
    )
    p.add_argument(
        "--year",
        type=int,
        default=2020,
        help="probe every month of this year (default 2020). Ignored if --months is given.",
    )
    p.add_argument(
        "--months",
        nargs="+",
        default=None,
        help="explicit 'YYYY-MM' months, overriding --year (e.g. to extend past the boundary).",
    )
    p.add_argument(
        "--pv",
        default=TARGET,
        help=f"the target PV to trace (default: {TARGET}). Matt: ask what the soft line used "
        "for pulse energy BEFORE EM1K0 -- probe that name here if the boundary is late.",
    )
    p.add_argument(
        "--decimate",
        type=int,
        default=900,
        help="archiver decimation in seconds -- fetches firstSample_<n>(pv) so a whole month "
        "costs ~2900 points instead of millions. default: 900 (15 min)",
    )
    p.add_argument(
        "--timeout", type=float, default=180.0, help="per-request timeout (s). default: 180"
    )
    return p.parse_args(argv)


def month_bounds(ym: str) -> tuple[datetime, datetime]:
    """'2020-03' -> (2020-03-01, 2020-04-01) as naive datetimes (pull_sxr_feat convention)."""
    y, m = int(ym[:4]), int(ym[5:7])
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    return datetime(y, m, 1), datetime(y2, m2, 1)


def fetch(
    pv: str, start: datetime, end: datetime, decimate: int, timeout: float, retries: int = 2
) -> tuple[pd.Series, str]:
    """Fetch one decimated PV; return (series, status) where status is 'ok'|'empty'|'ERR ...'.

    Payload handling and error classification mirror ``probe_sxr_beamcode_pvs.fetch`` /
    ``pull_sxr_feat.fetch_pv`` so a PV that reads here reads in the real pull. A transport
    error ("Error code: 502") must never be mistaken for a clean EMPTY -- that exact
    conflation once discarded a whole month's verdict -- so it is retried, then surfaced.
    """
    import meme.archive as archive  # noqa: PLC0415  (site-only)

    query = f"firstSample_{decimate}({pv})" if decimate > 0 else pv
    last_err = "?"
    for attempt in range(retries + 1):
        try:
            d = archive.get(query, start, end, timeout=timeout)
            ts = pd.to_datetime(
                d["secondsPastEpoch"].astype("int64") * 1_000_000_000
                + d["nanoseconds"].astype("int64"),
                utc=True,
            )
            s = pd.Series(np.asarray(d["values"], dtype="float64"), index=ts, name=pv).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            return s, ("ok" if len(s) else "empty")
        except Exception as exc:  # noqa: BLE001 -- classify, don't crash the sweep
            last_err = str(exc).strip()[:70]
            # "list index out of range" is meme's shape for "no such record in this window"
            # -- deterministic, so don't waste retries on it. Anything else may be transient.
            if "list index out of range" in last_err:
                return pd.Series(dtype="float64", name=pv), "empty"
            if attempt < retries:
                continue
    print(f"    {pv}: FETCH ERROR after {retries + 1} tries ({last_err})", file=sys.stderr)
    return pd.Series(dtype="float64", name=pv), f"ERR {last_err}"


def n_local_days(s: pd.Series) -> int:
    """Distinct LOCAL (Pacific) calendar days carrying a sample.

    The window bounds are naive datetimes the archiver reads as site-local, but the returned
    index is UTC -- counting UTC dates bleeds into the neighbouring day. Pacific matches the
    window and the pull's own output convention (``pull_sxr_feat.TZ``).
    """
    if not len(s):
        return 0
    return int(pd.Series(s.index.tz_convert(TZ).normalize().unique()).nunique())


def local_ts(ts: pd.Timestamp) -> str:
    """UTC timestamp -> 'YYYY-MM-DD HH:MM' in site-local (Pacific) time, for a readable boundary."""
    return ts.tz_convert(TZ).strftime("%Y-%m-%d %H:%M")


def describe(s: pd.Series, status: str, span_days: int) -> dict[str, object]:
    """Verdict for one month's target fetch. The PV's own data decides -- no external witness."""
    finite = s[np.isfinite(s)] if len(s) else s
    n_unique = int(finite.nunique()) if len(finite) else 0
    std = float(finite.std()) if len(finite) > 1 else 0.0
    n_days = n_local_days(s)
    if status.startswith("ERR"):
        verdict = "ERROR"
    elif len(finite) == 0:
        verdict = "EMPTY"
    elif n_unique <= 1:
        verdict = "CONSTANT"
    else:
        verdict = "OK"
    return {
        "verdict": verdict,
        "n": len(s),
        "n_unique": n_unique,
        "std": f"{std:.6g}" if len(finite) > 1 else "",
        # first/last real sample of the month -- the first index of the earliest OK month is the
        # boundary Matt asked us to pin (firstSample keeps each bin's true first-sample time).
        "first_ts": local_ts(s.index[0]) if len(s) else "",
        "last_ts": local_ts(s.index[-1]) if len(s) else "",
        "days": f"{n_days}/{span_days}",
        "day_spread": f"{n_days / max(span_days, 1):.2f}" if len(s) else "",
        "status": status,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.months:
        months = sorted(args.months)
    else:
        months = [f"{args.year:04d}-{m:02d}" for m in range(1, 13)]
    for ym in months:
        if int(ym[:4]) < MIN_PULL_YEAR:
            sys.exit(f"FATAL: refusing pre-{MIN_PULL_YEAR} window (renamed-PV corruption): {ym}")

    print(
        f"[probe] {args.pv}\n[probe] {len(months)} months, decimate={args.decimate}s -> {args.out}\n"
        f"[probe] months: {' '.join(months)}",
        file=sys.stderr,
        flush=True,
    )

    rows: list[dict[str, object]] = []
    for ym in months:
        start, end = month_bounds(ym)
        span = (end - start).days
        s, status = fetch(args.pv, start, end, args.decimate, args.timeout)
        row = {"month": ym, "pv": args.pv, **describe(s, status, span)}
        rows.append(row)
        print(
            f"  {ym}  {str(row['verdict']):8} n={str(row['n']):<6} uniq={str(row['n_unique']):<5} "
            f"days={str(row['days']):<7} first={str(row['first_ts']):<16} last={row['last_ts']}",
            flush=True,
        )

    cols = [
        "month",
        "pv",
        "verdict",
        "n",
        "n_unique",
        "std",
        "first_ts",
        "last_ts",
        "days",
        "day_spread",
        "status",
    ]
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    # Timeline verdict: pin the FIRST month with real target signal, its exact first sample, and
    # whether coverage is continuous from there (an interior EMPTY after the boundary is a gap
    # that invalidates that month's labels -> take it to Matt).
    present = [r for r in rows if r["verdict"] in ("OK", "CONSTANT")]
    errored = [str(r["month"]) for r in rows if r["verdict"] == "ERROR"]
    print(f"\n=== EM1K0 TARGET TIMELINE ({args.pv}) ===", file=sys.stderr)
    if errored:
        print(
            f"  ⚠ FETCH ERRORS (re-run, inconclusive): {' '.join(errored)}",
            file=sys.stderr,
        )
    if not present:
        print(
            "  target NOT ARCHIVED in any probed month. Either the boundary is later than this\n"
            "  window (extend with --year 2021), or EM1K0 is the wrong name for this era -- ask\n"
            "  Matt what the soft line used for pulse energy before EM1K0 and probe it with --pv.",
            file=sys.stderr,
        )
        return 1

    first = present[0]
    print(
        f"  first archived: {first['month']}  (first sample {first['first_ts']} local, "
        f"verdict {first['verdict']})",
        file=sys.stderr,
    )
    # Gaps AFTER the boundary: EMPTY months sitting between present months are real holes.
    first_idx = rows.index(first)
    after = rows[first_idx:]
    gaps = [str(r["month"]) for r in after if r["verdict"] == "EMPTY"]
    const = [str(r["month"]) for r in present if r["verdict"] == "CONSTANT"]
    if gaps:
        print(
            f"  ⚠ INTERIOR GAPS after the boundary (target absent -> months unusable): "
            f"{' '.join(gaps)}\n     take these to Matt -- a month with features but no target "
            "cannot be labeled.",
            file=sys.stderr,
        )
    if const:
        print(
            f"  ⚠ CONSTANT (pinned, present but suspect): {' '.join(const)}",
            file=sys.stderr,
        )
    ok_months = [str(r["month"]) for r in rows if r["verdict"] == "OK"]
    print(
        f"  OK (real signal) in {len(ok_months)}/{len(months)} months: {' '.join(ok_months)}\n"
        f"\nReport -> {args.out}\n"
        "The v2 re-pull can start no earlier than the first-archived month above; earlier XLEAP\n"
        "months have features but no label and must be dropped from the SXR corpus.",
        file=sys.stderr,
    )
    return 0 if not gaps else 1


if __name__ == "__main__":
    raise SystemExit(main())
