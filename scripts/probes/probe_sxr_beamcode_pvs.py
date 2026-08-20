#!/usr/bin/env python3
"""Verify the beam-code-corrected SXR RF/BLEN PVs across the ACTUAL re-pull span.

Background (memory ``sxr-rf-blen-wrong-beamcode``): LCLS multiplexes the linac
pulse-by-pulse to interleave HXR + SXR users, and the RF controllers hold a DIFFERENT
setpoint per beam code. The UN-suffixed PVs that ``FEATURE_SETS["SXR"]`` used until
2026-07-27 return the HXR (beam code 1) value or a "random" 1 Hz sample -- per Matt
Gibbs they are "generally not correlated with the SXR gas energy monitor at all".
Corrected names (L1 append ``2``; L2/L3 use ``:SETDATA_1``; BLEN inserts ``CUS``;
``ACCL:LI25:1:PDES`` is genuinely invariant) are now in features.py.

``probe_sxr_features.py`` deliberately SKIPS these groups as "line-invariant, known-good"
-- exactly the assumption that broke -- so the corrected names have never been checked.
Run this BEFORE spending the multi-day re-pull on them.

WINDOWS = THE REAL PULL SPAN, NOT SAMPLE DATES. The windows default to the same XLEAP
months ``pull_sxr_campaign.py`` derives from the calendar -- i.e. exactly the months the
re-pull will fetch. Probing cherry-picked days instead would be actively misleading here:
RF setpoints and BLEN readbacks only exist while beam is running, so a machine-down or
HXR-only day is indistinguishable from a wrong PV name. Covering the whole span stays
cheap because every fetch goes through the archiver's ``firstSample_<n>`` decimator
(default 900 s -> ~2900 points/month) rather than pulling raw samples.

VERDICTS. A PV is judged on ITS OWN data whenever it has any; the GMD beam witness only
excuses an empty result, and an archiver ERROR never counts as evidence of anything:

    ERROR    the appliance failed (502 etc) -- retried, then reported, never a verdict
    EMPTY    clean query, no record in this window (era boundary, or no SXR beam)
    NO-BEAM  EMPTY and the GMD was also empty -> inconclusive, not a failure
    CONSTANT archived but pinned at one value -> zero signal
    SPARSE   varies, but returns < --min-coverage of the month's SXR delivery
    OK       varies, with usable coverage

The beam-code-2 records only update while SXR is delivering, so they are LEGITIMATELY
sparser than their always-on beam-code-1 siblings -- coverage is therefore measured against
SXR DELIVERY (the GMD sample count), where a healthy record lands near 1.0. "Non-constant"
alone is not enough to pass: 2 samples in a month is not a usable model input.

The GMD is not a sufficient beam witness on its own either -- EM1K0 is the LCLS-II monitor
and is not archived at the start of the span, so an empty GMD is corroborated against the
other beam-code-2 records before a month is called dark.

Each corrected PV is probed side by side with the un-suffixed one it replaces, and both
are correlated against the GMD on the decimated grid -- the end-to-end test of Matt's
claim (the corrected PV should correlate where the un-suffixed one does not).

Runs on dev-epicsgw ONLY (meme is site-only, not in xfel_venv), same env as
``pull_sxr_feat.py`` / ``pull_sxr_campaign.py``:

    ssh dev-epics                                        # -> dev-epicsgw
    sourceepics                                          # meme 1.1.2 + pandas rhel7 env
    python probe_sxr_beamcode_pvs.py \
        --out /sdf/group/cds/sw/epics/users/mamais/data_samples/sxr_beamcode_probe.csv

Pre-2020 windows are refused (2019 line rebuild renamed PVs -> partial corruption;
mirrors MIN_PULL_YEAR in pull_sxr_feat.py). The 2022-05 -> 2024-03 LCLS-II dark period
(memory ``sxr-2023-upgrade-gap``) surfaces naturally as NO-BEAM months.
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
# A low-count PV whose samples still touch this fraction of the window's days is a stable
# setpoint, not a hole-ridden record -- it forward-fills to a faithful column, so it is NOT
# downgraded to SPARSE on count alone.
MIN_DAY_SPREAD = 0.5
DEFAULT_CAL = os.path.join(DATA_ROOT, "program_calendar_data", "cleaned", "sxr_xleap.csv")

# (label, old beam-code-1 PV, corrected SXR PV). ``None`` = no change expected.
PV_PAIRS: list[tuple[str, str, str | None]] = [
    ("L1S ampl", "ACCL:LI21:1:L1S_S_AV", "ACCL:LI21:1:L1S_S_AV2"),
    ("L1X ampl", "ACCL:LI21:180:L1X_S_AV", "ACCL:LI21:180:L1X_S_AV2"),
    ("L1S phase", "ACCL:LI21:1:L1S_S_PV", "ACCL:LI21:1:L1S_S_PV2"),
    ("L1X phase", "ACCL:LI21:180:L1X_S_PV", "ACCL:LI21:180:L1X_S_PV2"),
    ("L2 ampl", "ACCL:LI22:1:ADES", "ACCL:LI22:1:ADES:SETDATA_1"),
    ("L2 phase", "ACCL:LI22:1:PDES", "ACCL:LI22:1:PDES:SETDATA_1"),
    ("L3 ampl", "ACCL:LI25:1:ADES", "ACCL:LI25:1:ADES:SETDATA_1"),
    ("L3 phase", "ACCL:LI25:1:PDES", None),  # no pulse-by-pulse control -- invariant
    ("BLEN LI21", "BLEN:LI21:265:AIMAX1H", "BLEN:LI21:265:AIMAXCUS1H"),
    ("BLEN LI24", "BLEN:LI24:886:BIMAX1H", "BLEN:LI24:886:BIMAXCUS1H"),
]


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python probe_sxr_beamcode_pvs.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--out",
        default="sxr_beamcode_probe.csv",
        help="CSV report path (land on /sdf). default: ./sxr_beamcode_probe.csv",
    )
    p.add_argument(
        "--calendar",
        default=DEFAULT_CAL,
        help="XLEAP calendar CSV the re-pull months are derived from (same file "
        f"pull_sxr_campaign.py reads). default: {DEFAULT_CAL}",
    )
    p.add_argument(
        "--months",
        nargs="+",
        default=None,
        help="explicit 'YYYY-MM' months to probe, overriding the calendar (e.g. to re-check "
        "a single month that came back NO-BEAM).",
    )
    p.add_argument(
        "--decimate",
        type=int,
        default=900,
        help="archiver decimation in seconds -- fetches firstSample_<n>(pv) so a whole month "
        "costs ~2900 points instead of millions. default: 900 (15 min)",
    )
    p.add_argument(
        "--min-coverage",
        type=float,
        default=0.25,
        help="a corrected PV must return at least this FRACTION of the month's GMD sample "
        "count (i.e. of actual SXR delivery), else SPARSE. Measuring against the always-on "
        "beam-code-1 sibling instead would make every legitimately beam-gated PV look sparse; "
        "measuring against delivery, a healthy record lands near 1.0. default: 0.25",
    )
    p.add_argument(
        "--timeout", type=float, default=180.0, help="per-request timeout (s). default: 180"
    )
    p.add_argument(
        "--no-corr",
        action="store_true",
        help="skip the GMD correlation stat (the GMD is still fetched as the beam witness)",
    )
    return p.parse_args(argv)


def months_from_calendar(path: str) -> list[str]:
    """Distinct 'YYYY-MM' >= MIN_PULL_YEAR from a calendar CSV's 'start' column, sorted.

    Deliberately duplicated from pull_sxr_campaign.py rather than imported: this script
    runs standalone in the site meme env, which has no xfel package on the path.
    """
    months: set[str] = set()
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = [c.strip() for c in next(reader)]
        i_start = header.index("start")
        for row in reader:
            if len(row) > i_start and row[i_start].strip():
                ym = row[i_start].strip()[:7]
                if len(ym) == 7 and ym[:4].isdigit() and int(ym[:4]) >= MIN_PULL_YEAR:
                    months.add(ym)
    return sorted(months)


def month_bounds(ym: str) -> tuple[datetime, datetime]:
    """'2024-03' -> (2024-03-01, 2024-04-01) as naive datetimes (pull_sxr_feat convention)."""
    y, m = int(ym[:4]), int(ym[5:7])
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    return datetime(y, m, 1), datetime(y2, m2, 1)


def fetch(
    pv: str, start: datetime, end: datetime, decimate: int, timeout: float, retries: int = 2
) -> tuple[pd.Series, str]:
    """Fetch one decimated PV; return (series, status) where status is 'ok'|'empty'|'ERR ...'.

    Payload handling mirrors ``pull_sxr_feat.fetch_pv`` so a PV that works here works in
    the real pull -- predicting that exact call is the whole point of the probe. The
    ``firstSample_<n>`` wrapper is what makes month-scale windows affordable.

    The status is NOT cosmetic: an exception ("list index out of range" = the archiver has
    no such record; "Error code: 502" = the appliance failed) means something completely
    different from a clean query that returned zero samples, and the first version of this
    script conflated the two -- a transient 502 on the GMD silently invalidated a whole
    month. Transport errors are retried before being believed.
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

    The fetch window bounds are naive datetimes the archiver reads as site-local, but the
    returned index is UTC -- counting UTC dates therefore bleeds into the neighbouring day
    and can report 32 days in a 31-day month. Pacific matches the window and the pull's own
    output convention (``pull_sxr_feat.TZ``).
    """
    if not len(s):
        return 0
    return int(pd.Series(s.index.tz_convert(TZ).normalize().unique()).nunique())


def describe(
    s: pd.Series, status: str, beam: bool, n_ref: int, min_cov: float, days_in_window: int
) -> dict[str, object]:
    """Verdict for one fetched series.

    The PV's OWN data decides the verdict whenever it has any -- the beam witness only
    excuses an EMPTY result, it never overrides evidence. (The first version let a missing
    GMD stamp NO-BEAM over PVs that had thousands of varying samples, discarding real
    verdicts.) ``n_ref`` is the month's SXR-delivery reference -- the GMD sample count, or
    the beam-code-1 sibling's when no GMD is archived that month. Beam-code-2 records only
    update while SXR delivers, so a healthy one lands near 1.0 against delivery while
    looking hopelessly sparse against the always-on sibling; scoring against the sibling
    was what let a 122-sample month pass as OK.

        ERROR    the archiver failed (502 etc) -- says nothing about the PV, retry
        EMPTY    clean query, no record in this window (era boundary or no SXR beam)
        NO-BEAM  EMPTY and the machine wasn't delivering SXR -> inconclusive, not a failure
        CONSTANT archived but pinned at one value -> zero signal
        SPARSE   varies, but coverage is below --min-coverage AND the samples do not span
                 most of the window's days (few samples spread evenly = a stable setpoint,
                 which forward-fills fine and is NOT a defect)
        OK       varies with usable coverage, or sparse-but-well-spread
    """
    finite = s[np.isfinite(s)] if len(s) else s
    n_unique = int(finite.nunique()) if len(finite) else 0
    std = float(finite.std()) if len(finite) > 1 else 0.0
    cov = (len(s) / n_ref) if n_ref > 0 else float("nan")
    # Distinct days carrying at least one sample, over ``days_in_window`` REFERENCE days --
    # which for a beam-code-2 record is the days the GMD saw delivery, not calendar days
    # (see the call site). This separates the two readings of a low sample count: a SETPOINT
    # archived on-change is sparse because the machine was stable (spread over most delivery
    # days -> forward-fills to a faithful column), whereas a record present on only a
    # fraction of the days SXR actually ran has real holes. Same n, opposite consequences
    # for the pull -- so never call sparsity a defect on count alone.
    n_days = n_local_days(s)
    span_days = max(int((days_in_window or 1)), 1)
    if status.startswith("ERR"):
        verdict = "ERROR"
    elif len(finite) == 0:
        verdict = "EMPTY" if beam else "NO-BEAM"
    elif n_unique <= 1:
        verdict = "CONSTANT"
    elif n_ref > 0 and cov < min_cov and (n_days / span_days) < MIN_DAY_SPREAD:
        verdict = "SPARSE"
    else:
        verdict = "OK"
    return {
        "n": len(s),
        "n_unique": n_unique,
        "std": f"{std:.6g}",
        # Blank rather than "0.000" when there is nothing to score -- a coverage number on an
        # EMPTY/ERROR row reads as a measurement when it is just the absence of one.
        "coverage": "" if (n_ref <= 0 or len(s) == 0) else f"{cov:.3f}",
        "days": f"{n_days}/{span_days}",
        "day_spread": "" if not len(s) else f"{n_days / span_days:.2f}",
        "verdict": verdict,
        "status": status,
    }


def corr_with_target(s: pd.Series, tgt: pd.Series, decimate: int) -> str:
    """|Pearson r| of a PV against the GMD on the shared decimated grid ('' if uncomputable).

    Both series are resampled (mean) onto a common grid rather than merge_asof'd: the RF
    setpoints update far slower than the GMD, so binning is the honest comparison.
    """
    if len(s) < 2 or len(tgt) < 2:
        return ""
    try:
        grid = f"{max(decimate, 1)}s"
        joined = pd.concat([s.resample(grid).mean(), tgt.resample(grid).mean()], axis=1).dropna()
        if len(joined) < 10 or joined.iloc[:, 0].nunique() <= 1:
            return ""
        r = joined.iloc[:, 0].corr(joined.iloc[:, 1])
        return "" if pd.isna(r) else f"{abs(r):.4f}"
    except Exception as exc:  # noqa: BLE001
        print(f"    corr failed: {str(exc)[:60]}", file=sys.stderr)
        return ""


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.months:
        months = sorted(args.months)
    else:
        if not os.path.exists(args.calendar):
            sys.exit(
                f"FATAL: calendar not found: {args.calendar}\n"
                "Pass --calendar, or --months YYYY-MM ... to probe explicit months."
            )
        months = months_from_calendar(args.calendar)
        print(f"[probe] {len(months)} XLEAP months from {args.calendar}", file=sys.stderr)
    for ym in months:
        if int(ym[:4]) < MIN_PULL_YEAR:
            sys.exit(f"FATAL: refusing pre-{MIN_PULL_YEAR} window (renamed-PV corruption): {ym}")

    n_pvs = len(PV_PAIRS) + sum(1 for _, _, new in PV_PAIRS if new)
    print(
        f"[probe] {n_pvs} PVs x {len(months)} months, decimate={args.decimate}s "
        f"-> {args.out}\n[probe] months: {' '.join(months)}",
        file=sys.stderr,
        flush=True,
    )

    rows: list[dict[str, object]] = []
    no_beam: list[str] = []
    gmd_err: list[str] = []
    for ym in months:
        start, end = month_bounds(ym)
        tgt, tgt_status = fetch(TARGET, start, end, args.decimate, args.timeout)

        # Fetch the whole month BEFORE judging any of it: the beam witness needs corroboration
        # from the other beam-code-2 records (see below), which means every fetch must be in
        # hand first.
        fetched: list[tuple[str, str, str, pd.Series, str]] = []
        for label, old, new in PV_PAIRS:
            s_old, st_old = fetch(old, start, end, args.decimate, args.timeout)
            fetched.append((label, "old(beamcode1)", old, s_old, st_old))
            if new is not None:
                s_new, st_new = fetch(new, start, end, args.decimate, args.timeout)
                fetched.append((label, "new(SXR)", new, s_new, st_new))

        # BEAM WITNESS. The GMD alone is not sufficient: EM1K0 is the LCLS-II monitor and is
        # not archived at the start of the span, so an empty GMD in e.g. 2020-10 does NOT mean
        # the machine was dark -- the SXR-specific ADES:SETDATA_1 records are busy that month.
        # So corroborate: any beam-code-2 record carrying data proves SXR was delivering.
        # This can only ever UPGRADE a month from NO-BEAM to beam-present, i.e. make the test
        # STRICTER (an empty PV becomes a real EMPTY instead of being excused) -- so it can
        # never hide a failure, only stop us from excusing one.
        corroborators = [pv for _, k, pv, s, _ in fetched if k == "new(SXR)" and len(s)]
        # Days the GMD itself carries data = the days SXR actually DELIVERED. This is the
        # only fair denominator for a beam-code-gated record's day spread: judging against
        # calendar days conflates "the PV was not archived" with "SXR did not run that day",
        # and the beam-code-2 records are gated on exactly that.
        span = (end - start).days
        tgt_days = n_local_days(tgt)
        if tgt_status.startswith("ERR"):
            gmd_err.append(ym)
            beam, witness = True, f"GMD FETCH ERROR ({tgt_status[4:40]}) -- beam assumed present"
        elif len(tgt):
            beam, witness = True, f"GMD present ({len(tgt)} pts on {tgt_days}/{span} days)"
        elif corroborators:
            beam = True
            witness = (
                f"GMD empty BUT {len(corroborators)} beam-code-2 records active "
                f"(e.g. {corroborators[0]}) -> SXR was delivering; GMD not archived this era"
            )
        else:
            beam = False
            no_beam.append(ym)
            witness = "GMD empty + no beam-code-2 activity -> NO-BEAM (excuses EMPTY only)"
        print(f"\n=== {ym} === {witness}", flush=True)

        # Coverage denominator = SXR DELIVERY, not wall-clock. The beam-code-1 sibling is
        # always-on (it saturates the decimator), so measuring against it makes every
        # legitimately beam-gated PV look sparse. The GMD samples the same SXR shots the
        # corrected PVs track, so it is the honest reference; fall back to the sibling only
        # when the GMD is unavailable for the month.
        sibling: dict[str, int] = {
            label: len(s) for label, kind, _, s, _ in fetched if kind.startswith("old")
        }
        for label, kind, pv, s, status in fetched:
            if kind.startswith("old"):
                n_ref, ref_kind = 0, ""  # the reference itself is not scored for coverage
            elif len(tgt):
                n_ref, ref_kind = len(tgt), "gmd"
            else:
                n_ref, ref_kind = sibling.get(label, 0), "sibling"
            row = {
                "month": ym,
                "label": label,
                "kind": kind,
                "pv": pv,
                **describe(
                    s,
                    status,
                    beam,
                    n_ref,
                    args.min_coverage,
                    # New PVs are scored against DELIVERY days; the always-on beam-code-1
                    # siblings against calendar days (nothing gates them).
                    tgt_days if (kind.startswith("new") and tgt_days) else span,
                ),
                "cov_ref": ref_kind,
            }
            row["abs_corr_gmd"] = "" if args.no_corr else corr_with_target(s, tgt, args.decimate)
            rows.append(row)
            print(
                f"  {label:11} {kind:15} {pv:30} {row['verdict']:8} "
                f"n={row['n']:<6} uniq={row['n_unique']:<5} cov={row['coverage']:<6} "
                f"days={row['days']:<7} corr={row['abs_corr_gmd']}",
                flush=True,
            )

    cols = [
        "month",
        "label",
        "kind",
        "pv",
        "cov_ref",
        "verdict",
        "n",
        "n_unique",
        "std",
        "coverage",
        "days",
        "day_spread",
        "abs_corr_gmd",
        "status",
    ]
    with open(args.out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    n_beam_months = len(months) - len(no_beam)
    print(
        f"\n=== SUMMARY: {n_beam_months}/{len(months)} months witnessed beam ===", file=sys.stderr
    )
    if no_beam:
        print(f"  NO-BEAM (inconclusive): {' '.join(no_beam)}", file=sys.stderr)
    if gmd_err:
        print(f"  GMD FETCH ERRORS (re-run these): {' '.join(gmd_err)}", file=sys.stderr)

    # Per corrected PV: report the USABLE span rather than a bare pass/fail. The failures
    # here are era boundaries (the record simply did not exist yet), so the actionable
    # output is "usable from month X", which decides how far back the re-pull can go.
    bad: list[str] = []
    for label, _old, new in PV_PAIRS:
        if new is None:
            continue
        mine = [r for r in rows if r["pv"] == new]
        ok = [str(r["month"]) for r in mine if r["verdict"] == "OK"]
        by = {
            v: [str(r["month"]) for r in mine if r["verdict"] == v]
            for v in ("EMPTY", "CONSTANT", "SPARSE", "ERROR")
        }
        broken = by["EMPTY"] + by["CONSTANT"] + by["SPARSE"] + by["ERROR"]
        if ok and not broken:
            print(
                f"  PASS   {label:11} {new}  (OK in all {len(ok)} judged months)", file=sys.stderr
            )
            continue
        bad.append(new)
        first_ok = min(ok) if ok else "never"
        late = sorted(m for m in broken if ok and m > first_ok)
        tag = "PARTIAL" if ok else "FAIL   "
        print(
            f"  {tag} {label:11} {new}\n"
            f"           usable from {first_ok} ({len(ok)} OK months); "
            f"empty={len(by['EMPTY'])} sparse={len(by['SPARSE'])} "
            f"const={len(by['CONSTANT'])} err={len(by['ERROR'])}"
            + (f"\n           NOT-OK after first_ok: {' '.join(late)}" if late else ""),
            file=sys.stderr,
        )

    print(f"\nReport -> {args.out}", file=sys.stderr)
    if bad:
        print(
            f"{len(bad)} corrected PV(s) are not clean across the span. Read 'usable from' as the\n"
            "ERA BOUNDARY: months before it have no such record, so the re-pull cannot source that\n"
            "input there -- either start the corpus at the latest boundary, or accept the column\n"
            "missing in early months. Scattered later gaps are a different problem: take those\n"
            "months to Matt Gibbs.",
            file=sys.stderr,
        )
        return 1
    print(
        "All corrected PVs OK across the span. Now compare the abs_corr_gmd column old-vs-new: "
        "the corrected PVs should correlate with the GMD where the un-suffixed ones do not. "
        "Then proceed to the v2 full-span re-pull.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
