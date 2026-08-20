#!/usr/bin/env python3
"""Re-pull the MPS mode-reconstruction PVs the training corpus is missing.

The archived corpus (Zihan's 112 GB set / ``data.zip``) has the undulator K/gap PVs but
NONE of the mechanical device PVs that determine seeding/SASE/phase configuration. This
script pulls exactly those device PVs so the labeler can reconstruct delivered mode from
device truth instead of the lossy ``*_MODE`` mbbi records (see ``pv_modes.csv``).

Run it where the March HXR pull ran -- meme is NOT in xfel_venv, so this is the one job that
is NOT an sbatch/xfel_venv step. Same recipe as ``pull_hxr_mar.py`` (verified 2026-07-21):

    ssh dev-epics                                        # -> dev-epicsgw, the EPICS gateway
    source /afs/slac/g/lcls/tools/script/ENVS64.bash
    source /afs/slac/g/lcls/epics/setup/envSet_prodOnDev.bash   # `python` now = rhel7 meme env
    python repull_mode_pvs.py --line hxr --start 2020-01-01 --end 2026-07-01 \
        --out /sdf/.../data_samples/hxr_mode_pvs.pkl

Then land the pickle on ``/sdf`` and analyze on iana. NOTE (see the meme-pull-host memory):
the *mode enum* PVs (HXRSS_MODE / SXRSS_MODE) are known dead in the archiver 2021->present;
this probe is specifically to find out whether the underlying *device* limit switches
(crystal, chicane, mirrors, slit) fared any better -- read the COVERAGE block to decide.

Pre-2020 windows are rejected: the beamline was reconstructed in 2019 and PVs were
renamed, so pre-2020 archiver data is partially corrupted (name reused, device/units
changed). This mirrors ``MIN_PULL_DATE`` in ``xfel.core.config.schema``.
"""

from __future__ import annotations

import argparse
from datetime import datetime

MIN_PULL_DATE = "2020-01-01"

# --- HXR: crystal self-seeding at UNDH:2850 + self-seed chicane BEND:UNDH:2810 ----------
# seeded       = crystal IN  & chicane ON & chicane INTOL & E in [12.7, 14.2] GeV
# SASE         = crystal OUT & chicane OFF
# phase-shift  = crystal OUT & chicane ON (any tolerance)  <- chicane ON/OFF is the ONLY
#                                                             split between SASE and phase-shift
HXR_MODE_PVS = [
    "XTAL:UNDH:2850:IN_ENCDR_MPS",  # crystal IN  -> seeded
    "XTAL:UNDH:2850:OUT_LMTSW_MPS",  # crystal OUT -> SASE | phase-shift
    "BEND:UNDH:2810:ON_MPS",  # self-seed chicane ON
    "BEND:UNDH:2810:OFF_MPS",  # self-seed chicane OFF -> SASE
    "BEND:UNDH:2810:INTOL_BMIN_MPS",  # chicane bend in-tolerance (>+0.6 kG-m)
    "BEND:DMPH:400:INTOL_BRANGE_MPS",  # e- energy 12.7-14.2 GeV gate for seeded
    "MPS:UNDH:2850:HXRSS_MODE",  # derived mbbi (optional; lossy: SASE==phase-shift==2)
]

# --- SXR: grating/mirror/slit optics at UNDS:35xx + seed chicane BEND:UNDS:3510 ---------
# SASE      = grating/M1 OUT & M2 OUT & M3 OUT & slit OUT
# seeded    = grating/M1 IN  & chicane ON
# SLIT      = slit IN  & mirrors OUT & chicane ON
# delay     = slit in SW2 & mirrors OUT & chicane ON
SXR_MODE_PVS = [
    "MIRR:UNDS:3520:IN_LIMIT_MPS",  # grating/M1 IN  -> seeded
    "MIRR:UNDS:3520:OUT_LIMIT_MPS",  # grating/M1 OUT -> SASE
    "MIRR:UNDS:3560:OUT_LIMIT_MPS",  # M2 OUT
    "MIRR:UNDS:3565:OUT_LIMIT_MPS",  # M3 OUT
    "SLIT:UNDS:3555:IN_LIMIT_MPS",  # slit IN  -> SLIT mode
    "SLIT:UNDS:3555:OUT_LIMIT_MPS",  # slit OUT -> SASE
    "SLIT:UNDS:3555:SW2:LIMIT_POSITION",  # slit in SW2 -> delay-line mode
    "BEND:UNDS:3510:ON_MPS",  # SXR seed chicane ON (seeded/slit/delay)
    "MPS:UNDS:3500:SXRSS_MODE",  # derived mbbi (optional; lossless on SXR)
]

_PVS = {"hxr": HXR_MODE_PVS, "sxr": SXR_MODE_PVS}


def _valid_date(s: str) -> str:
    d = datetime.fromisoformat(s)
    if s < MIN_PULL_DATE:
        raise argparse.ArgumentTypeError(
            f"{s!r} predates {MIN_PULL_DATE}: pre-2020 data is corrupted by the 2019 "
            "beamline rebuild / PV renames."
        )
    return d.isoformat()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--line", choices=_PVS, required=True)
    p.add_argument("--start", type=_valid_date, required=True, help="ISO date, >= 2020-01-01")
    p.add_argument("--end", type=_valid_date, required=True, help="ISO date")
    p.add_argument("--out", required=True, help="output .pkl path (land on /sdf)")
    p.add_argument("--timeout", type=int, default=30000)
    args = p.parse_args()

    import meme.archive  # site-only; the AFS rhel7 env on dev-epicsgw (same as pull_hxr_mar)
    import pandas as pd

    pvs = _PVS[args.line]
    start, end = datetime.fromisoformat(args.start), datetime.fromisoformat(args.end)
    print(f"Pulling {len(pvs)} {args.line.upper()} mode PVs  {start} -> {end}")

    # Pull PER-PV (the shape verified in the working dev-epicsgw env: get() of a single PV
    # returns a flat dict of numpy arrays). Do NOT batch -- a multi-PV get returns a different
    # nested shape across meme versions, and a single dead PV must not blank the others.
    # Outer-join so a PV with NO history shows as all-NaN in the summary -- coverage is the
    # whole point of the probe. _record_series tolerates both dict shapes just in case.
    series: dict[str, pd.Series] = {}
    for pv in pvs:
        try:
            series[pv] = _record_series(meme.archive.get(pv, start, end, timeout=args.timeout), pd)
        except Exception as exc:  # a dead/renamed PV shouldn't abort the whole probe
            print(f"  !! {pv}: {type(exc).__name__}: {exc}")
            series[pv] = pd.Series(dtype=float)
    df = pd.DataFrame(series).sort_index()  # union of all timestamps; gaps -> NaN

    df.to_pickle(args.out)
    print(f"Wrote {df.shape[0]} rows x {df.shape[1]} cols -> {args.out}")
    _summarize(df)


def _record_series(rec, pd):
    """meme per-PV record -> a time-indexed Series, tolerant of the two known dict shapes.

    dev-epicsgw rhel7 meme returns a FLAT dict (``secondsPastEpoch``/``nanoseconds``/``values``
    at top level); the repo's batch path (archiver.py) sees it nested under ``value.value``.
    A single-PV get() occasionally comes back wrapped in a 1-element list -- unwrap it.
    """
    if isinstance(rec, (list, tuple)):
        rec = rec[0]
    vals = rec.get("value", {}).get("value", rec) if isinstance(rec, dict) else rec
    secs = vals["secondsPastEpoch"]
    nanos = vals.get("nanoseconds", 0)
    ts = pd.to_datetime(pd.Series(secs) * 1e9 + pd.Series(nanos), utc=True)
    return pd.Series(list(vals["values"]), index=ts).sort_index()


def _summarize(df) -> None:
    """Print the two facts that decide if the reconstruction is viable: COVERAGE and POLARITY.

    Coverage: does each PV actually have archived history over the window (non-null span/%)?
    Polarity: what discrete values does each limit switch take (so we learn 1=asserted vs
    fault-polarity, instead of guessing)? Paste this back to calibrate ``mode_pv._asserted``.
    """
    import pandas as pd  # noqa: PLC0415

    print("\n=== COVERAGE + POLARITY (paste this back) ===")
    for pv in df.columns:
        s = df[pv]
        nn = s.notna()
        span = f"{s[nn].index.min()} .. {s[nn].index.max()}" if nn.any() else "NO DATA"
        uniq = pd.unique(s.dropna())
        shown = (
            sorted(uniq.tolist())[:8] if len(uniq) <= 20 else f"{len(uniq)} distinct (continuous?)"
        )
        print(f"  {pv}")
        print(f"      non-null {int(nn.sum()):>8}/{len(s)} ({100 * nn.mean():.1f}%)  span {span}")
        print(f"      values   {shown}")


if __name__ == "__main__":
    main()
