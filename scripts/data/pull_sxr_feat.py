"""Standalone MEME archiver pull of the FULL SXR feature set (dev-epicsgw; meme+pandas only).

Pulls the entire FEATURE_SETS["SXR"] model-input set (280 PVs) + the GMD target. HXR trains
off Zihan's pre-existing hxr_archiver_*.pkl corpus; SXR has NO such corpus, so this pull IS
the SXR training data. The PV list is read from sxr_feature_pvs.txt (generated from
features.py) so it can't drift from the asserted feature set.

Design (v2 -- the v1 puller peaked at ~273 GB / 3 h+ on a single LCLS-II month):
  Stage 1 FETCH   -- the 281 archive.get calls run in a thread pool (I/O-bound; meme releases
                     the GIL on the network wait), each with a per-PV timeout + retry for the
                     binary-flaky name service. Every fetched series is cached to a per-PV
                     pickle under <out>.cache/ so a crash or re-run re-fetches ONLY the PVs
                     still missing -- never the whole 24 h month again.
  Stage 2 ALIGN   -- instead of 280 sequential merge_asof joins that widen a 71.6 M-row frame
                     (the memory bomb), build a regular 1 Hz grid ONCE: features are
                     forward-filled to last-known (identical semantics to merge_asof backward),
                     the per-shot GMD target is averaged into each 1 s bin. One DataFrame
                     allocation, columns cast to float32 as they land. Peak RAM ~a few GB.

Why 1 Hz: the magnet/undulator/phase-shifter features only vary at ~0.1-1 Hz, so per-shot
(120 Hz) GMD pairs ~120 identical feature vectors with a photon-statistics noise cloud the
surrogate cannot learn. 1 Hz keeps the setting->intensity mapping the model can actually fit
at ~1/30th the cost. Set XFEL_PULL_FREQ to change the grid (e.g. "100ms" for per-shot-ish).

Output format is UNCHANGED except cadence: a monthly pickle (Pacific-tz datetime index named
``datetime``, float32 cols, columns = the SXR PVs + target in feature-then-target order) read
by load_pickle_data. The ONLY intended change vs v1 is 1 Hz rows + bin-averaged GMD.

ISOLATION (hard rule): the 1 Hz (v2) corpus lands in a SEPARATE namespace from the per-shot
(v1) ``sxr_archiver_*.pkl`` corpus -- ``$XFEL_DATA_ROOT/sxr_1hz/sxr_1hz_<YYYY-MM>.pkl``. v1
and v2 must NEVER share a directory or filename pattern: the continual run globs one pattern
and would otherwise union inconsistent row semantics (per-shot vs 1 Hz). This puller never
writes, deletes, or overwrites a v1 pickle. The v2 recipe uses pickle_pattern "sxr_1hz_*.pkl"
pointed at the sxr_1hz/ dir.

Run on dev-epicsgw AFTER sourcing the EPICS env (meme is site-only, not in xfel_venv):
  source /afs/slac/g/lcls/tools/script/ENVS64.bash
  source /afs/slac/g/lcls/epics/setup/envSet_prodOnDev.bash
  python3 pull_sxr_feat.py <start ISO> <end ISO> <out.pkl>

Example (validate ONE month first, before any campaign):
  python3 pull_sxr_feat.py 2024-03-01 2024-04-01 \
    /sdf/group/cds/sw/epics/users/mamais/data_samples/sxr_1hz/sxr_1hz_2024-03.pkl

Env knobs: XFEL_PULL_WORKERS (default 8), XFEL_PULL_FREQ (default 1s),
XFEL_FETCH_TIMEOUT (s, default 180), XFEL_FETCH_RETRIES (default 2),
XFEL_MAX_STALE (default OFF -- see below). Pre-2020 windows are corrupt (2019 line rebuild
renamed PVs) -- refused.

COVERAGE HONESTY (added 2026-07-27). A feature the archiver did not return used to be SKIPPED,
so that month's pickle silently had fewer columns than its neighbours -> mismatched schemas
across the corpus, an input-dim bug surfacing far from its cause. Now an absent feature becomes
an explicit all-NaN column (schema constant), is EXCLUDED from the row filter so one missing PV
cannot zero a month, and is recorded in a <out>.manifest.json sidecar alongside per-column NaN
and staleness fractions.

On STALENESS: carry-forward is deliberately UNBOUNDED by default. These are setpoints and slow
readbacks -- EPICS archives on change, so the last value genuinely is the machine state until
it changes, and ACCL:LI25:1:PDES logs 2-7 samples a month by design. Capping the carry at 1h
NaN'd it on 99.2% of ticks and emptied 2026-05 entirely. Staleness is therefore REPORTED, not
enforced; set XFEL_MAX_STALE only for a PV family you know should update often.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
import meme.archive as archive

TZ = "US/Pacific"
MIN_PULL_YEAR = 2020  # 2019 line rebuild renamed PVs -> pre-2020 archiver data is corrupt
DATA_ROOT = os.environ.get("XFEL_DATA_ROOT", "/sdf/group/cds/sw/epics/users/mamais/data_samples")
V2_SUBDIR = "sxr_1hz"  # v2 (1 Hz) corpus lives here, isolated from v1 sxr_archiver_*.pkl
FREQ = os.environ.get("XFEL_PULL_FREQ", "1s")  # align grid; 1 Hz kills the 71.6 M-row blowup
WORKERS = int(os.environ.get("XFEL_PULL_WORKERS", "8"))
FETCH_TIMEOUT = int(os.environ.get("XFEL_FETCH_TIMEOUT", "180"))
FETCH_RETRIES = int(os.environ.get("XFEL_FETCH_RETRIES", "2"))
# Optional cap on how long a feature value may be carried forward onto the grid. DEFAULT OFF,
# and that is deliberate: these are SETPOINTS and slow readbacks, so the last archived value
# genuinely IS the machine state until it changes -- EPICS archives on change, and
# ACCL:LI25:1:PDES (no pulse-by-pulse control) legitimately logs 2-7 samples in a month. A 1 h
# cap NaN'd it 99.2% of the time and, through the 281-way dropna conjunction, took a whole
# month to zero rows. Staleness is therefore REPORTED (see the [audit] block) rather than
# enforced, so a thin column is visible without silently destroying the corpus. Set
# XFEL_MAX_STALE (e.g. "24h") to enforce a cap when you know a PV should update often.
_stale = os.environ.get("XFEL_MAX_STALE", "").strip()
MAX_STALE = pd.Timedelta(_stale) if _stale else None
# Ages reported per column in the audit, purely diagnostic.
STALE_REPORT = (pd.Timedelta("1h"), pd.Timedelta("24h"))
# PV list ships next to this script; last non-comment line is the regression target.
PV_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sxr_feature_pvs.txt")


def load_pv_list(path):
    """Return (feature_pvs, target_pv) from the generated PV file (comments/blank skipped)."""
    pvs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                pvs.append(line)
    if len(pvs) < 2:
        sys.exit(f"FATAL: {path} has too few PVs ({len(pvs)})")
    return pvs[:-1], pvs[-1]  # features, target


def _cache_path(cache_dir, pv):
    """Per-PV cache file (':' is illegal in some FSs and awkward everywhere)."""
    return os.path.join(cache_dir, pv.replace(":", "_") + ".pkl")


def fetch_pv(pv, start, end, cache_dir):
    """Fetch one PV as a sorted, dedup'd float64 Series (UTC index). Cached; retried.

    Returns (pv, series) on success or (pv, None) if the archiver never yielded it. Reads
    the per-PV cache first so a resumed run skips PVs already on disk.
    """
    cache = _cache_path(cache_dir, pv)
    if os.path.exists(cache):
        try:
            return pv, pd.read_pickle(cache)
        except Exception:  # noqa: BLE001 -- corrupt partial cache: re-fetch
            pass
    last_err = "?"
    for attempt in range(FETCH_RETRIES + 1):
        try:
            d = archive.get(pv, start, end, timeout=FETCH_TIMEOUT)
            ts = pd.to_datetime(
                d["secondsPastEpoch"].astype("int64") * 1_000_000_000
                + d["nanoseconds"].astype("int64"),
                utc=True,
            )
            s = pd.Series(np.asarray(d["values"], dtype="float64"), index=ts, name=pv).sort_index()
            s = s[~s.index.duplicated(keep="last")]
            s.to_pickle(cache)  # cache success so a later crash never re-fetches this PV
            return pv, s
        except Exception as ex:  # noqa: BLE001
            last_err = str(ex)[:60]
    print(f"  MISSING {pv}: {last_err}", flush=True)
    return pv, None


def align_1hz(frames, features, target, start_utc, end_utc):
    """Align cached series onto a regular FREQ grid in ONE allocation (no sequential merge).

    Features -> last-known value at-or-before each grid tick (== merge_asof backward). Target
    -> mean of the per-shot GMD samples falling in each bin. Columns land pre-cast to float32;
    rows before a PV's first sample (or with no beam in the bin) drop out via dropna.
    """
    grid = pd.date_range(start_utc, end_utc, freq=FREQ, inclusive="left", tz="UTC")
    cols = {}  # dict preserves feature-then-target column order
    stale: dict[str, tuple[float, ...]] = {}
    for pv in features:
        s = frames.get(pv)
        if s is None:
            # Absent features are NOT skipped: dropping the column silently changes the
            # corpus schema for that month, and unioning months with mismatched feature
            # sets is an input-dim bug that surfaces far from its cause. Emit an all-NaN
            # column so the schema is constant and the absence is explicit; main() decides
            # whether that is tolerable for the month.
            cols[pv] = pd.Series(np.nan, index=grid, dtype="float32")
            continue
        cols[pv] = s.reindex(grid, method="ffill", tolerance=MAX_STALE).astype("float32")
        # Age of the value carried onto each tick. Diagnostic only -- this is what makes a
        # "fully populated" column that is really one sample stretched across a month
        # visible, without the enforcement that took 2026-05 to zero rows.
        ages = grid - pd.Series(s.index, index=s.index).reindex(grid, method="ffill")
        stale[pv] = tuple(float((ages > t).mean()) for t in STALE_REPORT)
    cols[target] = frames[target].resample(FREQ).mean().reindex(grid).astype("float32")

    raw = pd.DataFrame(cols, index=grid)
    # Per-column coverage BEFORE the row filter -- this is what tells a caller whether a thin
    # month is thin because of one broken PV or because the beam was off, and it is the only
    # place the distinction is still visible (after dropna every column looks perfect).
    nan_frac = raw.isna().mean()
    absent = [pv for pv in features if frames.get(pv) is None]
    # Row filter spans only columns that CARRY data. An all-NaN column (a feature absent for
    # this window) would otherwise drop every row through the dropna conjunction -- losing a
    # whole month over one missing quad. The column still exists, still all-NaN, so the schema
    # stays constant across months and the absence is recorded in the manifest instead.
    subset = [c for c in raw.columns if c not in set(absent)]
    merged = raw.dropna(subset=subset)
    merged.index = merged.index.tz_convert(TZ)
    merged.index.name = "datetime"
    stats = {
        "rows_grid": len(raw),
        "rows_kept": len(merged),
        "absent": absent,
        # Worst offenders first: the columns actually responsible for the row loss.
        "thin": nan_frac[nan_frac > 0].sort_values(ascending=False),
        "stale": stale,
    }
    return merged, stats


def main():
    start = datetime.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else datetime(2024, 3, 1)
    end = datetime.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else datetime(2024, 4, 1)
    out = (
        sys.argv[3]
        if len(sys.argv) > 3
        else os.path.join(DATA_ROOT, V2_SUBDIR, "sxr_1hz_2024-03.pkl")
    )
    if start.year < MIN_PULL_YEAR:
        sys.exit(f"FATAL: refusing pre-{MIN_PULL_YEAR} window (renamed-PV corruption): {start}")
    # Guardrail: never let v2 land in the v1 per-shot namespace (would collide the CL union).
    if os.path.basename(out).startswith("sxr_archiver_"):
        sys.exit(f"FATAL: refusing to write 1 Hz data to a v1 sxr_archiver_* path: {out}")

    features, target = load_pv_list(PV_FILE)
    pv_list = features + [target]
    cache_dir = out + ".cache"
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[pull] {len(pv_list)} PVs ({len(features)} feat + target {target})", flush=True)
    print(f"[pull] {start} -> {end}  grid={FREQ}  workers={WORKERS}  -> {out}", flush=True)
    print(f"[pull] cache={cache_dir} (per-PV; resumable)", flush=True)

    # Stage 1 -- parallel, cached, retried fetch.
    frames = {}
    missing = []
    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(fetch_pv, pv, start, end, cache_dir): pv for pv in pv_list}
        for fut in as_completed(futs):
            pv, s = fut.result()
            done += 1
            if s is None:
                missing.append(pv)
            else:
                frames[pv] = s
                print(f"  {done}/{len(pv_list)} {pv}: {len(s)} pts", flush=True)

    if target in missing:
        sys.exit("FATAL: GMD target not archived for window")
    print(f"[pull] fetched {len(frames)}/{len(pv_list)}  missing={len(missing)}", flush=True)

    # Stage 2 -- single-allocation grid align (replaces the 280x merge_asof memory bomb).
    merged, stats = align_1hz(frames, features, target, start, end)

    # Stage 3 -- schema + coverage audit. Every check below exists because the failure it
    # catches is SILENT: a dropped column, a stale carry-forward, or an empty month all
    # produce a pickle that looks fine until the CL union or a training run goes wrong.
    kept, total = stats["rows_kept"], stats["rows_grid"]
    print(
        f"[audit] grid {total} ticks -> kept {kept} ({kept / max(total, 1):.1%}) "
        f"after dropping ticks with any unknown feature (max_stale={MAX_STALE})",
        flush=True,
    )
    if stats["absent"]:
        print(
            f"[audit] {len(stats['absent'])} feature(s) ABSENT for this window -- kept as "
            f"all-NaN columns (schema constant) and EXCLUDED from the row filter, so one "
            f"missing PV cannot zero the month: {' '.join(stats['absent'])}",
            flush=True,
        )
    thin = stats["thin"]
    if len(thin):
        print("[audit] columns with unknown ticks (worst 8):", flush=True)
        for pv, frac in thin.head(8).items():
            print(f"           {frac:6.1%}  {pv}", flush=True)
    # Staleness is diagnostic, not enforced: a high >24h figure on a SETPOINT is normal (the
    # value holds until changed); on a readback that should track delivery it means holes.
    stale_24h = sorted(
        ((pv, f[1]) for pv, f in stats["stale"].items() if f[1] > 0.5),
        key=lambda kv: -kv[1],
    )
    if stale_24h:
        print(
            f"[audit] {len(stale_24h)} column(s) carry a value >24h old on most ticks "
            "(normal for rarely-changed setpoints; suspect for delivery-tracking readbacks):",
            flush=True,
        )
        for pv, frac in stale_24h[:8]:
            print(f"           {frac:6.1%}  {pv}", flush=True)

    if kept == 0:
        sys.exit(
            "FATAL: no tick had every present feature known -- nothing to write.\n"
            "  Absent features no longer cause this (they are excluded from the row filter),\n"
            "  so the cause is a CONJUNCTION of gaps across present columns. Check the\n"
            "  'unknown ticks' list above: if one column dominates, that PV is the problem.\n"
            "  If XFEL_MAX_STALE is set, try clearing it -- capping carry-forward on a\n"
            "  rarely-changed setpoint (e.g. ACCL:LI25:1:PDES) empties the month.\n"
            "  Do NOT 'fix' this by restoring the un-suffixed PVs: those carry HXR values."
        )
    if kept < 0.2 * total:
        print(
            f"[audit] WARNING: only {kept / max(total, 1):.1%} of ticks survived. A thin month is "
            "not automatically wrong (SXR may have run little), but check the column list above "
            "-- if ONE PV dominates the loss, that PV is the problem, not the beam.",
            flush=True,
        )

    os.makedirs(os.path.dirname(out), exist_ok=True)
    merged.to_pickle(out)
    # Sidecar manifest: which features were absent/thin for THIS month. Without it the
    # all-NaN columns are indistinguishable from real data downstream, and the campaign has
    # no way to check that every month carries the same usable feature set.
    manifest = {
        "pickle": os.path.basename(out),
        "window": [str(start), str(end)],
        "n_features": len(features),
        "target": target,
        "rows_grid": stats["rows_grid"],
        "rows_kept": stats["rows_kept"],
        "absent_features": stats["absent"],
        "nan_frac": {pv: round(float(f), 4) for pv, f in stats["thin"].items()},
        "stale_frac_1h_24h": {
            pv: [round(f[0], 4), round(f[1], 4)] for pv, f in stats["stale"].items() if f[1] > 0.5
        },
        "max_stale": str(MAX_STALE) if MAX_STALE else None,
    }
    with open(out + ".manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    print(f"[pull] wrote {out}  {merged.shape[0]} rows x {merged.shape[1]} cols", flush=True)
    print(f"[pull] span {merged.index.min()} -> {merged.index.max()}", flush=True)
    print(f"[pull] GMD mean={merged[target].mean():.4f}  missing PVs={len(missing)}", flush=True)
    print(f"[pull] schema: {len(features)} features + target (constant across months)", flush=True)


if __name__ == "__main__":
    main()
