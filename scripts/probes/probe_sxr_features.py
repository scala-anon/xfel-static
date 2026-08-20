#!/usr/bin/env python3
"""Discover + verify the soft-line (SXR) PVs that will become FEATURE_SETS["SXR"].

Background (see the ``sxr-two-pv-collections`` memory / ``features.py`` scaffold):
there are TWO PV collections and they must not be conflated.

  1. ``config/pvs_sxr.csv`` (parser repo)  = the MODE-LABELING subset (undulator
     KAct + dump). Already correct -- leave it alone.
  2. ``FEATURE_SETS["SXR"]`` (xfel/preprocess/features.py) = the full MODEL INPUT.
     UNASSERTED. HXR gets its feature columns from Zihan's pre-existing archiver
     dataset; SXR has no such dataset, so its feature list drives a *fresh* pull and
     must be asserted from PVs that actually EXIST and are ARCHIVED on the soft line.

The line-invariant groups (rf_ampls/rf_phases/vcc_profile/blen/bcharge + IN20/SOLN/
LI21-LI30 injector-linac quads) are reused VERBATIM from the HXR set -- they are
already known-good (they populate Zihan's HXR corpus), so this probe does NOT re-check
them. It only discovers the UNKNOWN soft-line equivalents of the hard-specific groups:

    QUAD:{CLTH->CLTS, BSYH->BSYS, LTUH->LTUS, UNDH->UNDS, DMPH->DMPS}
    XCOR:UNDH -> XCOR:UNDS      YCOR:UNDH -> YCOR:UNDS
    PHAS:UNDH -> PHAS:UNDS      (phase shifters)
    USEG:UNDS:*:KAct           (soft undulator K -- native KAct, NOT GapAct)
    BEND:DMPS:400:BACT         (soft dump energy)
    + the SXR photon-energy PV  (soft analog of HXR's SIOC:SYS0:ML00:AO627 -- unknown)

Strategy: enumerate each soft prefix via the LCLS name service (``meme.names``) with a
``%`` wildcard -- the enumeration IS the discovery, so we never hand-guess segment
numbers -- then confirm each hit is archived by fetching a one-day ``firstSample_900``
window in an SXR-era year. Emits a CSV the next session turns into FEATURE_SETS["SXR"].

Runs on dev-epicsgw ONLY (meme is site-only, not in xfel_venv). Same env as
``repull_mode_pvs.py`` / the March HXR pull:

    ssh dev-epics                                        # -> dev-epicsgw
    sourceepics                                          # meme 1.1.2 + pandas rhel7 env
    python probe_sxr_features.py \
        --out /sdf/group/cds/sw/epics/users/mamais/data_samples/sxr_feature_probe.csv

Then land the CSV on /sdf and read it on iana. Pre-2020 windows are avoided (2019 line
rebuild renamed PVs -> partial corruption; mirrors MIN_PULL_DATE in xfel.core.config.schema).
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone

# Segment offsets on the soft undulator line (per-cell device positions). USEG (the
# undulator segment itself) sits at x50; the interspersed diagnostics QUAD/XCOR/YCOR at
# x80; the phase shifters PHAS at x70. Probed as EXACT ranges (below) rather than via the
# name service because meme.names proved BINARY-FLAKY -- it returned full lists one run
# and 0 matches the next, so its counts can't be trusted. The archiver query IS the
# authoritative existence test (a missing PV returns "was not found in the archiver").
_UNDS_DIAG_SEGS = tuple(range(2680, 4781, 100))  # 2680..4780 -> QUAD/XCOR/YCOR:UNDS
_UNDS_PHAS_SEGS = tuple(range(2670, 4771, 100))  # 2670..4770 -> PHAS:UNDS (one seen @4270)
_UNDS_USEG_SEGS = tuple(range(2150, 4751, 100))  # 2150..4750 -> USEG:UNDS (K value)

# Non-undulator-aligned soft matching quads (CLTS/BSYS/LTUS): their numbers are NOT
# derivable from a segment grid, so these come from the one cooperative name-service
# enumeration (kept as an EXACT list here so the run no longer depends on it firing).
_CLTS_SEGS = (420, 450, 470, 500, 510, 530, 540, 570, 590, 620)
_BSYS_SEGS = (820, 865)
_LTUS_SEGS = (665, 720, 730, 740, 750, 760, 780)

# Name-service enumeration kept ONLY as a discovery cross-check -- if it fires and finds a
# PV our exact ranges miss, we still catch it (deduped against EXACT_PVS in main).
SOFT_PATTERNS: dict[str, str] = {
    "enum_clts": "QUAD:CLTS:%:BACT",
    "enum_bsys": "QUAD:BSYS:%:BACT",
    "enum_ltus": "QUAD:LTUS:%:BACT",
    "enum_quad_unds": "QUAD:UNDS:%:BACT",
    "enum_corr_x": "XCOR:UNDS:%:BACT",
    "enum_corr_y": "YCOR:UNDS:%:BACT",
    "enum_shifter": "PHAS:UNDS:%:GapAct",
}

# Exact PVs probed directly against the archiver -- the authoritative source of truth.
EXACT_PVS: dict[str, list[str]] = {
    "quad_clts": [f"QUAD:CLTS:{s}:BACT" for s in _CLTS_SEGS],
    "quad_bsys": [f"QUAD:BSYS:{s}:BACT" for s in _BSYS_SEGS],
    "quad_ltus": [f"QUAD:LTUS:{s}:BACT" for s in _LTUS_SEGS],
    "quad_unds": [f"QUAD:UNDS:{s}:BACT" for s in _UNDS_DIAG_SEGS],
    "unds_corr_x": [f"XCOR:UNDS:{s}:BACT" for s in _UNDS_DIAG_SEGS],
    "unds_corr_y": [f"YCOR:UNDS:{s}:BACT" for s in _UNDS_DIAG_SEGS],
    "unds_shifter": [f"PHAS:UNDS:{s}:GapAct" for s in _UNDS_PHAS_SEGS],
    "unds_gap": [f"USEG:UNDS:{s}:KAct" for s in _UNDS_USEG_SEGS],
    "sxr_energy": ["BEND:DMPS:400:BACT"],  # soft dump field -> beam energy
}

# Candidate SXR photon-energy readbacks (HXR uses SIOC:SYS0:ML00:AO627). We don't know
# the soft analog -- probe a few plausible SIOC calc records; whichever is archived +
# non-constant wins. Extend this list if all miss (then fall back to caget on dev).
SXR_ENERGY_CANDIDATES: list[str] = [
    "SIOC:SYS0:ML00:AO628",
    "SIOC:SYS0:ML00:AO629",
    "SIOC:SYS0:ML00:AO547",  # SXR photon energy eV (seen in some LCLS configs)
]

# SXR-era probe years (post-rebuild; the LCLS-II soft line ran these). One-day March
# window per year, same as probe_archive.py.
PROBE_YEARS: tuple[int, ...] = (2022, 2024)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python probe_sxr_features.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--out",
        default="sxr_feature_probe.csv",
        help="CSV report path (land on /sdf). default: ./sxr_feature_probe.csv",
    )
    p.add_argument(
        "--protocol",
        default="HTTP",
        choices=["PVA", "HTTP"],
        help="MEME transport for the archival check. default: HTTP (REST appliance; "
        "avoids the PVA 'hist' name-resolution collision on dev nodes)",
    )
    p.add_argument(
        "--timeout", type=float, default=60.0, help="per-request timeout (s). default: 60"
    )
    p.add_argument(
        "--max-per-group",
        type=int,
        default=0,
        help="cap enumerated PVs probed per group (0 = no cap; the archival check is the "
        "slow part, so cap while smoke-testing). default: 0",
    )
    return p.parse_args(argv)


def enumerate_pvs(pattern: str) -> tuple[list[str], str]:
    """Return (sorted PV names matching ``pattern``, note) via the LCLS name service."""
    try:
        import meme.names  # noqa: PLC0415  (site-only)
    except ImportError as exc:  # pragma: no cover -- off-site
        return [], f"meme.names unavailable: {exc}"
    try:
        names = meme.names.list_pvs(pattern)
    except Exception as exc:  # noqa: BLE001 -- report, don't crash the whole sweep
        return [], f"list_pvs error: {exc}"
    return sorted(names), f"{len(names)} match {pattern}"


def is_archived(pv: str, year: int, protocol: str, timeout: float) -> tuple[bool, str]:
    """True + short note if ``pv`` has an archived sample in a one-day window in ``year``."""
    import meme.archive  # noqa: PLC0415  (site-only)

    query = f"firstSample_900({pv})"
    start = datetime(year, 3, 1, tzinfo=timezone.utc)
    end = datetime(year, 3, 2, tzinfo=timezone.utc)
    try:
        data = meme.archive.get(
            query, from_time=start, to_time=end, protocol=protocol, timeout=timeout
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"ERR {str(exc)[:60]}"
    text = str(data)
    # A dead PV returns an empty/degenerate payload; a live one carries samples. The
    # firstSample_900 wrapper yields a dict/record with values -- a bare empty/None
    # payload stringifies short, so length is a robust "has data" proxy across the
    # PVA/HTTP payload shapes.
    ok = bool(data) and len(text) > 40
    return ok, (f"OK {text[:50]}" if ok else f"empty {text[:50]}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Build the full work list: (group, pv, enumeration_note).
    work: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    # Exact archiver probes first -- the authoritative source. Everything else only adds
    # PVs these lists don't already cover.
    for group, pvs in EXACT_PVS.items():
        for pv in pvs:
            if pv not in seen:
                seen.add(pv)
                work.append((group, pv, "exact"))
    for pv in SXR_ENERGY_CANDIDATES:
        if pv not in seen:
            seen.add(pv)
            work.append(("sxr_energy_candidate", pv, "candidate"))

    # Name-service enumeration as a discovery cross-check: probe only NEW PVs (flaky, so
    # it may return the full set, a subset, or nothing -- deduped so it can only add).
    for group, pattern in SOFT_PATTERNS.items():
        pvs, note = enumerate_pvs(pattern)
        print(f"[enumerate] {group:14} {note}", file=sys.stderr)
        if args.max_per_group > 0:
            pvs = pvs[: args.max_per_group]
        for pv in pvs:
            if pv not in seen:
                seen.add(pv)
                work.append((f"{group}_new", pv, note))

    if not work:
        print(
            "No PVs to probe -- is meme.names available? Run under `sourceepics` on dev-epicsgw.",
            file=sys.stderr,
        )
        return 2

    print(
        f"Probing {len(work)} PVs x {len(PROBE_YEARS)} windows "
        f"(proto={args.protocol}) -> {args.out}",
        file=sys.stderr,
    )

    year_cols = [f"archived_{y}" for y in PROBE_YEARS]
    n_ok = 0
    with open(args.out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group", "pv", "enum_note", *year_cols, "detail"])
        for group, pv, enum_note in work:
            flags: list[str] = []
            details: list[str] = []
            for year in PROBE_YEARS:
                ok, note = is_archived(pv, year, args.protocol, args.timeout)
                flags.append("Y" if ok else "n")
                details.append(f"{year}:{note}")
            if "Y" in flags:
                n_ok += 1
            writer.writerow([group, pv, enum_note, *flags, " | ".join(details)])
            print(f"  {group:20} {pv:28} {' '.join(flags)}")

    print(
        f"\nDone. {n_ok}/{len(work)} PVs archived in >=1 window. Report -> {args.out}\n"
        "Next: keep the 'Y' rows, assert FEATURE_SETS['SXR'] = [*invariant groups, "
        "*these], and drop the scaffold note in features.py.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
