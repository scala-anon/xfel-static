#!/usr/bin/env python3
"""Inspect a BSAS h5 file to decide if it can source features/target/mode labels.

Run on S3DF where /sdf is mounted:

    python3 inspect_bsas_h5.py /sdf/data/ad/store/bsas/nc/2024/06/10/<file>.h5

Answers three questions the labeling plan hinges on:
  1. Is the GDET pulse-energy target present? (feature/target source viable)
  2. Are the slow MPS mode-recon PVs present? (mode labels directly from BSAS)
  3. What is the time cadence / row count? (per-shot vs binned)

If (2) is empty, BSAS still upgrades features+target but the mode PVs must come from a
meme re-pull (scripts/data/repull_mode_pvs.py) merged onto the BSAS timeline. Restrict any
glob to 202* -- pre-2020 data is corrupted by the 2019 rebuild / PV renames.
"""

from __future__ import annotations

import sys

import h5py

# Substrings that flag the PVs we care about (device state, not the lossy *_MODE mbbi).
TARGET = ["GDET:FEE1:241:ENRC", "GMD", "milliJoulesPerPulse"]
HXR_MODE = ["XTAL:UNDH:2850", "BEND:UNDH:2810", "BEND:DMPH:400:INTOL", "HXRSS_MODE"]
SXR_MODE = ["MIRR:UNDS:35", "SLIT:UNDS:3555", "BEND:UNDS:3510", "SXRSS_MODE"]


def _all_keys(f: h5py.File) -> list[str]:
    keys: list[str] = []
    f.visit(keys.append)
    # BSAS often also carries PV names as dataset attrs / a names table; surface both.
    for k in list(keys):
        obj = f[k]
        if isinstance(obj, h5py.Dataset) and obj.dtype.kind in ("S", "O") and obj.size < 5000:
            try:
                keys += [v.decode() if isinstance(v, bytes) else str(v) for v in obj[()].ravel()]
            except Exception:
                pass
    return keys


def _hits(keys: list[str], needles: list[str]) -> dict[str, list[str]]:
    return {n: sorted({k for k in keys if n in k}) for n in needles}


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    path = sys.argv[1]
    with h5py.File(path, "r") as f:
        keys = _all_keys(f)
        print(f"{path}\n  {len(keys)} keys/names\n")
        for label, needles in [("TARGET", TARGET), ("HXR mode", HXR_MODE), ("SXR mode", SXR_MODE)]:
            found = _hits(keys, needles)
            n = sum(len(v) for v in found.values())
            print(f"[{label}] {n} match(es)")
            for needle, matches in found.items():
                if matches:
                    print(f"    {needle}: {matches[:6]}")
        # Cadence: first time-like dataset
        for k in keys:
            if isinstance(f.get(k), h5py.Dataset) and ("time" in k.lower() or "ts" in k.lower()):
                d = f[k]
                print(f"\n[cadence] {k}: shape={d.shape} dtype={d.dtype}")
                break


if __name__ == "__main__":
    main()
