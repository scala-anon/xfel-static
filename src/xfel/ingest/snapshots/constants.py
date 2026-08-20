"""Run-to-run invariants for the snapshot fetcher (per-run values live in config)."""

from __future__ import annotations

from ...core.beamlines import DEFAULT_LINE

# Column names are the contract downstream `taper.SnapshotStore.from_csv` reads by name.
OUTPUT_HEADER = ["nominal_time", "pv", "timestamp", "value", "moved", "spread"]

# Follows beamlines.DEFAULT_LINE so the fetch can't disagree with the analysis.
DEFAULT_PVS_CSV = DEFAULT_LINE.pvs_csv
DEFAULT_OUT_CSV = "snapshots.csv"
