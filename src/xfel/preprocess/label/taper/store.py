"""Load snapshot data into tidy pandas frames.

One long, normalized representation pivoted on demand -- replaces the sparklines
wide-SQLite store (schema-as-data: one ADD COLUMN per PV, slow ingest).

    long snapshots.csv  ->  SnapshotStore  ->  .wide_values(pattern) / .series(pv)
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .constants import DEFAULT_SNAPSHOT_CSV, SNAPSHOT_COLUMNS

__all__ = ["SnapshotStore"]

_SQLITE_TABLE = "snapshots"
_MOVED = "moved"
_SPREAD = "spread"


def _sort_key(label: str) -> tuple[int, object]:
    """Order columns numerically when labels are ints, else lexically."""
    return (0, int(label)) if label.isdigit() else (1, label)


def _finalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce dtypes and guarantee ``moved`` (bool) and ``spread`` (float) columns."""
    # Both optional add-ons: legacy data predating them defaults to False / NaN.
    frame["nominal_time"] = pd.to_datetime(frame["nominal_time"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame["value"] = frame["value"].astype(float)
    if _MOVED in frame.columns:
        frame[_MOVED] = frame[_MOVED].astype(str).str.strip().str.lower().isin(("true", "1"))
    else:
        frame[_MOVED] = False
    if _SPREAD in frame.columns:
        frame[_SPREAD] = pd.to_numeric(frame[_SPREAD], errors="coerce")
    else:
        frame[_SPREAD] = float("nan")
    return frame.loc[:, [*SNAPSHOT_COLUMNS, _MOVED, _SPREAD]]


@dataclass(frozen=True)
class SnapshotStore:
    """Long-form snapshots: one row per (nominal_time, pv)."""

    frame: pd.DataFrame

    # --- constructors --------------------------------------------------------
    @classmethod
    def from_csv(cls, path: str | Path = DEFAULT_SNAPSHOT_CSV) -> "SnapshotStore":
        """Read the long snapshot CSV produced by ``python -m snapshots``."""
        frame = pd.read_csv(path)
        missing = set(SNAPSHOT_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{path} missing columns {sorted(missing)}")
        return cls(_finalize(frame))

    @classmethod
    def from_sqlite(cls, path: str | Path, *, table: str = _SQLITE_TABLE) -> "SnapshotStore":
        """Read the normalized single-table SQLite written by :meth:`write_sqlite`."""
        with sqlite3.connect(path) as connection:
            frame = pd.read_sql_query(f"SELECT * FROM {table}", connection)
        return cls(_finalize(frame))

    # --- reshaping -----------------------------------------------------------
    def _pivot(self, field: str) -> pd.DataFrame:
        wide = self.frame.pivot_table(
            index="nominal_time", columns="pv", values=field, aggfunc="first"
        )
        return wide.sort_index()

    def wide_values(self, pattern: re.Pattern[str], *, by_group: bool = True) -> pd.DataFrame:
        """Pivot to a ``time x column`` matrix of PVs fully matching ``pattern``.

        ``by_group`` labels columns by the pattern's first capture group, else the full PV.
        """
        return self._reshape(self._pivot("value"), pattern, by_group)

    def wide_timestamps(self, pattern: re.Pattern[str], *, by_group: bool = True) -> pd.DataFrame:
        """Same shape as :meth:`wide_values`, holding each sample's real time."""
        return self._reshape(self._pivot("timestamp"), pattern, by_group)

    def wide_moved(self, pattern: re.Pattern[str], *, by_group: bool = True) -> pd.DataFrame:
        """Boolean ``time x column`` frame: True where that PV moved in-window."""
        # Aggregate over an int view -- pivot_table silently drops raw bool value columns.
        ints = self.frame.assign(**{_MOVED: self.frame[_MOVED].astype(int)})
        wide = ints.pivot_table(
            index="nominal_time", columns="pv", values=_MOVED, aggfunc="max"
        ).sort_index()
        return self._reshape(wide, pattern, by_group).fillna(0).astype(bool)

    @staticmethod
    def _reshape(wide: pd.DataFrame, pattern: re.Pattern[str], by_group: bool) -> pd.DataFrame:
        labels: dict[str, str] = {}
        for pv in wide.columns:
            match = pattern.fullmatch(pv)
            if match is None:
                continue
            labels[pv] = match.group(1) if by_group else pv
        selected = wide.loc[:, list(labels)].rename(columns=labels)
        selected = selected.loc[:, sorted(selected.columns, key=_sort_key)]
        selected.columns.name = "Undulator" if by_group else "PV"
        selected.index.name = "nominal_time"
        return selected

    def series(self, pv: str) -> pd.Series:
        """Value time series for a single PV, indexed by nominal time."""
        rows = self.frame.loc[self.frame["pv"] == pv, ["nominal_time", "value"]]
        return rows.set_index("nominal_time")["value"].sort_index()

    def spread_series(self, pv: str) -> pd.Series:
        """Intra-bin fractional spread for a single PV, indexed by nominal time.

        ``NaN`` where unavailable (legacy data); callers treat NaN as 'unknown'.
        """
        rows = self.frame.loc[self.frame["pv"] == pv, ["nominal_time", _SPREAD]]
        return rows.set_index("nominal_time")[_SPREAD].sort_index()

    # --- persistence ---------------------------------------------------------
    def write_sqlite(self, path: str | Path, *, table: str = _SQLITE_TABLE) -> int:
        """Write one normalized long table (no wide mirror). Returns row count."""
        with sqlite3.connect(path) as connection:
            out = self.frame.copy()
            out["nominal_time"] = out["nominal_time"].astype(str)
            out["timestamp"] = out["timestamp"].astype(str)
            out.to_sql(table, connection, if_exists="replace", index=False)
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_pv_time ON {table} (pv, nominal_time)"
            )
        return len(self.frame)
