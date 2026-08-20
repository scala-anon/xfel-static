"""Shared cell spelling, NC/SC parsing, and interval-join for the data census.

Stdlib-only on purpose: Tier B imports the *same* interval-join as Tier A so the
"which mode was scheduled at time t" rule is identical on both sides (pandas lives only in
:mod:`census.archiver_census`, which hands the raw epoch index to :func:`assign_event`).
"""

from __future__ import annotations

import bisect
import csv
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final

from xfel.core.beamlines import LINES
from xfel.core.modes import MODES

__all__ = [
    "LINES",
    "MODES",
    "MACHINES",
    "Event",
    "machine_of",
    "iso_epoch",
    "read_rows",
    "load_events",
    "assign_event",
    "write_rows_csv",
    "calendar_csv_for",
]

# NC = normal-conducting (Cu, LCLS-I), SC = superconducting (LCLS-II); read off the tag prefix.
MACHINES: Final[tuple[str, ...]] = ("NC", "SC", "unknown")


_MACHINE_RE: Final[re.Pattern[str]] = re.compile(r"\s*(NC|SC)\b", re.IGNORECASE)


def machine_of(calendar_tag: str | None) -> str:
    """Parse the ``NC``/``SC`` prefix of a calendar tag (``"NC-TMO"``); ``"unknown"`` if absent.

    ``"unknown"`` rather than dropping so blank/free-text tags are still counted.
    """
    if not calendar_tag:
        return "unknown"
    match = _MACHINE_RE.match(calendar_tag)
    return match.group(1).upper() if match else "unknown"


def iso_epoch(stamp: str) -> float:
    """Parse an ISO-8601 timestamp (offset or ``Z``) to POSIX seconds (UTC).

    Normalised to one epoch axis so durations and interval tests are timezone-agnostic.
    """
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


@dataclass(frozen=True, order=True)
class Event:
    """One scheduled program shift (``start``/``end`` POSIX seconds UTC).

    ``order=True`` with ``start`` first sorts events chronologically, which
    :func:`assign_event` relies on for its bisect.
    """

    start: float
    end: float
    mode: str
    machine: str
    line: str


def read_rows(csv_path: str | Path) -> list[dict[str, str]]:
    """Read a classified calendar CSV into whitespace-normalized dict rows.

    The SXR export is fixed-width-padded (``" primary_class "`` headers); stripping keys and
    values here -- the one place all readers go through -- stops exact-key reads dropping ~2k
    SXR rows.
    """
    with open(csv_path, newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            {
                (key.strip() if key else key): (val.strip() if isinstance(val, str) else val)
                for key, val in row.items()
            }
            for row in reader
        ]


def load_events(csv_path: str | Path, line: str) -> list[Event]:
    """Load a classified calendar CSV into ``start``-sorted :class:`Event` rows (``line`` labels each).

    Only empty/unparseable ``start``/``end`` rows are skipped, so the caller can compare
    ``len`` against the file's line count.
    """
    events: list[Event] = []
    for row in read_rows(csv_path):
        start_raw, end_raw = row.get("start"), row.get("end")
        if not start_raw or not end_raw:
            continue
        try:
            start, end = iso_epoch(start_raw), iso_epoch(end_raw)
        except ValueError:
            continue
        events.append(
            Event(
                start=start,
                end=end,
                mode=(row.get("primary_class") or "").strip(),
                machine=machine_of(row.get("calendar")),
                line=line,
            )
        )
    events.sort()
    return events


def assign_event(events: list[Event], epoch: float) -> Event | None:
    """Return the scheduled event covering ``epoch`` (POSIX s), or ``None`` (``events`` sorted by start).

    Bisect + walk back tolerates overlapping shifts without assuming a strict timeline partition;
    a gap yields ``None`` (caller counts those as ``unscheduled``, not forced into a mode).
    """
    if not events:
        return None
    # inf-end probe sorts after every real event with start == epoch, so idx is the last
    # event with start <= epoch (boundary-inclusive on the start side).
    probe = Event(epoch, float("inf"), "￿", "￿", "￿")
    idx = bisect.bisect_right(events, probe) - 1
    while idx >= 0 and events[idx].start <= epoch:
        if epoch < events[idx].end:
            return events[idx]
        idx -= 1
    return None


def write_rows_csv(out_path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    """Write ``header`` then ``rows`` to ``out_path`` as CSV (the one shared writer)."""
    with open(out_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def calendar_csv_for(calendar_dir: str | Path, line: str) -> Path:
    """The classified calendar CSV path for ``line`` under ``calendar_dir``."""
    return Path(calendar_dir) / f"{line.lower()}_classified_all.csv"
