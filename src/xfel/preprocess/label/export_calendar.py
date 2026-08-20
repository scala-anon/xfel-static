"""Regenerate a classified calendar CSV from a raw program-calendar pull.

Committed, reproducible replacement for a lost one-off script. Writes fully-quoted
CSV -- the original SXR export used unescaped commas and collapsed XLEAP 220 -> 107.
Line-agnostic (HXR or SXR). Run::

    python -m xfel.preprocess.label.export_calendar sxr            # -> cleaned/sxr_classified_all.csv
    python -m xfel.preprocess.label.export_calendar hxr --no-write # classify + report only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Final

from ...core import paths
from .calendar import classify_row

# Matches the clean HXR export exactly so both classified CSVs stay drop-in for the census reader.
COLUMNS: Final[tuple[str, ...]] = (
    "start",
    "end",
    "program_name",
    "description",
    "energy_note",
    "config",
    "calendar",
    "tags",
    "primary_class",
    "all_flags",
    "ambiguous",
    "url",
)

# Raw-pull key for the ``energy_note`` column (the only key whose name differs).
_NOTE_KEY: Final[str] = "note"


def _tags_str(value: Any) -> str:
    """Serialize the raw ``tags`` field (a list, or null) to a ``;``-joined str."""
    if isinstance(value, list):
        return ";".join(str(tag) for tag in value)
    return value or ""


def _row_from_event(event: dict[str, Any]) -> dict[str, str]:
    """Map one raw calendar event to a fully-classified output row (all strings)."""
    # None fields -> "" so the CSV never carries the literal "None".
    text_row = {
        "program_name": event.get("program_name") or "",
        "description": event.get("description") or "",
        "energy_note": event.get(_NOTE_KEY) or "",
        "config": event.get("config") or "",
        "tags": _tags_str(event.get("tags")),
    }
    label = classify_row(text_row)
    return {
        "start": event.get("start") or "",
        "end": event.get("end") or "",
        "program_name": text_row["program_name"],
        "description": text_row["description"],
        "energy_note": text_row["energy_note"],
        "config": text_row["config"],
        "calendar": event.get("calendar") or "",
        "tags": text_row["tags"],
        "primary_class": label.primary_class,
        "all_flags": label.all_flags,
        "ambiguous": str(label.ambiguous),
        "url": event.get("url") or "",
    }


def classify_pull(raw_path: str | Path) -> list[dict[str, str]]:
    """Read a raw calendar pull and return classified rows in :data:`COLUMNS` order."""
    with open(raw_path, encoding="utf-8") as handle:
        events = json.load(handle)
    return [_row_from_event(event) for event in events]


def write_csv(rows: list[dict[str, str]], out_path: str | Path) -> None:
    """Write classified rows with full quoting so embedded commas never misalign."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS), quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: list[dict[str, str]]) -> str:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["primary_class"]] = counts.get(row["primary_class"], 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    body = "\n".join(f"  {mode:<16}{n:>6}" for mode, n in ordered)
    return f"{len(rows)} rows -- primary_class counts:\n{body}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("line", choices=("hxr", "sxr"), help="which line's pull to classify")
    parser.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="raw pull JSON (default: <data_root>/.../raw/<line>.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output CSV (default: <data_root>/.../cleaned/<line>_classified_all.csv)",
    )
    parser.add_argument(
        "--no-write", action="store_true", help="classify + report only, do not write"
    )
    args = parser.parse_args(argv)

    raw_path = args.raw or (paths.raw_calendar_dir() / f"{args.line}.json")
    out_path = args.out or (paths.calendar_dir() / f"{args.line}_classified_all.csv")
    if not raw_path.exists():
        print(f"error: raw pull not found: {raw_path}", file=sys.stderr)
        return 2

    rows = classify_pull(raw_path)
    print(_summary(rows))
    if not args.no_write:
        write_csv(rows, out_path)
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
