"""Tier B census: DELIVERED 1 Hz archiver rows per (mode x machine).

Tier A counts *booked* shifts; this counts what actually exists -- every archiver row
joined to its scheduled shift (same interval-join as Tier A) and gated on delivery (FEE
gas-detector above a floor). Reports n_total / n_delivered / n_unscheduled so "scheduled
but never lased" stays visible. HXR-only until an SXR pull lands -- the empty SXR cells
are themselves the argument for pulling it. Runs on iana only (/sdf not mounted on login
nodes); ``--noise-floor`` is provisional -- confirm with David Cesar / Zihan.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ...core import paths
from ...preprocess.features import target_for
from .common import Event, assign_event, calendar_csv_for, load_events, write_rows_csv

# S3DF default now resolves via xfel.core.paths (env $XFEL_CENSUS_DATASET overridable), matching
# how calendar/output dirs already resolve; same value when the env var is unset.

GDET_TARGET = target_for("HXR")
UNSCHEDULED = "__unscheduled__"


@dataclass
class RowCounts:
    """Delivered/total row tallies for one ``(mode, machine)`` cell."""

    n_total: int = 0
    n_delivered: int = 0


def tally_rows(
    epochs: list[float],
    delivered: list[bool],
    events: list[Event],
) -> dict[tuple[str, str], RowCounts]:
    """Assign each row to its scheduled cell and tally total/delivered counts.

    pandas-free so the join logic is unit-tested on this laptop, identical to the cluster.
    """
    cells: dict[tuple[str, str], RowCounts] = defaultdict(RowCounts)
    for epoch, is_delivered in zip(epochs, delivered):
        event = assign_event(events, epoch)
        key = (event.mode or "unlabeled", event.machine) if event else (UNSCHEDULED, "unknown")
        cell = cells[key]
        cell.n_total += 1
        if is_delivered:
            cell.n_delivered += 1
    return cells


def _month_epochs_delivered(path, gdet_col: str, floor: float):
    """Read one archiver ``.pkl`` -> (epochs[s], delivered[bool]). pandas-local."""
    import pandas as pd  # local import: only Tier B needs pandas / the cluster

    frame = pd.read_pickle(path)
    index = frame.index
    if index.tz is None:
        raise ValueError(f"{path.name}: index is tz-naive; expected tz-aware US/Pacific")
    # astype("int64")/1e9 assumes ns resolution -> 1000x off on a us/s index (as in
    # xfel.preprocess.label.fuse._index_epochs). Timedelta division is unit-safe.
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    epochs = ((index.tz_convert("UTC") - epoch) / pd.Timedelta(seconds=1)).tolist()
    if gdet_col not in frame.columns:
        raise ValueError(f"{path.name}: missing target column {gdet_col!r}")
    delivered = (pd.to_numeric(frame[gdet_col], errors="coerce") > floor).fillna(False)
    return epochs, delivered.tolist()


def run(
    dataset_dir: Path,
    calendar_csv: Path,
    line: str,
    glob: str,
    gdet_col: str,
    floor: float,
) -> tuple[dict[tuple[str, str], RowCounts], list[str]]:
    """Tally every matching monthly ``.pkl`` against ``line``'s calendar events."""
    events = load_events(calendar_csv, line)
    totals: dict[tuple[str, str], RowCounts] = defaultdict(RowCounts)
    logs: list[str] = [f"loaded {len(events)} {line} calendar events from {calendar_csv.name}"]

    months = sorted(dataset_dir.glob(glob))
    if not months:
        logs.append(f"! no files match {glob} in {dataset_dir}")
        return totals, logs

    for path in months:
        try:
            epochs, delivered = _month_epochs_delivered(path, gdet_col, floor)
        except Exception as exc:  # noqa: BLE001 - report and skip a bad month, don't abort
            logs.append(f"! {path.name}: {exc}")
            continue
        cells = tally_rows(epochs, delivered, events)
        for key, cell in cells.items():
            totals[key].n_total += cell.n_total
            totals[key].n_delivered += cell.n_delivered
        logs.append(f"  {path.name}: {len(epochs):>7,} rows")
    return totals, logs


def write_csv(totals: dict[tuple[str, str], RowCounts], line: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["line", "mode", "machine", "n_total", "n_delivered", "delivered_frac"]
    rows = []
    for (mode, machine), cell in sorted(totals.items()):
        frac = cell.n_delivered / cell.n_total if cell.n_total else 0.0
        rows.append([line, mode, machine, cell.n_total, cell.n_delivered, round(frac, 4)])
    write_rows_csv(out_path, header, rows)


def _print_report(
    totals: dict[tuple[str, str], RowCounts], line: str, logs: list[str], *, target: str
) -> None:
    print("\n".join(logs))
    print("\n" + "=" * 78)
    print(f"TIER B -- DELIVERED archiver-row census  (line: {line})")
    print("=" * 78)
    print(f"\n{'mode':<16}{'machine':<9}{'n_total':>12}{'n_delivered':>13}{'deliv %':>9}")
    print("-" * 59)
    for (mode, machine), cell in sorted(totals.items()):
        frac = 100 * cell.n_delivered / cell.n_total if cell.n_total else 0.0
        print(f"{mode:<16}{machine:<9}{cell.n_total:>12,}{cell.n_delivered:>13,}{frac:>8.1f}%")
    print(
        f"\nn_delivered gates on {target} > floor -- confirm the true floor with David Cesar/Zihan."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset-dir", type=Path, default=paths.census_dataset_dir())
    parser.add_argument(
        "--calendar-csv",
        type=Path,
        default=None,
        help="classified calendar CSV (default: cleaned/<line>_classified_all.csv)",
    )
    parser.add_argument("--line", default="HXR", choices=["HXR", "SXR"])
    parser.add_argument("--glob", default=None, help="pkl glob (default: <line>_archiver_*.pkl)")
    # Default follows --line (HXR gas detector / SXR GMD) unless overridden.
    parser.add_argument("--gdet-col", default=None)
    parser.add_argument(
        "--noise-floor",
        type=float,
        default=0.05,
        help="FEE mJ above which a row counts as delivered (provisional)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    calendar_csv = args.calendar_csv or calendar_csv_for(paths.calendar_dir(), args.line)
    glob = args.glob or f"{args.line.lower()}_archiver_*.pkl"
    gdet_col = args.gdet_col or target_for(args.line)
    out = args.out or (paths.census_out() / f"archiver_census_{args.line.lower()}.csv")

    if not args.dataset_dir.exists():
        print(
            f"error: dataset dir not found: {args.dataset_dir}\n"
            "       Tier B runs on `iana` only (/sdf/data is not mounted on login nodes).",
            file=sys.stderr,
        )
        return 2
    if not calendar_csv.exists():
        print(f"error: calendar CSV not found: {calendar_csv}", file=sys.stderr)
        return 2

    totals, logs = run(args.dataset_dir, calendar_csv, args.line, glob, gdet_col, args.noise_floor)
    _print_report(totals, args.line, logs, target=gdet_col)
    if totals:
        write_csv(totals, args.line, out)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
