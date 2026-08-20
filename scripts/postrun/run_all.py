"""Everything you want to see after a run finishes, in one command.

    xa; python scripts/postrun/run_all.py --dir measurements/epoch_sweep/<tag>

WHAT IT DOES. Runs every reader that this dump has the data for, writes PNGs into the matching
plot directory, and prints one summary. Readers that need something the dump lacks are SKIPPED
WITH A REASON rather than crashing the batch -- a 20-epoch smoke test and a 10,000-epoch run
should both work here.

WHERE THE FIGURES GO. Derived from the dump path, not from where you happened to be standing:

    <root>/xfel-measurements/<family>/<tag>   ->   <root>/xfel-plots/<family>/<tag>
    <anything else>/<tag>                     ->   <anything else>/<tag>/plots

That convention is the whole point. Figures written next to raw values get mistaken for raw
values, and figures written to the working directory get lost. Override with ``--out``.

WHAT IT PRODUCES, one file per question:

    loss_curves.png                    does it overfit, and at which epoch
    loss_curves_zoom.png               the same over the early epochs, where the minimum is
    diagnostics.png                    HOW it is wrong: residuals, error over time, calibration
    epoch_sweep.png                    the learning curve beside the matched-freshness baselines
    <cell>_agreement_parity.png        predicted vs measured
    <cell>_agreement_timeseries.png    truth and prediction over time, with residuals

The agreement figures are named per cell even when there is only one, because an arm-B dump has
two and a shared name would silently overwrite one with the other. One naming scheme for both
dump shapes beats a prettier name that only works for half of them.

⚠ PNG, NOT PDF. ``plot_epoch_sweep`` defaults to PDF because it was written for a report; here it
is one figure among six and it should open the same way as the rest.

⚠ THIS RUNS NO COMPUTE AND MUTATES NOTHING. Every figure is a pure function of the dump, so it is
safe to re-run, and re-running is how you pick up a reader fix without touching the cluster.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

REPO = Path(__file__).resolve().parents[2]
READERS = REPO / "scripts" / "readers"
sys.path.insert(0, str(REPO / "src"))

#: (reader stem, output filename, extra argv, artifact the dump must carry).
#: ``None`` means the reader needs nothing beyond the dump itself.
STEPS: tuple[tuple[str, str, tuple[str, ...], str | None], ...] = (
    ("plot_loss_curves", "loss_curves.png", ("--zoom", "200"), "train_loss"),
    ("plot_diagnostics", "diagnostics.png", (), "residual"),
    ("plot_agreement", "", (), "residual"),  # writes its own per-cell names into --out
    ("plot_epoch_sweep", "epoch_sweep.png", (), "residual"),
)


def load_reader(stem: str) -> ModuleType:
    """Import ``scripts/readers/<stem>.py`` under a private name."""
    path = READERS / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"_postrun_{stem}", path)
    if spec is None or spec.loader is None:  # pragma: no cover -- path was just stat'ed
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # before exec: dataclasses resolve types through sys.modules
    spec.loader.exec_module(module)
    return module


def plot_dir_for(dump: Path) -> Path:
    """The figure directory this dump's figures belong in.

    ``xfel-measurements`` anywhere in the path is swapped for ``xfel-plots``, preserving the
    ``<family>/<tag>`` tail. Anything else gets a ``plots/`` subdirectory, so a dump in an
    unfamiliar layout still keeps its figures separate from its raw values.
    """
    parts = list(dump.resolve().parts)
    for i, part in enumerate(parts):
        if part == "xfel-measurements":
            parts[i] = "xfel-plots"
            return Path(*parts)
        if part == "measurements":  # the cluster's own layout
            parts[i] = "plots"
            return Path(*parts)
    return dump.resolve() / "plots"


def artifact_names(dump: Path) -> set[str]:
    """Every artifact name in the manifest, for the skip checks below."""
    stage = dump / "train" if (dump / "train").is_dir() else dump
    manifest_path = stage / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"no manifest.json under {dump} -- is that a measurement dump?")
    manifest = json.loads(manifest_path.read_text())
    return {str(a.get("name", "")) for a in manifest.get("artifacts", [])}


def summarise(dump: Path) -> None:
    """The handful of numbers worth seeing before any figure."""
    stage = dump / "train" if (dump / "train").is_dir() else dump
    doc = json.loads((stage / "scalars.json").read_text())
    s: dict[str, Any] = doc.get("scalars", {})
    p: dict[str, Any] = doc.get("provenance", {})

    print("=" * 78)
    print(f"POST-RUN   {dump.name}")
    print("=" * 78)
    cell = p.get("cell") or s.get("cells") or p.get("cells") or "single-cell"
    print(f"  cell           : {cell}")
    print(f"  epochs         : {s.get('epochs', p.get('recipe_epochs', '?'))}")
    if "best_epoch" in p or "best_epoch" in s:
        print(f"  best epoch     : {p.get('best_epoch', s.get('best_epoch'))}")
    print(f"  weights        : {p.get('weights_reported', '?')}")
    print(f"  curve scored on: {str(p.get('eval_split', '?')).upper()}")
    # n_val lives in provenance on the single-cell path and in scalars on the arm-B path.
    counts = {**p, **s}
    rows = [
        f"{lab} {counts[k]:,}"
        for k, lab in (("n_train", "train"), ("n_val", "val"), ("n_test", "test"))
        if isinstance(counts.get(k), int)
    ]
    if rows:
        print(f"  rows           : {'  '.join(rows)}")
    for key, label in (("test_rmse", "test RMSE"), ("baseline_rmse", "train-mean baseline")):
        if key in s:
            print(f"  {label:<15}: {s[key]:.5f}")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True, help="measurement dump root (contains train/)")
    ap.add_argument("--out", default=None, help="figure directory (default: the matching plot dir)")
    ap.add_argument("--only", default=None, help="run one reader by stem, e.g. plot_diagnostics")
    ap.add_argument("--quiet", action="store_true", help="figures only, skip the readers' tables")
    args = ap.parse_args(argv)

    dump = Path(args.dir)
    if not dump.exists():
        raise SystemExit(f"{dump} does not exist")
    out_dir = Path(args.out) if args.out else plot_dir_for(dump)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate the dump BEFORE reading scalars.json: an empty directory should say "not a
    # measurement dump", not raise FileNotFoundError from three frames down.
    have = artifact_names(dump)
    summarise(dump)
    print(f"  figures -> {out_dir}\n")
    ran: list[str] = []
    skipped: list[tuple[str, str]] = []
    failed: list[tuple[str, str]] = []

    for stem, filename, extra, needs in STEPS:
        if args.only and stem != args.only:
            continue
        if needs and not any(needs in name for name in have):
            skipped.append((stem, f"dump has no {needs!r} artifact"))
            continue

        argv_reader = ["--dir", str(dump)]
        argv_reader += ["--out", str(out_dir / filename)] if filename else ["--out", str(out_dir)]
        argv_reader += list(extra)

        print("-" * 78)
        print(f"  {stem}")
        print("-" * 78)
        try:
            reader = load_reader(stem)
            if args.quiet:
                import contextlib
                import io

                with contextlib.redirect_stdout(io.StringIO()):
                    reader.main(argv_reader)
                print("  (tables suppressed by --quiet)")
            else:
                reader.main(argv_reader)
            ran.append(stem)
        except SystemExit as exc:  # a reader refusing a dump it cannot read is not a crash
            skipped.append((stem, str(exc)))
            print(f"  SKIPPED: {exc}")
        except Exception as exc:  # noqa: BLE001 -- one bad reader must not lose the others
            failed.append((stem, f"{type(exc).__name__}: {exc}"))
            print(f"  FAILED: {type(exc).__name__}: {exc}")
            traceback.print_exc(limit=3)
        print()

    print("=" * 78)
    print(f"  ran {len(ran)}   skipped {len(skipped)}   failed {len(failed)}")
    for stem, why in skipped:
        print(f"    skip  {stem}: {why}")
    for stem, why in failed:
        print(f"    FAIL  {stem}: {why}")
    written = sorted(p.name for p in out_dir.glob("*.png"))
    print(f"\n  {len(written)} figure(s) in {out_dir}")
    for name in written:
        print(f"    {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
