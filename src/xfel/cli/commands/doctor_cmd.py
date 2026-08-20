"""``xfel doctor`` -- preflight cuda / data paths / calendar before a long run."""

from __future__ import annotations

import argparse

from xfel.cli.args import _add_run_args, _resolve

__all__ = ["_doctor_cmd"]


def _doctor_cmd(argv: list[str]) -> int:
    """Preflight the cuda / data-path / calendar prerequisites for a recipe."""
    parser = argparse.ArgumentParser(prog="xfel doctor")
    _add_run_args(
        parser, recipe_required=False, allow_cell=True, add_calendar_csv=False, add_plots=False
    )
    parser.add_argument(
        "--probe-archiver",
        action="store_true",
        help="live MEME fetch to test source=archiver reachability from this host (network)",
    )
    args = parser.parse_args(argv)
    from xfel.doctor import run_doctor

    _meta, cfg, cells = _resolve("xfel doctor", args)
    report = run_doctor(cfg, cells=cells, probe_archiver=args.probe_archiver)
    print(report.render())
    return 0 if report.ok else 1
