"""``xfel fusion`` -- scheduled (calendar) vs delivered (beam) mode cross-tab."""

from __future__ import annotations

import argparse
import sys

from xfel.cli.args import _add_run_args, _calendar_csv, _resolve

__all__ = ["_fusion_cmd"]


def _fusion_cmd(argv: list[str]) -> int:
    """Cross-tab scheduled (calendar) vs delivered (beam) mode -- the label-disagreement figure."""
    parser = argparse.ArgumentParser(prog="xfel fusion")
    _add_run_args(parser, recipe_required=False, allow_cell=True)
    args = parser.parse_args(argv)
    from xfel.evaluate.fusion import run_fusion

    _meta, cfg, cells = _resolve("xfel fusion", args)
    if len(cells) < 1:
        print(
            "xfel fusion: give a recipe (e.g. `xfel fusion sase-hxr`) or --cell mode|line|machine "
            "to pick the line",
            file=sys.stderr,
        )
        return 2
    line = cells[0].line
    calendar_csv = _calendar_csv(args, cfg, cells[0])
    report = run_fusion(cfg, line, calendar_csv=calendar_csv, plots_dir=args.plots)
    print(report.summary())
    return 0
