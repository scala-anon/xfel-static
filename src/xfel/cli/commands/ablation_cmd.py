"""``xfel ablation`` -- per-cell heads vs one head with mode-as-feature."""

from __future__ import annotations

import argparse
import sys

from xfel.cli.args import _add_run_args, _calendar_csv, _resolve

__all__ = ["_ablation_cmd"]


def _ablation_cmd(argv: list[str]) -> int:
    """Static capacity ablation: per-cell heads vs a single head with mode-as-feature."""
    parser = argparse.ArgumentParser(prog="xfel ablation")
    _add_run_args(parser, recipe_required=False, allow_cell=True)
    parser.add_argument(
        "--seeds",
        type=int,
        default=1,
        metavar="N",
        help="repeat over N seeds (training.seed+i) for mean +/- std error bars (default: 1)",
    )
    args = parser.parse_args(argv)
    from xfel.train.ablation.run import dump_ablation_json, run_ablation_multiseed

    _meta, cfg, cells = _resolve("xfel ablation", args)
    if len(cells) < 1:
        print(
            "xfel ablation: give a recipe with `cells:` (e.g. `xfel ablation ablation-hxr`) "
            "or --cells c1,c2",
            file=sys.stderr,
        )
        return 2
    calendar_csv = _calendar_csv(args, cfg, cells[0])
    result = run_ablation_multiseed(cfg, cells, calendar_csv=calendar_csv, n_seeds=args.seeds)
    print(result.summary())
    if args.plots:
        dump_ablation_json(result, args.plots)
    return 0
