"""Argument wiring shared by the run-like subcommands, plus recipe resolution.

Every import of the scientific stack in here is INSIDE a function. This module is imported at
``xfel.cli`` import time, so a top-level ``from xfel.core.cell import Cell`` would break the
lazy-import contract pinned by ``tests/test_contract.py``.

Split out of ``cli.py`` on 2026-08-18 as a pure symbol move.
"""

from __future__ import annotations

import argparse

__all__ = ["_add_run_args", "_resolve", "_calendar_csv"]


# --- shared recipe/flags resolution -----------------------------------------
def _add_run_args(
    parser: argparse.ArgumentParser,
    *,
    recipe_required: bool,
    allow_cell: bool,
    add_calendar_csv: bool = True,
    add_plots: bool = True,
) -> None:
    """Attach the recipe/env/override flags common to the run-like subcommands.

    ``add_calendar_csv`` / ``add_plots`` gate the two flags that only the data-processing
    stages consume, so a command that ignores them (``doctor``) doesn't advertise a no-op.
    """
    parser.add_argument(
        "recipe",
        nargs=None if recipe_required else "?",
        default=None,
        help="recipe id (e.g. sase-hxr); resolves config/presets/recipes/<id>.yaml",
    )
    parser.add_argument(
        "--env",
        default=None,
        metavar="PROFILE",
        help="env profile to layer (local|s3df; default $XFEL_ENV or local)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="explicit YAML config instead of a recipe (power-user escape hatch)",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="key.sub=value",
        help="override a config value (repeatable)",
    )
    if add_calendar_csv:
        parser.add_argument(
            "--calendar-csv",
            default=None,
            help="classified calendar CSV (default: <line>_classified_all.csv under paths)",
        )
    if allow_cell:
        parser.add_argument(
            "--cell",
            default=None,
            metavar="mode|line|machine",
            help="override the recipe's cell, e.g. 'sase|HXR|NC'",
        )
    parser.add_argument(
        "--cells",
        default=None,
        metavar="c1,c2,...",
        help="override the recipe's cell list (comma-separated) for multi-cell stages",
    )
    if add_plots:
        parser.add_argument(
            "--plots",
            default=None,
            metavar="DIR",
            help="also write prediction-vs-truth time-series + parity PNGs to DIR",
        )


def _resolve(prog: str, args: argparse.Namespace):
    """Return ``(meta, cfg, cells)`` from a recipe or an explicit --config (``meta`` None for --config)."""
    from xfel.core.cell import Cell
    from xfel.core.config import load_config, load_recipe

    meta = None
    if args.recipe:
        meta, cfg = load_recipe(args.recipe, env=args.env, overrides=args.overrides)
        cells = tuple(Cell.from_key(k) for k in meta.all_cells)
    else:
        cfg = load_config(args.config, overrides=args.overrides)
        cells = ()

    if getattr(args, "cell", None):
        cells = (Cell.from_key(args.cell),)
    if args.cells:
        cells = tuple(Cell.from_key(k.strip()) for k in args.cells.split(",") if k.strip())
    return meta, cfg, cells


def _calendar_csv(args: argparse.Namespace, cfg, cell) -> str:
    """The recipe/flag calendar CSV, defaulting to the cell's classified file."""
    from xfel.evaluate.census.common import calendar_csv_for

    if args.calendar_csv:
        return args.calendar_csv
    return str(calendar_csv_for(cfg.paths.calendar_dir, cell.line))
