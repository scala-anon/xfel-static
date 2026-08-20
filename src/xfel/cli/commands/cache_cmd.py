"""``xfel cache`` -- build the consolidated data cache on a CPU node."""

from __future__ import annotations

import argparse
import sys

from xfel.cli.args import _add_run_args, _resolve

__all__ = ["_cache_cmd"]


def _cache_cmd(argv: list[str]) -> int:
    """Build the consolidated data cache (no GPU/training) -- run on a CPU node.

    Loads the recipe's corpus once (resumable per-file) and writes the cache so the GPU
    training job reads it in seconds. Decouples the slow 112 GB cold read from the GPU.
    """
    parser = argparse.ArgumentParser(prog="xfel cache")
    _add_run_args(parser, recipe_required=False, allow_cell=False)
    args = parser.parse_args(argv)
    from xfel.ingest.archiver import get_data

    _meta, cfg, _cells = _resolve("xfel cache", args)
    if not cfg.data.save_pickle or not cfg.data.pickle_output_dir:
        print(
            "xfel cache: set data.save_pickle=true and data.pickle_output_dir=DIR "
            "(nothing to cache otherwise)",
            file=sys.stderr,
        )
        return 2
    df = get_data(cfg.data)
    print(f"[xfel] cache ready: {len(df):,} rows x {len(df.columns)} cols")
    return 0
