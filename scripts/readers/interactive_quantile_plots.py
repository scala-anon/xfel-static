#!/usr/bin/env python
"""CLI wrapper -- turn a continual run's per-panel npz dumps into ZOOMABLE interactive HTML.

The continual stage now auto-emits these HTMLs alongside the npz (see
``xfel.evaluate.interactive.render_seed_dir``, called from ``train/continual/regimes.py``). This
script is the manual entry point for re-rendering an existing seed dir -- e.g. to tune the
rolling-mean window or the point cap.

Usage:
    python scripts/readers/interactive_quantile_plots.py plots/continual_sxr_v2_qdecile_seeds/seed_0
    python scripts/readers/interactive_quantile_plots.py <seed_dir> --window 201 --max-points 40000 [--cdn]

Needs plotly + pandas; everything else is stdlib + numpy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from xfel.evaluate.interactive import DEFAULT_MAX_POINTS, DEFAULT_WINDOW, render_seed_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("seed_dir", type=Path, help="a run/seed dir containing <regime>__<cell>.npz")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default: seed_dir)")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="rolling-mean window")
    ap.add_argument(
        "--max-points", type=int, default=DEFAULT_MAX_POINTS, help="thin series to <= this many"
    )
    ap.add_argument("--cdn", action="store_true", help="CDN plotly.js (tiny HTML, needs internet)")
    args = ap.parse_args()

    written = render_seed_dir(
        args.seed_dir, args.out, window=args.window, max_points=args.max_points, cdn=args.cdn
    )
    if not written:
        print(f"no .npz panels under {args.seed_dir}")
        return 1
    for path in written:
        print(f"[interactive] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
