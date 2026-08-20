"""``xfel train`` -- train + evaluate one operating-mode cell."""

from __future__ import annotations

import argparse
import sys

from xfel.cli.args import _add_run_args, _calendar_csv, _resolve

__all__ = ["_train_cmd"]


def _train_cmd(argv: list[str]) -> int:
    """Train + evaluate one operating-mode cell on real archiver data."""
    parser = argparse.ArgumentParser(prog="xfel train")
    _add_run_args(parser, recipe_required=False, allow_cell=True)
    parser.add_argument(
        "--kfold",
        action="store_true",
        help="report forward-chaining time k-fold error (mean +/- std) "
        "instead of the single-holdout R^2",
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        metavar="DIR",
        help="checkpoint dir for resume-on-preemption (per-epoch + per-fold); "
        "a rerun continues from the last checkpoint",
    )
    parser.add_argument(
        "--measure",
        default=None,
        metavar="DIR",
        help="write the run's RAW measurements here: every epoch's training loss, the holdout "
        "trajectory, and the per-row holdout residuals (Parquet + JSON). Without this the "
        "per-epoch values are computed and dropped",
    )
    parser.add_argument(
        "--mode-feature",
        action="store_true",
        help="train ARM B instead: ONE shared head over ALL the recipe's cells pooled, with mode "
        "as a one-hot on the input. The default single-cell path trains cells[0] only and never "
        "exercises the multi-cell architecture at all",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        metavar="N",
        help="score the holdout every N epochs DURING training (default 0 = only at the end). "
        "At a large epoch budget the endpoint alone cannot tell 'still improving' from "
        "'converged long ago' from 'overfitting since epoch 800'",
    )
    args = parser.parse_args(argv)
    from xfel.train.retrain import kfold_report, run_training

    _meta, cfg, cells = _resolve("xfel train", args)
    if not cells:
        print(
            "xfel train: give a recipe (e.g. `xfel train sase-hxr`) or --cell mode|line|machine",
            file=sys.stderr,
        )
        return 2
    cell = cells[0]
    calendar_csv = _calendar_csv(args, cfg, cell)

    if args.mode_feature:
        from xfel.train.mode_feature import run_mode_feature_training

        recorder = None
        if args.measure:
            from xfel.measure import FileRunRecorder

            recorder = FileRunRecorder(args.measure)
        print(
            run_mode_feature_training(
                cfg,
                list(cells),
                calendar_csv=calendar_csv,
                checkpoint_dir=args.ckpt,
                plots_dir=args.plots,
                recorder=recorder,
                eval_every=args.eval_every,
            ).summary()
        )
        return 0

    if args.kfold:
        print(
            kfold_report(
                cfg, cell, calendar_csv=calendar_csv, checkpoint_dir=args.ckpt, plots_dir=args.plots
            ).summary()
        )
    else:
        recorder = None
        if args.measure:
            from xfel.measure import FileRunRecorder

            recorder = FileRunRecorder(args.measure)
        print(
            run_training(
                cfg,
                cell,
                calendar_csv=calendar_csv,
                checkpoint_dir=args.ckpt,
                plots_dir=args.plots,
                recorder=recorder,
                eval_every=args.eval_every,
            ).summary()
        )
    return 0
