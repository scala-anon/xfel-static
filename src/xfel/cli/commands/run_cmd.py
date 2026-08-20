"""``xfel run`` -- drive a recipe's whole ordered stage list.

The stage dispatch in :func:`_execute_stages` imports each stage lazily for the same reason the
subcommand dispatch does: a recipe whose stage list is ``[doctor]`` must not pay for torch.
"""

from __future__ import annotations

import argparse
import sys

from xfel.cli.args import _add_run_args, _calendar_csv, _resolve

__all__ = ["_run_cmd", "_execute_stages"]


def _run_cmd(argv: list[str]) -> int:
    """Run a recipe's whole stage list end-to-end (doctor -> train / ablation)."""
    parser = argparse.ArgumentParser(prog="xfel run")
    _add_run_args(parser, recipe_required=False, allow_cell=True)
    args = parser.parse_args(argv)

    meta, cfg, cells = _resolve("xfel run", args)
    if meta is None:
        print(
            "xfel run: needs a recipe (it drives the stage list), e.g. `xfel run sase-hxr`",
            file=sys.stderr,
        )
        return 2
    print(
        f"[xfel run] recipe={meta.name} env={meta.env} stages={list(meta.stages)} "
        f"cells={[c.key for c in cells]}",
        file=sys.stderr,
    )
    return _execute_stages(meta.stages, cfg, cells, args)


def _execute_stages(stages, cfg, cells, args: argparse.Namespace) -> int:
    """Drive an ordered stage list; a failed ``doctor`` gate aborts the run."""
    plots = getattr(args, "plots", None)
    for stage in stages:
        if stage == "doctor":
            from xfel.doctor import run_doctor

            report = run_doctor(cfg, cells=cells)
            print(report.render(), file=sys.stderr)
            if not report.ok:
                print(
                    "[xfel run] preflight failed -- aborting before the expensive stages",
                    file=sys.stderr,
                )
                return 1
        elif stage == "train":
            from xfel.train.retrain import run_training

            for cell in cells:
                report = run_training(
                    cfg, cell, calendar_csv=_calendar_csv(args, cfg, cell), plots_dir=plots
                )
                print(report.summary())
        elif stage == "kfold":
            from xfel.train.retrain import kfold_report

            for cell in cells:
                print(
                    kfold_report(
                        cfg, cell, calendar_csv=_calendar_csv(args, cfg, cell), plots_dir=plots
                    ).summary()
                )
        elif stage == "ablation":
            from xfel.train.ablation.run import dump_ablation_json, run_ablation_multiseed

            comparison = run_ablation_multiseed(
                cfg, cells, calendar_csv=_calendar_csv(args, cfg, cells[0]), n_seeds=1
            )
            print(comparison.summary())
            if plots:
                dump_ablation_json(comparison, plots)
        else:
            print(f"[xfel run] unknown stage {stage!r}; skipping", file=sys.stderr)
    return 0
