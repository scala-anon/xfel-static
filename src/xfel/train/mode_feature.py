"""Arm B as a first-class training run: ONE shared head, mode as a one-hot on the INPUT.

This is the ablation's arm B lifted out of the comparison harness and given the full measurement
treatment the single-cell ``xfel train`` path already has -- epoch curve, chronological validation
block, best-epoch restore, per-row residuals, checkpoint/resume, provenance.

WHY IT EXISTS. The recorded 5-seed SXR ablation (2026, CL project) put arm B ahead of arm A on
BOTH cells and on 5/5 (sase) and 4/5 (xleap) paired seeds. But the ablation is a comparison
harness: it trains for a fixed budget, keeps only a final RMSE per arm per seed, and cannot be
era-split or bootstrapped. If arm B is the architecture worth pursuing, it needs to be trainable
and readable on its own terms.

WHAT ARM B IS, precisely (mirrors ``ablation/run.py`` exactly -- the one-hot construction is
IMPORTED from there, never re-derived, so the two stay comparable by construction):

- ``prepare_cells`` union-curates across cells, fits ONE shared scaler, splits per cell by time
- each cell's frames gain ``mode__<mode>`` columns, 1.0 for its own mode and 0.0 otherwise
- all cells' rows are POOLED and trained through a single ``all`` head -- so unlike arm A, every
  row updates every parameter, and there is no per-cell update locality
- input width is ``input_dim + n_modes``

⚠ TWO UNIT SYSTEMS, and confusing them is the trap CLAUDE.md names. ``prepare_cells`` min-max
scales the TARGET, so the model trains and scores in scaled space -- that is the space the
ablation's numbers live in. Metrics are therefore reported BOTH ways: ``*_scaled`` (comparable to
the ablation) and ``*_mJ`` (physical, comparable to the single-cell ``xfel train`` run). Never
compare one to the other.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from xfel.core.atomic import atomic_write
from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.core.provenance import git_describe
from xfel.evaluate.metrics import evaluate_model, predict_arrays, regression_metrics
from xfel.model.dataset import capped_loader
from xfel.preprocess.features import target_for
from xfel.preprocess.impute import impute_scaled_feature_nan
from xfel.preprocess.prepare import prepare_cells
from xfel.preprocess.split import TimeBasedSplit
from xfel.train.ablation.run import _augment, _mode_onehot_cols
from xfel.train.common import _atomic_write_json, _log, _slug
from xfel.train.loading import load_and_label
from xfel.train.trainer import train_cell

if TYPE_CHECKING:
    from xfel.core.contracts import DataSource, FrameLabeler, ModelBuilder, RunRecorder
    from xfel.measure import Measurements

__all__ = ["ModeFeatureReport", "run_mode_feature_training", "mode_feature_measurements"]


@dataclass(frozen=True)
class ModeFeatureReport:
    """Outcome of one arm-B run. Per-cell metrics sit alongside the pooled ones deliberately:
    a single pooled number hides whether the shared head serves the rare mode at all."""

    cells: tuple[str, ...]
    n_train: int
    n_val: int
    n_test: int
    input_dim: int
    mode_cols: tuple[str, ...]
    epochs: int
    final_train_loss: float
    train_loss_history: tuple[float, ...] = ()
    holdout_trajectory: tuple[tuple[int, dict[str, float]], ...] = ()
    eval_split: str = "test"
    best_epoch: int | None = None
    #: Pooled metrics in SCALED units (the ablation's space).
    pooled_scaled: dict[str, float] = field(default_factory=dict)
    #: Per-cell metrics in SCALED units -- directly comparable to arm_b_rmse in the ablation dump.
    per_cell_scaled: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Per-cell metrics in mJ -- comparable to the single-cell `xfel train` run.
    per_cell_mj: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Trivial reference the model must beat: predict the pooled train mean for every test row.
    baseline_mj: dict[str, dict[str, float]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def summary(self) -> str:
        lines = [
            f"ARM B (mode-as-feature)  cells={list(self.cells)}  inputs={self.input_dim} "
            f"(+{len(self.mode_cols)} mode one-hot)",
            f"  rows            : train {self.n_train:,}  val {self.n_val:,}  test {self.n_test:,}",
            f"  epochs          : {self.epochs}   final train loss {self.final_train_loss:.4g}",
            "  weights         : "
            + (
                f"best-validation epoch {self.best_epoch} of {self.epochs}"
                if self.best_epoch
                else f"final epoch {self.epochs}"
            ),
            "",
            f"  {'cell':<16} {'RMSE (scaled)':>15} {'RMSE (mJ)':>12} {'R2':>9} {'baseline mJ':>13}",
        ]
        for key in self.cells:
            s = self.per_cell_scaled.get(key, {})
            m = self.per_cell_mj.get(key, {})
            b = self.baseline_mj.get(key, {})
            lines.append(
                f"  {key:<16} {s.get('rmse', float('nan')):>15.5f} "
                f"{m.get('rmse', float('nan')):>12.5f} {m.get('r2', float('nan')):>9.4f} "
                f"{b.get('rmse', float('nan')):>13.5f}"
            )
        lines.append("")
        lines.append(
            "  ⚠ scaled and mJ are DIFFERENT unit systems. Compare scaled RMSE to the ablation's"
        )
        lines.append("    arm_b_rmse; compare mJ to the single-cell `xfel train` run. Never mix.")
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def _save_agreement_plots(
    y_true_mj: np.ndarray,
    y_pred_mj: np.ndarray,
    index: Any,
    cell: Cell,
    outdir: Path,
    target: str,
) -> None:
    """Per-cell truth-vs-prediction time series + parity, in PHYSICAL mJ.

    ⚠ Two things here are deliberate and were both bugs on the first pass.

    The filename is stemmed on the CELL, not on the ``all`` head every arm-B row routes through --
    stemming on the head gave both cells the same path and the second silently overwrote the first.

    The arrays are INVERTED to mJ before plotting. Arm B trains and scores in the target scaler's
    space, so plotting raw model output under a "(mJ)" axis label would put a scaled number under a
    physical unit -- the exact mismatch CLAUDE.md warns about, and far harder to catch in a figure
    than in a table.
    """
    from xfel.evaluate.plots import plot_parity, plot_timeseries

    stem = _slug(cell)
    plot_timeseries(
        index,
        y_true_mj,
        y_pred_mj,
        path=outdir / f"{stem}_agreement_timeseries.png",
        title=f"{cell.key} -- arm B (mode-as-feature) holdout",
        ylabel=f"{target} (mJ)",
    )
    plot_parity(
        y_true_mj,
        y_pred_mj,
        path=outdir / f"{stem}_agreement_parity.png",
        title=f"{cell.key} -- arm B parity",
    )
    _log(f"  wrote agreement plots for {cell.key} to {outdir}")


def _pooled(frames: dict[Cell, pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-cell frames and sort by time -- the single head trains on all rows."""
    return pd.concat(frames.values()).sort_index()


def run_mode_feature_training(
    config: FullConfig,
    cells: "list[Cell]",
    *,
    calendar_csv: str | Path,
    checkpoint_dir: str | Path | None = None,
    plots_dir: str | Path | None = None,
    recorder: "RunRecorder | None" = None,
    eval_every: int = 0,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
    model_builder: "ModelBuilder | None" = None,
) -> ModeFeatureReport:
    """Train arm B on every cell jointly through one head, with full instrumentation.

    ``eval_every`` scores the validation block every N epochs and drives best-epoch restore, the
    same discipline as ``run_training``: an epoch chosen off the TEST curve is selection on the
    reported block. Set ``data.val_fraction`` > 0 or the curve falls back to test and says so.
    """
    from xfel.model.builder import FelModelBuilder

    model_builder = model_builder or FelModelBuilder(config.model)
    t0 = time.perf_counter()
    notes: list[str] = []

    labeled = load_and_label(config, cells, calendar_csv, data_source=data_source, labeler=labeler)
    _log("curating -> union scaler -> per-cell time split (prepare_cells) ...")
    prepared = prepare_cells(labeled, cells, config)
    present = [c for c in cells if c in prepared.per_cell_frames]
    if not present:
        raise ValueError("no cell survived preparation")
    notes.extend(prepared.notes)

    input_cols = list(prepared.input_cols)
    target = target_for(present[0].line)
    mode_cols = _mode_onehot_cols(present)
    aug_cols = [*input_cols, *mode_cols]
    blind_cell = prepared.blind_cell

    # The one-hot is built by the ablation's own helpers, so arm B here and arm B there are the
    # same construction -- column names, ordering and encoding all come from one definition.
    aug = {
        cell: (
            _augment(prepared.per_cell_frames[cell][0], cell.mode, mode_cols),
            _augment(prepared.per_cell_frames[cell][1], cell.mode, mode_cols),
        )
        for cell in present
    }

    fit_pool = _pooled({c: aug[c][0] for c in present})
    test_frames = {c: aug[c][1] for c in present}

    # Chronological validation carved off the END of the pooled train block, same rule as the
    # single-cell path. Validation is the block you may look at repeatedly; test is touched once.
    val_pool: pd.DataFrame | None = None
    train_pool = fit_pool
    if config.data.val_fraction > 0.0:
        train_pool, val_pool = TimeBasedSplit(
            test_fraction=config.data.val_fraction, embargo=config.data.split_embargo
        ).split(fit_pool, time_col=None)

    impute_report: dict[str, Any] = {}
    train_pool, impute_report["train"] = impute_scaled_feature_nan(train_pool, aug_cols)
    if val_pool is not None:
        val_pool, impute_report["validation"] = impute_scaled_feature_nan(val_pool, aug_cols)
    for cell in present:
        test_frames[cell], impute_report[cell.key] = impute_scaled_feature_nan(
            test_frames[cell], aug_cols
        )
    impute_report["n_imputed"] = sum(
        r["n_imputed"] for r in impute_report.values() if isinstance(r, dict)
    )
    if impute_report["n_imputed"]:
        _log(f"  imputed {impute_report['n_imputed']} non-finite feature cell(s)")

    n_val = len(val_pool) if val_pool is not None else 0
    _log(
        f"  train {len(train_pool):,}  val {n_val:,}  "
        f"test {sum(len(f) for f in test_frames.values()):,}  "
        f"inputs {len(input_cols)} + {len(mode_cols)} mode one-hot"
    )

    bs = config.training.batch_size
    train_loader = capped_loader(train_pool, aug_cols, target, batch_size=bs, shuffle=True)
    val_loader = (
        capped_loader(val_pool, aug_cols, target, batch_size=bs, shuffle=False)
        if val_pool is not None
        else None
    )
    test_loaders = {
        c: capped_loader(test_frames[c], aug_cols, target, batch_size=bs, shuffle=False)
        for c in present
    }
    pooled_test = _pooled(test_frames)
    pooled_test_loader = capped_loader(pooled_test, aug_cols, target, batch_size=bs, shuffle=False)

    net = model_builder.build(len(aug_cols), [blind_cell])

    ckpt_path = None
    traj_path = None
    best_path = None
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        stem = f"armb__{_slug(blind_cell)}"
        ckpt_path = Path(checkpoint_dir) / f"{stem}.pt"
        traj_path = Path(checkpoint_dir) / f"{stem}_holdout.json"
        best_path = Path(checkpoint_dir) / f"{stem}_best.pt"

    # Same preemption guarantee as the single-cell path: the model checkpoint carries the training
    # history, and this sidecar carries the validation curve, so a requeue resumes BOTH.
    trajectory: list[tuple[int, dict[str, float]]] = []
    if traj_path is not None and traj_path.exists():
        trajectory = [(int(e), m) for e, m in json.loads(traj_path.read_text())]
        _log(f"  resumed {len(trajectory)} evaluation(s) from {traj_path.name}")

    eval_loader = val_loader if val_loader is not None else pooled_test_loader
    eval_split = "validation" if val_loader is not None else "test"
    if eval_every > 0 and val_loader is None:
        _log(
            "  ⚠ eval_every is scoring the TEST block -- data.val_fraction is 0. Diagnostic only; "
            "choosing an epoch from it is selection on the reported block."
        )

    best: dict[str, Any] = {"epoch": None, "rmse": float("inf")}
    if trajectory:
        b_epoch, b_metrics = min(trajectory, key=lambda em: em[1].get("rmse", float("inf")))
        best.update(epoch=b_epoch, rmse=b_metrics.get("rmse", float("inf")))

    def _on_epoch(epoch: int, _loss: float) -> None:
        if (epoch + 1) % eval_every and epoch + 1 != config.training.epochs:
            return
        net.eval()
        try:
            metrics = evaluate_model(net, eval_loader, blind_cell)
        finally:
            net.train()
        trajectory.append((epoch + 1, metrics))
        if traj_path is not None:
            _atomic_write_json(traj_path, trajectory)
        rmse = metrics.get("rmse", float("inf"))
        if val_loader is not None and rmse < best["rmse"]:
            best.update(epoch=epoch + 1, rmse=rmse)
            if best_path is not None:
                import torch

                atomic_write(
                    best_path,
                    lambda tmp: torch.save(
                        {"epoch": epoch + 1, "rmse": rmse, "model": net.state_dict()}, tmp
                    ),
                    mkdir=True,
                )
        _log(f"  epoch {epoch + 1}: {eval_split} RMSE {rmse:.5g} (scaled)")

    _log(
        f"training {config.training.epochs} epochs (batch={bs}, "
        f"lr={config.training.learning_rate}) -- ONE head over pooled rows ..."
    )
    t_train = time.perf_counter()
    history = train_cell(
        net,
        train_loader,
        blind_cell,
        epochs=config.training.epochs,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        freeze_trunk=config.training.freeze_trunk,
        device=config.training.device,
        checkpoint_path=ckpt_path,
        on_epoch=_on_epoch if eval_every > 0 else None,
    )
    train_elapsed_s = time.perf_counter() - t_train

    restored: int | None = None
    if val_loader is not None and best["epoch"] is not None and best_path and best_path.exists():
        import torch

        net.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=False)["model"])
        restored = int(best["epoch"])
        _log(f"  restored best-validation weights from epoch {restored} before scoring test")

    # --- scoring, in BOTH unit systems -----------------------------------------------------
    scaler = prepared.target_scaler

    def _to_mj(v: np.ndarray) -> np.ndarray:
        """Invert the target scaler. Identity when the target was never scaled."""
        if scaler is None:
            return v
        return v * float(scaler.scale[0]) + float(scaler.offset[0])

    pooled_scaled = evaluate_model(net, pooled_test_loader, blind_cell)
    per_cell_scaled: dict[str, dict[str, float]] = {}
    per_cell_mj: dict[str, dict[str, float]] = {}
    baseline_mj: dict[str, dict[str, float]] = {}
    residual_tables: dict[str, pd.DataFrame] = {}
    train_mean_mj = float(_to_mj(train_pool[target].to_numpy(dtype=float)).mean())

    for cell in present:
        per_cell_scaled[cell.key] = evaluate_model(net, test_loaders[cell], blind_cell)
        y_true, y_pred = predict_arrays(net, test_loaders[cell], blind_cell)
        t_mj, p_mj = _to_mj(np.asarray(y_true, float)), _to_mj(np.asarray(y_pred, float))
        per_cell_mj[cell.key] = regression_metrics(t_mj, p_mj)
        baseline_mj[cell.key] = regression_metrics(t_mj, np.full_like(t_mj, train_mean_mj))
        if plots_dir is not None:
            _save_agreement_plots(
                t_mj, p_mj, test_frames[cell].index, cell, Path(plots_dir), target
            )
        residual_tables[f"residuals__{_slug(cell)}"] = pd.DataFrame(
            {
                "y_true_mJ": t_mj,
                "y_pred_mJ": p_mj,
                "residual_mJ": p_mj - t_mj,
                "y_true_scaled": np.asarray(y_true, float),
                "y_pred_scaled": np.asarray(y_pred, float),
            },
            index=pd.DatetimeIndex(test_frames[cell].index, name="timestamp"),
        )

    report = ModeFeatureReport(
        cells=tuple(c.key for c in present),
        n_train=len(train_pool),
        n_val=n_val,
        n_test=len(pooled_test),
        input_dim=len(input_cols),
        mode_cols=tuple(mode_cols),
        epochs=config.training.epochs,
        final_train_loss=history[-1] if history else float("nan"),
        train_loss_history=tuple(history),
        holdout_trajectory=tuple(trajectory),
        eval_split=eval_split,
        best_epoch=restored,
        pooled_scaled=pooled_scaled,
        per_cell_scaled=per_cell_scaled,
        per_cell_mj=per_cell_mj,
        baseline_mj=baseline_mj,
        notes=tuple(notes),
    )

    if recorder is not None:
        paths = recorder.record(
            mode_feature_measurements(
                report,
                config,
                present,
                residual_tables=residual_tables,
                impute_report=impute_report,
                elapsed_s=time.perf_counter() - t0,
                train_elapsed_s=train_elapsed_s,
                target_scaler_kind=(scaler.kind if scaler is not None else None),
            )
        )
        _log(f"  recorded {len(paths)} measurement artifact(s)")
    return report


def mode_feature_measurements(
    report: ModeFeatureReport,
    config: FullConfig,
    cells: "list[Cell]",
    *,
    residual_tables: dict[str, pd.DataFrame],
    impute_report: dict[str, Any],
    elapsed_s: float,
    train_elapsed_s: float | None = None,
    target_scaler_kind: str | None = None,
) -> "Measurements":
    """Everything this arm-B run measured. Pure -- builds a record and writes nothing."""
    from xfel.measure import Measurements

    series: dict[str, object] = {"train_loss": list(report.train_loss_history)}
    if report.holdout_trajectory:
        series["holdout_epoch"] = [e for e, _m in report.holdout_trajectory]
        for key in sorted(report.holdout_trajectory[0][1]):
            series[f"holdout_{key}"] = [m[key] for _e, m in report.holdout_trajectory]

    scalars: dict[str, object] = {
        "arm": "B",
        "cells": list(report.cells),
        "n_train": report.n_train,
        "n_val": report.n_val,
        "n_test": report.n_test,
        "input_dim": report.input_dim,
        "n_mode_cols": len(report.mode_cols),
        "epochs": report.epochs,
        "final_train_loss": report.final_train_loss,
        "best_epoch": report.best_epoch,
        "elapsed_s": elapsed_s,
        "train_elapsed_s": train_elapsed_s,
        "seconds_per_epoch": (
            train_elapsed_s / report.epochs if train_elapsed_s and report.epochs else None
        ),
    }
    for k, v in report.pooled_scaled.items():
        scalars[f"pooled_scaled_{k}"] = v
    for key, m in report.per_cell_scaled.items():
        for k, v in m.items():
            scalars[f"scaled_{key}_{k}"] = v
    for key, m in report.per_cell_mj.items():
        for k, v in m.items():
            scalars[f"mJ_{key}_{k}"] = v
    for key, m in report.baseline_mj.items():
        for k, v in m.items():
            scalars[f"baseline_mJ_{key}_{k}"] = v

    return Measurements(
        stage="train",
        scalars=scalars,
        series=series,
        tables=residual_tables,
        provenance={
            "stage": "train",
            "arm": "B (mode-as-feature: one shared head, mode one-hot on the input)",
            "cells": [c.key for c in cells],
            "line": cells[0].line if cells else None,
            "target_pv": target_for(cells[0].line) if cells else None,
            # ⚠ TWO unit systems in this dump. Scaled is the ablation's space; mJ is physical.
            "units": "scalars prefixed scaled_* are min-max scaled; mJ_* are physical mJ",
            "target_scaler_kind": target_scaler_kind,
            "n": report.n_test,
            "slice": "per-cell time-blocked holdout, pooled through one head",
            "mode_cols": list(report.mode_cols),
            "eval_split": report.eval_split,
            "val_fraction": config.data.val_fraction,
            "weights_reported": "best-validation" if report.best_epoch else "final-epoch",
            "recipe_epochs": config.training.epochs,
            "learning_rate": config.training.learning_rate,
            "batch_size": config.training.batch_size,
            "weight_decay": config.training.weight_decay,
            "seed": config.training.seed,
            "device": config.training.device,
            "trunk_dims": list(config.model.trunk_dims),
            "head_dims": list(config.model.head_dims),
            "dropout": config.model.dropout,
            "distribution": config.model.distribution,
            "test_fraction": config.data.test_fraction,
            "split_embargo": config.data.split_embargo,
            "delivery_floor": config.data.delivery_floor,
            "fit_selection_on_train": config.data.fit_selection_on_train,
            "fit_fences_on_train": config.data.fit_fences_on_train,
            "cell_safe_fit_block": config.data.cell_safe_fit_block,
            "impute_report": dict(impute_report),
            "git_describe": git_describe(),
        },
        notes=(
            f"arm B: {report.n_train:,} pooled train rows through ONE head; "
            f"train_loss has one entry per epoch ({len(report.train_loss_history)} of "
            f"{report.epochs}); {len(report.holdout_trajectory)} mid-run evaluation(s).",
            *report.notes,
        ),
    )
