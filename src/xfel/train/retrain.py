"""End-to-end training driver: raw archiver -> labeled -> per-cell model -> eval.

Schema is validated up front so a mismatch (missing target/feature columns) raises
loudly rather than silently training on the wrong columns.

This module holds the SINGLE-HOLDOUT driver. Its neighbours, cut out on 2026-08-18:

- :mod:`xfel.train.kfold`    -- ``KFoldReport`` / ``kfold_report``, the error distribution
- :mod:`xfel.train.common`   -- the front half both drivers share (load, schema, PV injection)
- :mod:`xfel.train.plotting` -- the holdout figure helper

``KFoldReport`` and ``kfold_report`` are re-exported here, so ``from xfel.train.retrain import
kfold_report`` -- which the CLI and several scripts use -- is unchanged.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.core.atomic import atomic_write
from xfel.core.provenance import git_describe
from xfel.evaluate.metrics import evaluate_model, predict_arrays, regression_metrics
from xfel.evaluate.tracker import default_tracker
from xfel.ingest.collector import ArchiverDataSource
from xfel.model.builder import FelModelBuilder
from xfel.model.dataset import create_dataloaders
from xfel.model.net import MultiTaskFELNet
from xfel.preprocess.datasets import build_cell_datasets
from xfel.preprocess.features import target_for
from xfel.preprocess.label.labeler import CalendarFrameLabeler
from xfel.train.common import _atomic_write_json, _check_schema, _inject_mode_pvs, _log, _slug
from xfel.train.kfold import KFoldReport, kfold_report
from xfel.train.plotting import _save_holdout_plots
from xfel.train.trainer import train_cell

if TYPE_CHECKING:
    from xfel.core.contracts import DataSource, FrameLabeler, ModelBuilder, RunRecorder, RunTracker
    from xfel.measure import Measurements

__all__ = [
    "TrainReport",
    "KFoldReport",
    "run_training",
    "kfold_report",
    "train_measurements",
]


@dataclass(frozen=True)
class TrainReport:
    """Outcome of one cell's training run."""

    cell: str
    n_train: int
    n_test: int
    input_dim: int
    epochs: int
    final_train_loss: float
    metrics: dict[str, float]
    train_metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    target_train_std: float
    target_test_std: float
    #: Mean training loss for EVERY epoch, in order. Added 2026-08-18: this was computed by
    #: ``train_cell`` and thrown away, leaving ``final_train_loss`` as the only surviving number.
    #: At a 10,000-epoch budget that discarded 9,999 measurements, and the epoch curve is exactly
    #: what an epoch sweep asks about. ``summary()` does not print it; it belongs in the dump.
    train_loss_history: tuple[float, ...] = ()
    #: ``(epoch_index, metrics)`` for each mid-training holdout evaluation, when ``eval_every > 0``.
    #: Empty means "not evaluated during training", never "evaluated and found nothing".
    holdout_trajectory: tuple[tuple[int, dict[str, float]], ...] = ()
    #: Rows in the validation block; 0 when ``data.val_fraction`` is 0 (two-way split).
    n_val: int = 0
    #: Metrics on the validation block at the reported weights. Empty without a validation block.
    val_metrics: dict[str, float] = field(default_factory=dict)
    #: Which block ``holdout_trajectory`` scored: ``"validation"`` or ``"test"``. A curve on TEST
    #: is a diagnostic only -- choosing an epoch from it is selection on the reported block.
    eval_split: str = "test"
    #: The epoch whose weights were restored before scoring test, when best-epoch selection ran.
    #: ``None`` means the FINAL epoch's weights were reported.
    best_epoch: int | None = None

    def summary(self) -> str:
        """Human-readable one-block report (per-mode error on the time holdout).

        A negative test R^2 with a much smaller test-target std is a near-steady holdout
        (R^2's variance denominator collapses) -- read the absolute RMSE there, not R^2.
        """
        m, tm = self.metrics, self.train_metrics
        return (
            f"cell={self.cell}  inputs={self.input_dim}  "
            f"train={self.n_train}  test={self.n_test}  epochs={self.epochs}\n"
            f"  target std       : train {self.target_train_std:.4g}  |  test {self.target_test_std:.4g}"
            f"   (test<<train => steady holdout, R^2 misleading)\n"
            f"  final train loss : {self.final_train_loss:.4g}\n"
            f"  train R^2        : {tm.get('r2', float('nan')):.4g}\n"
            f"  test RMSE        : {m.get('rmse', float('nan')):.4g}\n"
            f"  test MAE         : {m.get('mae', float('nan')):.4g}\n"
            f"  test log-MAE     : {m.get('log_mae', float('nan')):.4g}\n"
            f"  test R^2         : {m.get('r2', float('nan')):.4g}\n"
            f"  baseline RMSE    : {self.baseline_metrics.get('rmse', float('nan')):.4g}"
            f"   (predict train-mean; model must beat this to be useful)"
            + (
                f"\n  val RMSE         : {self.val_metrics.get('rmse', float('nan')):.4g}"
                f"   (n={self.n_val}; the block the epoch count was chosen on)"
                if self.val_metrics
                else ""
            )
            + (
                f"\n  weights reported : best-validation epoch {self.best_epoch} of {self.epochs}"
                if self.best_epoch
                else f"\n  weights reported : final epoch {self.epochs}"
                + (
                    "  \u26a0 epoch curve scored TEST (data.val_fraction=0) -- diagnostic only, "
                    "do not select on it"
                    if self.eval_split == "test" and self.holdout_trajectory
                    else ""
                )
            )
        )


def run_training(
    config: FullConfig,
    cell: Cell,
    *,
    calendar_csv: str | Path,
    return_model: bool = False,
    checkpoint_dir: str | Path | None = None,
    plots_dir: str | Path | None = None,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
    model_builder: "ModelBuilder | None" = None,
    tracker: "RunTracker | None" = None,
    recorder: "RunRecorder | None" = None,
    eval_every: int = 0,
) -> TrainReport | tuple[TrainReport, MultiTaskFELNet]:
    """Train + evaluate one ``cell`` end-to-end from the config's data source.

    With ``checkpoint_dir`` the training loop checkpoints every epoch and resumes from
    the latest on restart -- so a preempted run continues instead of retraining.
    ``plots_dir`` also writes prediction-vs-truth time-series + parity PNGs of the holdout.
    The data source / labeler / model builder / tracker are injectable; each defaults to the
    archiver-backed collaborator, so callers may substitute a fake without touching the driver.

    ``recorder`` is the raw-value sink (:mod:`xfel.measure`). When given, every measurement this
    run produced is persisted: the full per-epoch training trajectory, the holdout trajectory, and
    the per-row holdout residuals. Without one the values still ride home on the report, but
    nothing is written -- so a long run should always pass a recorder.

    ``eval_every`` scores the holdout every N epochs DURING training (0 = only at the end, the
    historical behavior). At a large epoch budget the endpoint alone cannot distinguish "still
    improving" from "converged 6,000 epochs ago" from "overfitting since epoch 800". It costs one
    forward pass over the holdout per evaluation, so pick N against the budget rather than setting
    it to 1.
    """
    data_source = data_source or ArchiverDataSource()
    labeler = labeler or CalendarFrameLabeler()
    model_builder = model_builder or FelModelBuilder(config.model)
    tracker = tracker or default_tracker(config)

    t0 = time.perf_counter()
    _log(
        f"loading archiver data (source={config.data.source}, pattern={config.data.pickle_pattern}) ..."
    )
    df = data_source.get_data(config.data)
    _log(f"  loaded {len(df):,} rows x {len(df.columns)} cols in {time.perf_counter() - t0:.1f}s")
    _check_schema(df, cell.line)
    df = _inject_mode_pvs(df, config)

    _log(f"labeling rows (calendar fuse + delivery gate) for cell {cell.key} ...")
    labeled = labeler.label(
        df,
        calendar_csv,
        line=cell.line,
        floor=config.data.delivery_floor,
        use_taper=config.data.use_taper,
        use_mode_pv=config.data.use_mode_pv,
    )
    _log(f"curating -> per-cell time-blocked split (test_fraction={config.data.test_fraction}) ...")
    impute_report: dict[str, object] = {}
    train_df, val_df, test_df = build_cell_datasets(
        labeled, cell, config.data, impute_report=impute_report
    )
    if impute_report.get("n_imputed"):
        _log(f"  imputed {impute_report['n_imputed']} non-finite feature cell(s) to the train mean")
    target = target_for(cell.line)
    input_cols = [c for c in train_df.columns if c != target]
    if not input_cols:
        raise ValueError(f"no input features survived curation for cell {cell.key!r}")
    n_val = len(val_df) if val_df is not None else 0
    _log(
        f"  train={len(train_df):,}  val={n_val:,}  test={len(test_df):,}  inputs={len(input_cols)}"
    )

    _log(
        f"training {config.training.epochs} epochs (batch={config.training.batch_size}, "
        f"lr={config.training.learning_rate}, freeze_trunk={config.training.freeze_trunk}) ..."
    )
    net = model_builder.build(len(input_cols), [cell])
    train_loader, test_loader = create_dataloaders(
        train_df,
        test_df,
        input_cols,
        [target],
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
    )
    # The mid-run curve scores VALIDATION when there is one, and TEST only when there is not.
    # Which block it scored is recorded in the measurements, because "the epoch curve" means two
    # very different things depending on the answer.
    val_loader = None
    if val_df is not None:
        _, val_loader = create_dataloaders(
            train_df,
            val_df,
            input_cols,
            [target],
            batch_size=config.training.batch_size,
            num_workers=config.training.num_workers,
        )
    eval_loader = val_loader if val_loader is not None else test_loader
    eval_split = "validation" if val_loader is not None else "test"
    if eval_every > 0 and val_loader is None:
        _log(
            "  ⚠ eval_every is scoring the TEST block -- data.val_fraction is 0. This curve is a "
            "diagnostic ONLY. Choosing an epoch count from it is selection on the test set, and "
            "the reported number would be optimistically biased. Set data.val_fraction to fix."
        )
    ckpt_path = None
    if checkpoint_dir is not None:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        ckpt_path = Path(checkpoint_dir) / f"{_slug(cell)}.pt"

    # ⚠ The holdout trajectory must survive preemption, and the model checkpoint does NOT carry it.
    # ``train_cell`` persists (model, optim, epoch, history), so the TRAINING loss curve is restored
    # on resume -- but this list lives in the driver and would restart empty on every requeue,
    # silently yielding a curve that covers only the epochs since the last eviction. On ad:default
    # QOS a long run WILL be requeued, so that partial curve would look like data rather than like
    # a failure. Persisted here in a sidecar next to the checkpoint, atomically, on every write.
    traj_path = (
        Path(checkpoint_dir) / f"{_slug(cell)}_holdout.json" if checkpoint_dir is not None else None
    )
    holdout_trajectory: list[tuple[int, dict[str, float]]] = []
    if traj_path is not None and traj_path.exists():
        holdout_trajectory = [(int(e), m) for e, m in json.loads(traj_path.read_text())]
        _log(f"  resumed {len(holdout_trajectory)} holdout evaluation(s) from {traj_path.name}")

    best_path = (
        Path(checkpoint_dir) / f"{_slug(cell)}_best.pt" if checkpoint_dir is not None else None
    )
    best: dict[str, Any] = {"epoch": None, "rmse": float("inf"), "state": None}
    if holdout_trajectory:  # resumed: recover the best-so-far from the restored curve
        b_epoch, b_metrics = min(holdout_trajectory, key=lambda em: em[1].get("rmse", float("inf")))
        best.update(epoch=b_epoch, rmse=b_metrics.get("rmse", float("inf")))

    def _score_holdout(epoch: int, _loss: float) -> None:
        """Score the eval block mid-run, then hand the model back in train() mode.

        RNG-neutral: ``evaluate_model`` runs under ``eval()`` with a ``shuffle=False`` loader, so
        dropout is off and no draw is taken from the global generator. The training stream is
        therefore identical to a run with ``eval_every=0`` -- pinned by a test.
        """
        if (epoch + 1) % eval_every and epoch + 1 != config.training.epochs:
            return
        net.eval()
        try:
            metrics = evaluate_model(net, eval_loader, cell)
        finally:
            net.train()
        holdout_trajectory.append((epoch + 1, metrics))
        if traj_path is not None:
            _atomic_write_json(traj_path, holdout_trajectory)

        # Best-epoch tracking. The LAST model is not the best model: if validation bottoms at
        # epoch 3,000 of 10,000, reporting the final weights reports 7,000 epochs of overfitting.
        # Only meaningful against a validation block -- selecting the epoch on TEST is the bias
        # this whole three-way split exists to avoid -- so it is off when there is no validation.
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
            else:
                best["state"] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        _log(f"  epoch {epoch + 1}: {eval_split} RMSE {rmse:.4g}")

    # Timed separately from the corpus read: sizing a 10,000-epoch job needs seconds-per-epoch,
    # and a total that includes a 112 GB cold read cannot be divided by the epoch count.
    # ⚠ A RESUMED run trains fewer epochs than `training.epochs`, so dividing its elapsed time by
    # the budget understates the cost. Recorded so the reader can refuse to quote a rate that
    # would undersize the next job rather than quoting a wrong one.
    resumed = bool(ckpt_path is not None and ckpt_path.exists())
    t_train = time.perf_counter()
    history = train_cell(
        net,
        train_loader,
        cell,
        epochs=config.training.epochs,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        freeze_trunk=config.training.freeze_trunk,
        device=config.training.device,
        checkpoint_path=ckpt_path,
        on_epoch=_score_holdout if eval_every > 0 else None,
    )
    train_elapsed_s = time.perf_counter() - t_train

    # Restore the best-validation weights before scoring TEST. Standard practice, and the whole
    # point of tracking them: the final epoch's model is the one you get by running out the budget,
    # not the one validation said was best. Only ever fires against a validation block.
    restored_from_epoch: int | None = None
    if val_loader is not None and best["epoch"] is not None:
        import torch

        state = None
        if best_path is not None and best_path.exists():
            state = torch.load(best_path, map_location="cpu", weights_only=False)["model"]
        elif best["state"] is not None:
            state = best["state"]
        if state is not None:
            net.load_state_dict(state)
            restored_from_epoch = int(best["epoch"])
            _log(
                f"  restored best-validation weights from epoch {restored_from_epoch}"
                f" (val RMSE {best['rmse']:.4g}) before scoring test"
            )

    _log("evaluating on train + the time-blocked holdout ...")
    metrics = evaluate_model(net, test_loader, cell)
    train_metrics = evaluate_model(net, train_loader, cell)
    val_metrics = evaluate_model(net, val_loader, cell) if val_loader is not None else {}
    # baseline the model must beat: predict train-mean for every test row
    test_true = test_df[target].to_numpy()
    baseline_pred = np.full_like(test_true, float(train_df[target].mean()))
    baseline_metrics = regression_metrics(test_true, baseline_pred)
    if plots_dir is not None:
        _save_holdout_plots(net, test_loader, cell, test_df.index, Path(plots_dir))
    _log(f"done in {time.perf_counter() - t0:.1f}s total")

    report = TrainReport(
        cell=cell.key,
        n_train=len(train_df),
        n_test=len(test_df),
        input_dim=len(input_cols),
        epochs=config.training.epochs,
        final_train_loss=history[-1] if history else float("nan"),
        metrics=metrics,
        train_metrics=train_metrics,
        baseline_metrics=baseline_metrics,
        target_train_std=float(train_df[target].std()),
        target_test_std=float(test_df[target].std()),
        train_loss_history=tuple(history),
        holdout_trajectory=tuple(holdout_trajectory),
        n_val=n_val,
        val_metrics=val_metrics,
        eval_split=eval_split,
        best_epoch=restored_from_epoch,
    )
    run_id = tracker.log_run(config, cell, report, net)
    if run_id is not None:
        _log(f"  logged to MLflow ({config.tracking.tracking_uri}) run={run_id}")

    if recorder is not None:
        paths = recorder.record(
            train_measurements(
                report,
                config,
                cell,
                y_true=test_true,
                y_pred=predict_arrays(net, test_loader, cell)[1],
                test_index=test_df.index,
                elapsed_s=time.perf_counter() - t0,
                train_elapsed_s=train_elapsed_s,
                impute_report=impute_report,
                resumed=resumed,
            )
        )
        _log(f"  recorded {len(paths)} measurement artifact(s)")
    return (report, net) if return_model else report


def train_measurements(
    report: TrainReport,
    config: FullConfig,
    cell: Cell,
    *,
    y_true,
    y_pred,
    test_index,
    elapsed_s: float,
    train_elapsed_s: float | None = None,
    impute_report: dict[str, Any] | None = None,
    resumed: bool = False,
) -> "Measurements":
    """Everything one training run measured, separated by how it must be persisted.

    Pure: it builds a record and writes nothing. Split out of :func:`run_training` so the mapping
    from a run to its raw values is readable in one place, and testable without training.

    ``series`` carries the values that used to be dropped -- one entry per epoch, all of them.
    ``tables`` carries the per-row holdout residuals, so any later slicing (era split, cap
    sensitivity, block bootstrap) is free and needs no rerun. Aggregates ride in ``scalars``
    ALONGSIDE the raw values, never instead of them.
    """
    import numpy as np
    import pandas as pd

    from xfel.measure import Measurements

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    series: dict[str, object] = {"train_loss": list(report.train_loss_history)}
    if report.holdout_trajectory:
        series["holdout_epoch"] = [epoch for epoch, _m in report.holdout_trajectory]
        for key in sorted(report.holdout_trajectory[0][1]):
            series[f"holdout_{key}"] = [m[key] for _e, m in report.holdout_trajectory]

    residuals = pd.DataFrame(
        {"y_true": y_true, "y_pred": y_pred, "residual": y_pred - y_true},
        index=pd.DatetimeIndex(test_index, name="timestamp"),
    )

    return Measurements(
        stage="train",
        scalars={
            "cell": report.cell,
            "n_train": report.n_train,
            "n_test": report.n_test,
            "input_dim": report.input_dim,
            "epochs": report.epochs,
            "final_train_loss": report.final_train_loss,
            "target_train_std": report.target_train_std,
            "target_test_std": report.target_test_std,
            "elapsed_s": elapsed_s,
            "train_elapsed_s": train_elapsed_s,
            # The number that sizes the next job. None when the caller did not time training.
            # None on a resumed run: elapsed covers only the epochs this session actually ran,
            # so dividing by the full budget would undersize the next job. Delete the checkpoint
            # and re-probe for a clean rate.
            "seconds_per_epoch": (
                train_elapsed_s / report.epochs
                if train_elapsed_s is not None and report.epochs and not resumed
                else None
            ),
            "resumed_from_checkpoint": resumed,
            **{f"test_{k}": v for k, v in report.metrics.items()},
            **{f"train_{k}": v for k, v in report.train_metrics.items()},
            **{f"baseline_{k}": v for k, v in report.baseline_metrics.items()},
            **{f"val_{k}": v for k, v in report.val_metrics.items()},
        },
        series=series,
        tables={"holdout_residuals": residuals},
        provenance={
            "stage": "train",
            "cell": cell.key,
            "line": cell.line,
            "target_pv": target_for(cell.line),
            "units": "mJ",
            "n": int(report.n_test),
            "slice": "time-blocked holdout, per cell",
            "recipe_epochs": config.training.epochs,
            "learning_rate": config.training.learning_rate,
            "batch_size": config.training.batch_size,
            "weight_decay": config.training.weight_decay,
            "seed": config.training.seed,
            "device": config.training.device,
            "loss_function": config.training.loss_function,
            "distribution": config.model.distribution,
            "trunk_dims": list(config.model.trunk_dims),
            "head_dims": list(config.model.head_dims),
            "dropout": config.model.dropout,
            "test_fraction": config.data.test_fraction,
            "split_embargo": config.data.split_embargo,
            "delivery_floor": config.data.delivery_floor,
            "target_validity_cap": config.data.target_validity_cap,
            "fit_selection_on_train": config.data.fit_selection_on_train,
            "fit_fences_on_train": config.data.fit_fences_on_train,
            "cell_safe_fit_block": config.data.cell_safe_fit_block,
            # Imputation is a REPAIR and must be stated, not absorbed: on the v2 SXR corpus a
            # feature PV can be unarchived for a whole span, and a model fitted over filled cells
            # is not the same claim as one fitted over measured ones.
            "impute_report": dict(impute_report or {}),
            # WHICH BLOCK the epoch curve scored, and whether the reported weights are the best
            # epoch or the last. Without these two a reader cannot tell a tuned result from a
            # diagnostic, and the two carry very different claims.
            "eval_split": report.eval_split,
            "n_val": report.n_val,
            "best_epoch": report.best_epoch,
            "weights_reported": "best-validation" if report.best_epoch else "final-epoch",
            "val_fraction": config.data.val_fraction,
            "holdout_start": str(test_index.min()) if len(test_index) else None,
            "holdout_end": str(test_index.max()) if len(test_index) else None,
            "git_describe": git_describe(),
        },
        notes=(
            f"train_loss has one entry per epoch ({len(report.train_loss_history)} of "
            f"{report.epochs}); holdout_* has one entry per mid-run evaluation "
            f"({len(report.holdout_trajectory)}).",
        ),
    )
