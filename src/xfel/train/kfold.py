"""Forward-chaining time k-fold: the error DISTRIBUTION, not one holdout's noisy R^2.

Separate from the single-holdout driver (:mod:`xfel.train.retrain`) because it answers a
different question: each fold trains on an expanding past and tests on the next block, so what
comes back is a spread across folds rather than a single number.

Split out of ``retrain.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.evaluate.metrics import predict_arrays, regression_metrics
from xfel.ingest.collector import ArchiverDataSource
from xfel.model.builder import FelModelBuilder
from xfel.model.dataset import create_dataloaders
from xfel.preprocess.datasets import build_cell_frame
from xfel.preprocess.features import target_for
from xfel.preprocess.impute import impute_scaled_feature_nan
from xfel.preprocess.label.labeler import CalendarFrameLabeler
from xfel.preprocess.preprocessing import apply_scaler, fit_scaler
from xfel.preprocess.split import TimeKFold
from xfel.train.common import _atomic_write_json, _check_schema, _inject_mode_pvs, _log, _slug
from xfel.train.trainer import train_cell

if TYPE_CHECKING:
    from xfel.core.contracts import DataSource, FrameLabeler, ModelBuilder

__all__ = ["KFoldReport", "kfold_report"]


@dataclass(frozen=True)
class KFoldReport:
    """Forward-chaining k-fold scorecard -- the distribution of per-mode error.

    Replaces the single-holdout R^2, noisy on one steady future block: each fold trains
    on an expanding past and tests on the next block.
    """

    cell: str
    n_splits: int
    input_dim: int
    fold_sizes: list[tuple[int, int]]  # (n_train, n_test) per fold
    fold_metrics: list[dict[str, float]]

    def aggregate(self) -> dict[str, tuple[float, float]]:
        """``{metric: (mean, std)}`` across folds (population std; std=0 for 1 fold)."""
        import statistics

        keys = self.fold_metrics[0].keys() if self.fold_metrics else ()
        out: dict[str, tuple[float, float]] = {}
        for key in keys:
            vals = [m[key] for m in self.fold_metrics]
            mean = statistics.fmean(vals)
            std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            out[key] = (mean, std)
        return out

    def summary(self) -> str:
        """Per-fold table plus the mean +/- std aggregate."""
        agg = self.aggregate()
        lines = [
            f"cell={self.cell}  inputs={self.input_dim}  folds={self.n_splits}  "
            f"(forward-chaining time k-fold)",
            f"  {'fold':>4} {'n_train':>8} {'n_test':>7} {'rmse':>10} {'mae':>10} "
            f"{'log_mae':>10} {'r2':>8}",
        ]
        for i, (m, (n_tr, n_te)) in enumerate(zip(self.fold_metrics, self.fold_sizes), 1):
            lines.append(
                f"  {i:>4} {n_tr:>8} {n_te:>7} {m['rmse']:>10.4g} {m['mae']:>10.4g} "
                f"{m['log_mae']:>10.4g} {m['r2']:>8.3g}"
            )
        lines.append("  " + "-" * 62)
        for key in ("rmse", "mae", "log_mae", "r2"):
            mean, std = agg.get(key, (float("nan"), 0.0))
            lines.append(
                f"  {key:>10} : {mean:.4g}  +/- {std:.3g}  (mean over {self.n_splits} folds)"
            )
        lines.append("  Note: R^2 std across folds is the honest read on stability; a single")
        lines.append("        fold's R^2 (esp. a steady block) is the flaky number this replaces.")
        return "\n".join(lines)


def kfold_report(
    config: FullConfig,
    cell: Cell,
    *,
    calendar_csv: str | Path,
    checkpoint_dir: str | Path | None = None,
    plots_dir: str | Path | None = None,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
    model_builder: "ModelBuilder | None" = None,
) -> KFoldReport:
    """Forward-chaining time k-fold train+eval for one ``cell`` (see :class:`KFoldReport`).

    The scaler is fit on each fold's train block only -- no leakage from the held-out block.
    With ``checkpoint_dir`` each completed fold's metrics are persisted and skipped on a
    rerun, and the in-progress fold checkpoints per epoch -- so a preempted k-fold resumes
    at worst one epoch back, not from fold 1. ``plots_dir`` stitches each fold's held-out
    predictions into one truth-vs-prediction timeline PNG (the temporal-instability figure);
    only folds computed this run appear -- a resumed fold's cached JSON holds no predictions.
    The data source / labeler / model builder are injectable (default: archiver-backed).
    """
    data_source = data_source or ArchiverDataSource()
    labeler = labeler or CalendarFrameLabeler()
    model_builder = model_builder or FelModelBuilder(config.model)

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
    clean, input_cols = build_cell_frame(labeled, cell, config.data)
    target = target_for(cell.line)
    if not input_cols:
        raise ValueError(f"no input features survived curation for cell {cell.key!r}")

    n_splits = config.data.kfolds
    _log(f"forward-chaining time k-fold: {n_splits} folds over {len(clean):,} clean rows ...")
    kf = TimeKFold(n_splits=n_splits, embargo=config.data.split_embargo)

    ckdir = None
    if checkpoint_dir is not None:
        ckdir = Path(checkpoint_dir)
        ckdir.mkdir(parents=True, exist_ok=True)

    fold_metrics: list[dict[str, float]] = []
    fold_sizes: list[tuple[int, int]] = []
    plot_folds: list[
        tuple[Any, Any, Any, str]
    ] = []  # (index, y_true, y_pred, label) per fresh fold
    for i, (train_df, test_df) in enumerate(kf.split(clean, time_col=None), 1):
        fold_json = ckdir / f"{_slug(cell)}_fold{i}.json" if ckdir else None
        if fold_json is not None and fold_json.exists():
            cached = json.loads(fold_json.read_text())
            fold_metrics.append(cached["metrics"])
            fold_sizes.append((cached["n_train"], cached["n_test"]))
            _log(f"  fold {i}/{n_splits}: cached (resumed) rmse={cached['metrics']['rmse']:.4g}")
            continue

        scaler = fit_scaler(train_df, columns=input_cols, kind="standard")
        train_s, test_s = apply_scaler(train_df, scaler), apply_scaler(test_df, scaler)
        # Same mean-impute the single-holdout path does: 0.0 in scaled space IS this fold's train
        # mean, so the fill is neutral and no held-out row contributed to it. Without it the v2
        # corpus's unarchived spans make FELDataset reject the fold outright.
        train_s, _tr_rep = impute_scaled_feature_nan(train_s, input_cols)
        test_s, _te_rep = impute_scaled_feature_nan(test_s, input_cols)
        net = model_builder.build(len(input_cols), [cell])
        train_loader, test_loader = create_dataloaders(
            train_s,
            test_s,
            input_cols,
            [target],
            batch_size=config.training.batch_size,
            num_workers=config.training.num_workers,
        )
        fold_ckpt = ckdir / f"{_slug(cell)}_fold{i}.pt" if ckdir else None
        train_cell(
            net,
            train_loader,
            cell,
            epochs=config.training.epochs,
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            freeze_trunk=config.training.freeze_trunk,
            device=config.training.device,
            log_every=0,
            checkpoint_path=fold_ckpt,
        )
        y_true, y_pred = predict_arrays(net, test_loader, cell)
        metrics = regression_metrics(y_true, y_pred)
        fold_metrics.append(metrics)
        fold_sizes.append((len(train_df), len(test_df)))
        if plots_dir is not None:
            plot_folds.append((test_df.index, y_true, y_pred, f"fold {i} (r2={metrics['r2']:.2g})"))
        if fold_json is not None:
            _atomic_write_json(
                fold_json,
                {"metrics": metrics, "n_train": len(train_df), "n_test": len(test_df)},
            )
            if fold_ckpt is not None:
                fold_ckpt.unlink(missing_ok=True)  # fold done; epoch checkpoint no longer needed
        _log(
            f"  fold {i}/{n_splits}: train={len(train_df):,} test={len(test_df):,} "
            f"rmse={metrics['rmse']:.4g} r2={metrics['r2']:.3g}"
        )

    if plots_dir is not None and plot_folds:
        from xfel.evaluate.plots import plot_kfold_timeline

        outdir = Path(plots_dir)
        note = "" if len(plot_folds) == n_splits else f" ({len(plot_folds)}/{n_splits} folds fresh)"
        plot_kfold_timeline(
            plot_folds,
            path=outdir / f"{_slug(cell)}_kfold_timeline.png",
            title=f"{cell.key} -- forward-chaining k-fold holdouts{note}",
            ylabel=f"{target} (mJ)",
        )
        _log(f"  wrote k-fold timeline to {outdir}")
    elif plots_dir is not None:
        # All folds resumed from cached JSON -> no predictions recomputed -> nothing to plot.
        # Say so loudly: a silent no-op reads as "plots failed" (this is the usual cause).
        _log(
            f"  NO timeline written: all folds resumed from {ckdir} (cached metrics carry no "
            f"predictions). Delete that checkpoint dir and rerun to regenerate plots."
        )

    _log(f"done in {time.perf_counter() - t0:.1f}s total")
    return KFoldReport(
        cell=cell.key,
        n_splits=n_splits,
        input_dim=len(input_cols),
        fold_sizes=fold_sizes,
        fold_metrics=fold_metrics,
    )
