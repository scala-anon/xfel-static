"""Static capacity ablation: per-cell heads (arm A) vs one head + mode-as-feature (arm B).

Both arms train on the IDENTICAL pooled, curated, single-scaler-scaled rows for the same
epochs/optimizer; the sole difference is representational capacity. Arm A routes each row to
its cell's head (:class:`MultiTaskFELNet` with n_cells heads, no mode feature). Arm B routes
every row through a single ``all`` head, its input vector carrying a deterministic mode one-hot
(one column per distinct cell mode). If B matches A on static diagonal RMSE, the per-cell heads
do not earn their keep through capacity -- they earn it through update locality (the continual
stage's argument). Data prep mirrors the shared ``prepare_cells`` path so the training and
results are comparable. Behind the ``[model]`` extra (torch).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import torch

from xfel.train.ablation.results import AblationCellResult, AblationComparison
from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.preprocess.features import target_for
from xfel.preprocess.prepare import PreparedCells, prepare_cells
from xfel.evaluate.metrics import evaluate_model
from xfel.model.dataset import capped_loader
from xfel.model.net import MultiTaskFELNet
from xfel.train.trainer import resolve_device
from xfel.train.loading import load_and_label
from xfel.model.builder import FelModelBuilder

if TYPE_CHECKING:
    from xfel.core.contracts import DataSource, FrameLabeler, ModelBuilder

__all__ = [
    "ABLATION_RESULT_JSON",
    "AblationData",
    "AblationCellResult",
    "AblationComparison",
    "dump_ablation_json",
    "run_ablation_multiseed",
]

ABLATION_RESULT_JSON = "ablation_result.json"

# The ablation's prepared-data type IS the shared per-cell holdout phase; kept as a public
# alias so ``ar.AblationData`` (imported by tests) still resolves.
AblationData = PreparedCells


def dump_ablation_json(result: AblationComparison, out_dir: str | Path) -> Path:
    """Atomically write the per-seed ablation result to ``out_dir/ablation_result.json``.

    Atomic (tmp + rename) for the same reason the grid dump is: a preempted-and-requeued task must
    not be able to leave a torn file behind for a later read.
    """
    import json

    from xfel.core.atomic import atomic_write

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ABLATION_RESULT_JSON
    payload = json.dumps(result.to_dict(), indent=2)
    atomic_write(path, lambda tmp: Path(tmp).write_text(payload))
    print(f"[xfel] ablation result JSON -> {path}", flush=True)
    return path


# --- data preparation --------------------------------------------------------
def _prepare_ablation_frames(
    config: FullConfig,
    cells: Sequence[Cell],
    calendar_csv: str | Path,
    *,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
) -> AblationData:
    """Load -> label -> prepare per-cell holdouts (seed-free) via the shared prepare phase.

    The union-curate -> one-scaler -> per-cell time-split is :func:`xfel.preprocess.prepare.prepare_cells`
    (shared with the continual stage, so the two results are comparable). The data source and
    labeler are injectable (default: archiver-backed collaborators).
    """
    labeled = load_and_label(config, cells, calendar_csv, data_source=data_source, labeler=labeler)
    return prepare_cells(labeled, cells, config)


def _mode_onehot_cols(cells: Sequence[Cell]) -> list[str]:
    """Deterministic ``mode__<mode>`` column names, one per distinct cell mode (sorted)."""
    return [f"mode__{mode}" for mode in sorted({c.mode for c in cells})]


def _augment(frame: pd.DataFrame, cell_mode: str, mode_cols: Sequence[str]) -> pd.DataFrame:
    """Copy ``frame`` with each ``mode__<m>`` column set to 1.0 iff ``m == cell_mode``, else 0.0."""
    out = frame.copy()
    hot = f"mode__{cell_mode}"
    for col in mode_cols:
        out[col] = 1.0 if col == hot else 0.0
    return out


# --- joint training ----------------------------------------------------------
def _train_joint(
    model: MultiTaskFELNet,
    items: Sequence[tuple[Cell, pd.DataFrame, Sequence[str]]],
    target: str,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: Any,
) -> None:
    """Jointly train ``model`` on all ``items`` -- ``(route_cell, frame, input_cols)`` triples.

    One Adam over all params. Each epoch collects every batch from every item as
    ``(route_cell, x, y)``, shuffles that combined list with an epoch-seeded RNG (deterministic
    but varying per epoch), then steps each -- interleaving cells within an epoch so the trunk
    isn't biased toward whichever cell trained last.
    """
    from torch import nn
    from torch.utils.data import DataLoader

    if epochs <= 0:
        return
    dev = device
    loaders: list[tuple[Cell, DataLoader]] = []
    for route_cell, frame, input_cols in items:
        loaders.append(
            (
                route_cell,
                capped_loader(frame, input_cols, target, batch_size=batch_size, shuffle=True),
            )
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        batches: list[tuple[Cell, torch.Tensor, torch.Tensor]] = []
        for route_cell, loader in loaders:
            for x, y in loader:
                batches.append((route_cell, x, y))
        # Epoch-seeded permutation: order varies across epochs but is reproducible.
        generator = torch.Generator().manual_seed(epoch)
        order = torch.randperm(len(batches), generator=generator).tolist()
        for i in order:
            route_cell, x, y = batches[i]
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(dev), route_cell), y.to(dev))
            loss.backward()
            optimizer.step()


def run_ablation_multiseed(
    config: FullConfig,
    cells: Sequence[Cell],
    *,
    calendar_csv: str | Path,
    n_seeds: int,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
    model_builder: "ModelBuilder | None" = None,
) -> AblationComparison:
    """Run the static per-cell-heads vs mode-as-feature ablation over ``n_seeds`` seeds.

    Data is prepared once (seed-free) and reused; only weight init / SGD order vary by seed.
    Seeds are ``training.seed + i`` (reproducible). Both arms use identical pooled/scaled rows
    and the same epochs/optimizer -- the sole difference is the architecture. The data source /
    labeler / model builder are injectable (default: archiver-backed collaborators).
    """
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    builder = model_builder or FelModelBuilder(config.model)
    data = _prepare_ablation_frames(
        config, cells, calendar_csv, data_source=data_source, labeler=labeler
    )
    target = target_for(data.line)
    present_cells = list(data.per_cell_frames)
    input_cols = list(data.input_cols)
    input_dim = len(input_cols)
    blind_cell = data.blind_cell

    mode_cols = _mode_onehot_cols(present_cells)
    aug_input_cols = [*input_cols, *mode_cols]
    # Precompute arm-B augmented train/test frames per cell (mode one-hot appended).
    aug_frames: dict[Cell, tuple[pd.DataFrame, pd.DataFrame]] = {
        cell: (
            _augment(train_df, cell.mode, mode_cols),
            _augment(test_df, cell.mode, mode_cols),
        )
        for cell, (train_df, test_df) in data.per_cell_frames.items()
    }

    seeds = tuple(config.training.seed + i for i in range(n_seeds))
    device = resolve_device(config.training.device)
    epochs = config.training.epochs
    lr = config.training.learning_rate
    weight_decay = config.training.weight_decay
    batch_size = config.training.batch_size

    per_cell = {
        cell.key: AblationCellResult(cell=cell.key, arm_a_rmse=[], arm_b_rmse=[], arm_c_rmse=[])
        for cell in present_cells
    }

    # Arm C step budget. A separate per-cell model sees only that cell's rows, so at equal EPOCHS a
    # rare cell would get a fraction of the optimizer steps arms A/B get -- xleap is ~8% of the
    # corpus, so it would take ~8% of the updates and "separation is worse" would really be
    # "separation was trained 12x less". D-3 hit the same trap on the learning curve and the fix is
    # the same: equalize STEPS, not epochs. So each cell's epoch count is scaled by how much smaller
    # its block is, leaving total updates matched to the pooled arms.
    def _batches(n_rows: int) -> int:
        return max(1, -(-n_rows // max(1, batch_size)))

    pooled_steps = epochs * sum(_batches(len(data.per_cell_frames[c][0])) for c in present_cells)

    for seed in seeds:
        # --- arm A: per-cell heads, no mode feature ---
        torch.manual_seed(seed)
        model_a = builder.build(input_dim, present_cells).to(device)
        items_a = [(cell, data.per_cell_frames[cell][0], input_cols) for cell in present_cells]
        _train_joint(
            model_a,
            items_a,
            target,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            device=device,
        )
        for cell in present_cells:
            test_df = data.per_cell_frames[cell][1]
            loader = capped_loader(
                test_df, input_cols, target, batch_size=batch_size, shuffle=False
            )
            per_cell[cell.key].arm_a_rmse.append(evaluate_model(model_a, loader, cell)["rmse"])

        # --- arm B: single head + mode-as-feature ---
        torch.manual_seed(seed)
        model_b = builder.build(input_dim + len(mode_cols), [blind_cell]).to(device)
        items_b = [(blind_cell, aug_frames[cell][0], aug_input_cols) for cell in present_cells]
        _train_joint(
            model_b,
            items_b,
            target,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            device=device,
        )
        for cell in present_cells:
            aug_test_df = aug_frames[cell][1]
            loader = capped_loader(
                aug_test_df, aug_input_cols, target, batch_size=batch_size, shuffle=False
            )
            per_cell[cell.key].arm_b_rmse.append(
                evaluate_model(model_b, loader, blind_cell)["rmse"]
            )

        # --- arm C: one COMPLETELY separate model per cell (own trunk + own head, its rows only) ---
        # Arms A and B both share a trunk across modes; A splits only the head, B not even that. So
        # neither tests full separation -- which is exactly what the per-cell GBT does when it beats a
        # target-history climatology on xleap (+0.151) while our shared-trunk model loses. On an
        # imbalanced corpus a shared trunk is dominated by the common mode, so the rare mode may be
        # better served by its own model than by its own head. Appended LAST and reseeded per cell, so
        # arms A/B are bit-for-bit unaffected (the golden test pins them).
        for cell in present_cells:
            train_df, test_df = data.per_cell_frames[cell]
            torch.manual_seed(seed)
            model_c = builder.build(input_dim, [cell]).to(device)
            cell_steps = _batches(len(train_df))
            epochs_c = max(1, round(pooled_steps / max(1, cell_steps)))
            _train_joint(
                model_c,
                [(cell, train_df, input_cols)],
                target,
                epochs=epochs_c,
                lr=lr,
                weight_decay=weight_decay,
                batch_size=batch_size,
                device=device,
            )
            loader = capped_loader(
                test_df, input_cols, target, batch_size=batch_size, shuffle=False
            )
            per_cell[cell.key].arm_c_rmse.append(evaluate_model(model_c, loader, cell)["rmse"])

    return AblationComparison(
        cells=tuple(c.key for c in present_cells),
        seeds=seeds,
        per_cell=per_cell,
        notes=data.notes,
    )
