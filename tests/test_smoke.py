"""Golden end-to-end smoke: every stage wired together on synthetic data.

Exercises the real stage APIs in sequence (config -> collect -> label -> curate
-> model -> evaluate) so a break at any seam fails here even when each stage's own
unit tests still pass. No cluster, no meme, no real data files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")  # skip cleanly where the [model] extra is absent

from xfel.core.cell import Cell  # noqa: E402 -- after importorskip guard
from xfel.ingest.archiver import get_data  # noqa: E402
from xfel.core.config import DataConfig, load_config  # noqa: E402
from xfel.preprocess.datasets import build_cell_dataset  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.evaluate.metrics import evaluate_model  # noqa: E402
from xfel.preprocess.label import classify  # noqa: E402
from xfel.model import MultiTaskFELNet, create_dataloaders  # noqa: E402
from xfel.train.trainer import train_cell  # noqa: E402


def _synthetic_labeled_frame(n: int = 120) -> pd.DataFrame:
    """A tagged, time-indexed frame: HXR feature cols + target + primary_class."""
    cols = feature_list("HXR")[:6]
    rng = np.random.default_rng(0)
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="US/Pacific")
    data = {c: rng.normal(size=n) for c in cols}
    # Positive target loosely coupled to the inputs (Softplus output is positive).
    data[TARGET] = np.abs(rng.normal(2.0, 0.5, size=n)) + 0.1 * data[cols[0]]
    frame = pd.DataFrame(data, index=index)
    frame["primary_class"] = "xleap"
    return frame


def test_label_stage_tags_text():
    assert classify("XLEAP taper study").primary_class == "xleap"


def test_collect_pickle_roundtrip(tmp_path):
    frame = _synthetic_labeled_frame(30)
    frame.to_pickle(tmp_path / "hxr_archiver_2026-01.pkl")
    # Build DataConfig directly: a "*.pkl" value via --set would be parsed as a
    # YAML alias. (load_config's --set path is covered in test_config.py.)
    cfg = DataConfig(source="pickle", pickle_dir=str(tmp_path), pickle_pattern="*.pkl")
    loaded = get_data(cfg)
    assert len(loaded) == 30
    assert loaded.index.is_monotonic_increasing


def test_end_to_end_curate_train_evaluate():
    cfg = load_config().data
    cell = Cell("xleap", "HXR", "NC")

    labeled = _synthetic_labeled_frame()
    train_df, test_df = build_cell_dataset(labeled, cell, cfg)

    assert train_df.index.max() < test_df.index.min()  # leakage-safe chronological split
    input_cols = [c for c in train_df.columns if c != TARGET]
    assert input_cols

    net = MultiTaskFELNet(len(input_cols), [cell], trunk_dims=(16, 8), head_dims=(8,))
    train_loader, test_loader = create_dataloaders(
        train_df, test_df, input_cols, [TARGET], batch_size=16
    )

    history = train_cell(net, train_loader, cell, epochs=2, lr=1e-3)
    assert len(history) == 2 and all(np.isfinite(history))

    metrics = evaluate_model(net, test_loader, cell)
    assert np.isfinite(metrics["rmse"]) and np.isfinite(metrics["mae"])

    # Softplus output is strictly positive, physical for a pulse-intensity target.
    net.eval()
    with torch.no_grad():
        x, _ = next(iter(test_loader))
        preds = net(x, cell)
    assert (preds > 0).all()
