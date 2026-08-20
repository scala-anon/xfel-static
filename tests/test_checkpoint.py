"""Checkpoint/resume: epoch-level in train_cell, fold-level in kfold_report."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.model import MultiTaskFELNet  # noqa: E402
from xfel.train.trainer import train_cell  # noqa: E402

_CELL = Cell("sase", "HXR", "NC")


def _net(in_dim: int = 6):
    return MultiTaskFELNet(input_size=in_dim, cells=[_CELL], trunk_dims=(8, 4), head_dims=(4,))


def _loader(n: int = 16, in_dim: int = 6):
    x = torch.randn(n, in_dim)
    y = torch.rand(n, 1)
    return DataLoader(TensorDataset(x, y), batch_size=4)


def test_train_cell_writes_checkpoint_and_resumes(tmp_path):
    ckpt = tmp_path / "c.pt"
    h1 = train_cell(_net(), _loader(), _CELL, epochs=2, lr=1e-2, checkpoint_path=ckpt, log_every=0)
    assert ckpt.exists() and len(h1) == 2

    # A fresh model resumes from the checkpoint and only runs the remaining epochs.
    h2 = train_cell(_net(), _loader(), _CELL, epochs=5, lr=1e-2, checkpoint_path=ckpt, log_every=0)
    assert len(h2) == 5  # 2 resumed + 3 new
    assert h2[:2] == pytest.approx(h1)  # the resumed prefix is the saved history


def test_train_cell_completed_checkpoint_trains_nothing(tmp_path):
    ckpt = tmp_path / "c.pt"
    train_cell(_net(), _loader(), _CELL, epochs=3, lr=1e-2, checkpoint_path=ckpt, log_every=0)
    # Re-running at the same epoch count loads state and does zero epochs.
    h = train_cell(_net(), _loader(), _CELL, epochs=3, lr=1e-2, checkpoint_path=ckpt, log_every=0)
    assert len(h) == 3


def test_checkpoint_is_atomic_no_partial_file(tmp_path):
    # After a normal save there is a live file and no leftover .tmp.
    ckpt = tmp_path / "c.pt"
    train_cell(_net(), _loader(), _CELL, epochs=1, lr=1e-2, checkpoint_path=ckpt, log_every=0)
    assert ckpt.exists()
    assert not (tmp_path / "c.pt.tmp").exists()


# --- k-fold fold-level resume -----------------------------------------------
class _FakeSource:
    """Injectable DataSource returning a fixed synthetic frame (no archiver pull)."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def get_data(self, _cfg):
        return self._frame


class _FakeLabeler:
    """Injectable FrameLabeler tagging every row 'sase'."""

    def label(self, df, _csv, *, line, floor=0.0, use_taper=False, use_mode_pv=False):
        return df.assign(primary_class="sase", line=line, machine="NC")


def _fake_kfold_env():
    """Build injectable (source, labeler) over synthetic HXR rows + the k-fold cfg."""
    feats = feature_list("HXR")
    n = 150
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-07-01", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats, index=idx)
    frame[TARGET] = np.abs(rng.normal(loc=2.0, scale=0.5, size=n))

    _meta, cfg = load_recipe(
        "sase_hxr",
        overrides=[
            "data.kfolds=3",
            "data.split_embargo=0s",
            "training.epochs=1",
            "training.batch_size=16",
            "model.trunk_dims=[8, 4]",
            "model.head_dims=[4]",
        ],
    )
    return _FakeSource(frame), _FakeLabeler(), cfg


def test_kfold_resume_skips_completed_folds(monkeypatch, tmp_path):
    from xfel.train import retrain as run_mod

    source, labeler, cfg = _fake_kfold_env()
    ckdir = tmp_path / "ck"

    r1 = run_mod.kfold_report(
        cfg, _CELL, calendar_csv="x", checkpoint_dir=ckdir, data_source=source, labeler=labeler
    )
    assert len(list(ckdir.glob("*_fold*.json"))) == 3  # every fold persisted

    # On rerun, no fold should train again -- a train_cell call now would be a bug.
    def _boom(*_a, **_k):
        raise AssertionError("train_cell called -- a completed fold was not resumed from cache")

    monkeypatch.setattr(run_mod, "train_cell", _boom)
    r2 = run_mod.kfold_report(
        cfg, _CELL, calendar_csv="x", checkpoint_dir=ckdir, data_source=source, labeler=labeler
    )
    assert r2.fold_metrics == r1.fold_metrics
    assert r2.fold_sizes == r1.fold_sizes
