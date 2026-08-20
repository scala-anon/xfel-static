"""TimeKFold forward-chaining splitter + the k-fold training report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xfel.preprocess.split import TimeKFold


def _frame(n: int = 100) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="min", tz="US/Pacific")
    return pd.DataFrame({"x": np.arange(n, dtype=float)}, index=idx)


def test_yields_n_splits_folds():
    kf = TimeKFold(n_splits=5)
    folds = list(kf.split(_frame(120)))
    assert len(folds) == 5


def test_train_grows_and_stays_in_the_past():
    kf = TimeKFold(n_splits=4)
    prev_train = -1
    for train, test in kf.split(_frame(100)):
        assert len(train) > prev_train  # expanding window
        prev_train = len(train)
        assert train.index.max() < test.index.min()  # no future leak
        assert len(test) > 0


def test_last_fold_absorbs_the_remainder():
    # 103 rows, 4 folds -> block=20; folds 1..3 test 20 rows, last tests 103-80=23.
    kf = TimeKFold(n_splits=4)
    tests = [len(test) for _train, test in kf.split(_frame(103))]
    assert tests[:-1] == [20, 20, 20]
    assert tests[-1] == 23


def test_embargo_drops_boundary_train_rows():
    no_gap = list(TimeKFold(n_splits=3, embargo="0s").split(_frame(80)))
    gap = list(TimeKFold(n_splits=3, embargo="5min").split(_frame(80)))
    # An embargo can only remove train rows near each test boundary, never add.
    assert all(len(g[0]) <= n[0].shape[0] for g, n in zip(gap, no_gap))
    assert any(len(g[0]) < len(n[0]) for g, n in zip(gap, no_gap))


def test_too_few_rows_raises():
    with pytest.raises(ValueError, match="need >="):
        list(TimeKFold(n_splits=5).split(_frame(3)))


def test_n_splits_must_be_at_least_two():
    with pytest.raises(ValueError, match="n_splits"):
        TimeKFold(n_splits=1)


# --- the training-side k-fold report ----------------------------------------
torch = pytest.importorskip("torch")

from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.train.retrain import KFoldReport  # noqa: E402


class _FakeSource:
    """Injectable DataSource returning a fixed synthetic frame (no archiver pull)."""

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def get_data(self, _cfg):
        return self._frame


class _FakeLabeler:
    """Injectable FrameLabeler tagging every row 'sase' (delivery/taper args accepted, unused)."""

    def label(self, df, _csv, *, line, floor=0.0, use_taper=False, use_mode_pv=False):
        out = df.copy()
        out["primary_class"] = "sase"
        out["line"], out["machine"] = line, "NC"
        return out


def _fake_collaborators(n: int = 150):
    """A (_FakeSource, _FakeLabeler) pair over a synthetic full-schema HXR frame."""
    feats = feature_list("HXR")  # full schema -- run.py validates every column is present
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-07-01", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats, index=idx)
    frame[TARGET] = np.abs(rng.normal(loc=2.0, scale=0.5, size=n))
    return _FakeSource(frame), _FakeLabeler()


def test_kfold_report_aggregate_mean_and_std():
    metrics = [
        {"rmse": 1.0, "mae": 0.5, "log_mae": 0.1, "r2": 0.8},
        {"rmse": 3.0, "mae": 1.5, "log_mae": 0.3, "r2": 0.4},
    ]
    report = KFoldReport(
        cell="sase|HXR|NC",
        n_splits=2,
        input_dim=4,
        fold_sizes=[(10, 5), (15, 5)],
        fold_metrics=metrics,
    )
    agg = report.aggregate()
    assert agg["rmse"][0] == pytest.approx(2.0)  # mean
    assert agg["rmse"][1] == pytest.approx(1.0)  # population std of {1,3}
    assert "mean over 2 folds" in report.summary()


def test_kfold_report_end_to_end():
    """The real fold/train/eval loop, with the data pull + labeler injected as fakes."""
    from xfel.train import retrain as run_mod

    source, labeler = _fake_collaborators()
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
    report = run_mod.kfold_report(
        cfg,
        Cell("sase", "HXR", "NC"),
        calendar_csv="unused",
        data_source=source,
        labeler=labeler,
    )
    assert report.n_splits == 3
    assert len(report.fold_metrics) == 3
    assert report.input_dim > 0  # low-variance selection may prune a few columns
    assert all(np.isfinite(m["rmse"]) for m in report.fold_metrics)


_PLOT_OVERRIDES = [
    "training.epochs=1",
    "training.batch_size=16",
    "model.trunk_dims=[8, 4]",
    "model.head_dims=[4]",
]


def test_kfold_report_writes_timeline_plot(tmp_path):
    pytest.importorskip("matplotlib")
    from xfel.train import retrain as run_mod

    source, labeler = _fake_collaborators()
    _meta, cfg = load_recipe(
        "sase_hxr", overrides=["data.kfolds=3", "data.split_embargo=0s", *_PLOT_OVERRIDES]
    )
    run_mod.kfold_report(
        cfg,
        Cell("sase", "HXR", "NC"),
        calendar_csv="unused",
        plots_dir=tmp_path,
        data_source=source,
        labeler=labeler,
    )
    pngs = list(tmp_path.glob("*_kfold_timeline.png"))
    assert len(pngs) == 1 and pngs[0].read_bytes()[:4] == b"\x89PNG"


def test_run_training_writes_holdout_plots(tmp_path):
    pytest.importorskip("matplotlib")
    from xfel.train import retrain as run_mod

    source, labeler = _fake_collaborators()
    _meta, cfg = load_recipe("sase_hxr", overrides=_PLOT_OVERRIDES)
    run_mod.run_training(
        cfg,
        Cell("sase", "HXR", "NC"),
        calendar_csv="unused",
        plots_dir=tmp_path,
        data_source=source,
        labeler=labeler,
    )
    names = {p.name for p in tmp_path.glob("*.png")}
    assert any("timeseries" in n for n in names) and any("parity" in n for n in names)
