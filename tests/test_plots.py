"""Prediction-vs-truth plotting: each figure writes a non-empty PNG. Skipped without matplotlib."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from xfel.evaluate.plots import plot_kfold_timeline, plot_parity, plot_timeseries


def _series(n: int = 200):
    t = pd.date_range("2024-01-01", periods=n, freq="min")
    y_true = np.sin(np.linspace(0, 12, n)) + 5.0
    y_pred = y_true + np.linspace(0, 0.5, n)  # small drifting error
    return t, y_true, y_pred


def _is_png(path) -> bool:
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_timeseries_writes_png(tmp_path):
    t, yt, yp = _series()
    out = plot_timeseries(t, yt, yp, path=tmp_path / "ts.png", title="cell")
    assert _is_png(out)


def test_plot_parity_writes_png(tmp_path):
    _t, yt, yp = _series()
    out = plot_parity(yt, yp, path=tmp_path / "parity.png", title="cell")
    assert _is_png(out)


def test_plot_kfold_timeline_writes_png(tmp_path):
    folds = []
    for i in range(3):
        t, yt, yp = _series(120)
        folds.append((t + pd.Timedelta(hours=2 * i), yt, yp, f"fold {i + 1}"))
    out = plot_kfold_timeline(folds, path=tmp_path / "timeline.png", title="k-fold")
    assert _is_png(out)


def test_timeseries_falls_back_to_sample_index_on_length_mismatch(tmp_path):
    # A too-short timestamp vector must not crash -- the x-axis falls back to a sample index.
    _t, yt, yp = _series(100)
    out = plot_timeseries(
        pd.date_range("2024-01-01", periods=3), yt, yp, path=tmp_path / "fb.png", title="c"
    )
    assert _is_png(out)


def test_timeseries_handles_none_timestamps(tmp_path):
    _t, yt, yp = _series(50)
    out = plot_timeseries(None, yt, yp, path=tmp_path / "none.png", title="c")
    assert _is_png(out)


def test_kfold_timeline_skips_empty_fold(tmp_path):
    t, yt, yp = _series(80)
    folds = [(t, yt, yp, "fold 1"), (t[:0], yt[:0], yp[:0], "fold 2 (empty)")]
    out = plot_kfold_timeline(folds, path=tmp_path / "sparse.png", title="k-fold")
    assert _is_png(out)
