"""Arm B as a standalone training run: one shared head, mode one-hot on the input.

WHY. The recorded 5-seed SXR ablation put arm B ahead of arm A on both cells. The ablation is a
comparison harness though -- fixed budget, final RMSE only, no residuals, no resume. This path
trains arm B on its own with the instrumentation the single-cell driver has.

The property that matters most here is **comparability**: arm B trained by this driver must be the
same construction as arm B inside the ablation, or the numbers cannot be put beside each other.
That is why the one-hot helpers are IMPORTED from ``ablation/run.py`` rather than re-derived, and
why the first test asserts exactly that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.measure import InMemoryRecorder  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.train.ablation.run import _augment, _mode_onehot_cols  # noqa: E402
from xfel.train.mode_feature import run_mode_feature_training  # noqa: E402

CELLS = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
MODE_COL = "primary_class"


def _frame(n: int = 480):
    """Two modes interleaved in time, so the pooled split cuts across both."""
    feats = feature_list("HXR")
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-07-01", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats, index=idx)
    modes = np.where((np.arange(n) // 40) % 2 == 0, "sase", "xleap")
    offset = np.where(modes == "xleap", 5.0, 1.0)
    frame[TARGET] = np.abs(rng.normal(offset, 0.3, size=n))
    frame[MODE_COL] = modes
    frame["line"] = "HXR"
    frame["machine"] = "NC"
    frame["delivered"] = True
    return frame


class _FakeSource:
    def __init__(self, frame):
        self._frame = frame

    def get_data(self, _cfg):
        return self._frame


class _FakeLabeler:
    """The frame already carries primary_class/line/machine, so labelling is a pass-through.

    The signature must match ``FrameLabeler`` exactly -- ``load_and_label`` passes ``machine=``,
    which an under-specified fake silently rejects.
    """

    def label(self, df, _csv, *, line, floor=0.0, machine=None, use_taper=False, use_mode_pv=False):
        return df


def _cfg(**overrides):
    opts = [
        "data.test_fraction=0.25",
        "data.split_embargo=0s",
        "training.epochs=4",
        "training.batch_size=32",
        "training.learning_rate=0.01",
        "model.trunk_dims=[8, 4]",
        "model.head_dims=[4]",
    ]
    opts += [f"{k}={v}" for k, v in overrides.items()]
    _meta, cfg = load_recipe("sase_hxr", overrides=opts)
    return cfg


def _run(cfg, *, eval_every: int = 0, recorder=None, ckdir=None):
    return run_mode_feature_training(
        cfg,
        CELLS,
        calendar_csv="unused",
        data_source=_FakeSource(_frame()),
        labeler=_FakeLabeler(),
        eval_every=eval_every,
        recorder=recorder,
        checkpoint_dir=ckdir,
    )


# --- comparability with the ablation's arm B --------------------------------------------------
def test_the_one_hot_construction_is_the_ablation_s_own():
    """DERIVED, and it is the property that makes the two runs comparable.

    Column NAMES, ORDER and encoding all come from ``ablation/run.py``. A re-derived one-hot here
    -- different ordering, different names -- would silently produce a different input vector and
    the numbers could not be placed beside the recorded ablation's arm_b_rmse.
    """
    assert _mode_onehot_cols(CELLS) == ["mode__sase", "mode__xleap"]

    frame = pd.DataFrame({"a": [1.0, 2.0]})
    aug = _augment(frame, "xleap", _mode_onehot_cols(CELLS))
    assert list(aug["mode__sase"]) == [0.0, 0.0]
    assert list(aug["mode__xleap"]) == [1.0, 1.0]


def test_the_input_width_is_features_plus_one_column_per_mode():
    """DERIVED. Arm B's model takes ``input_dim + n_modes``; arm A takes ``input_dim``. That extra
    width IS where the mode information enters."""
    report = _run(_cfg())
    assert len(report.mode_cols) == 2
    # The fixture carries the FULL HXR feature list as N(0,1) draws, so nothing is dropped as
    # low-variability and every candidate survives curation. Derived, not hardcoded.
    assert report.input_dim == len(feature_list("HXR"))


# --- one head, pooled rows --------------------------------------------------------------------
def test_both_cells_are_scored_through_the_single_shared_head():
    """DERIVED. Arm B has no per-cell head, so every cell is evaluated through the ``all`` head.
    Per-cell metrics still appear -- a single pooled number would hide whether the shared head
    serves the rare mode at all."""
    report = _run(_cfg())
    assert set(report.cells) == {"sase|HXR|NC", "xleap|HXR|NC"}
    assert set(report.per_cell_scaled) == set(report.cells)
    assert set(report.per_cell_mj) == set(report.cells)


def test_the_pooled_train_block_holds_rows_from_both_cells():
    """DERIVED. 480 rows, test_fraction 0.25 per cell -> ~360 pooled train rows. If pooling failed
    the head would train on one mode and the one-hot would be constant."""
    report = _run(_cfg())
    assert report.n_train > 300
    assert report.n_test > 100


# --- both unit systems, kept apart ------------------------------------------------------------
def test_metrics_are_reported_in_scaled_AND_physical_units():
    """DERIVED, and this is CLAUDE.md's unit-mismatch trap made structural.

    ``prepare_cells`` min-max scales the target, so the model scores in scaled space -- the
    ablation's space. Physical mJ is what the single-cell run reports. Both are emitted, named
    apart, so neither can be quietly compared to the other.
    """
    report = _run(_cfg())
    for key in report.cells:
        assert "rmse" in report.per_cell_scaled[key]
        assert "rmse" in report.per_cell_mj[key]
    # The two systems must actually differ, or the scaling was a no-op and the label is a lie.
    key = report.cells[0]
    assert report.per_cell_scaled[key]["rmse"] != report.per_cell_mj[key]["rmse"]


def test_a_baseline_is_reported_in_physical_units():
    """DERIVED. Predict the pooled train mean for every test row -- the R^2=0 line the model has
    to beat to be worth anything."""
    report = _run(_cfg())
    for key in report.cells:
        assert report.baseline_mj[key]["rmse"] > 0


# --- instrumentation, matching the single-cell path -------------------------------------------
def test_every_epoch_survives():
    """The defect fixed on the single-cell path, not reintroduced here."""
    report = _run(_cfg())
    assert len(report.train_loss_history) == 4


def test_the_epoch_curve_scores_validation_when_configured():
    """DERIVED. With a validation block the mid-run curve is on VALIDATION, so choosing an epoch
    from it does not touch the reported test block."""
    report = _run(_cfg(**{"data.val_fraction": 0.25}), eval_every=2)
    assert report.eval_split == "validation"
    assert [e for e, _m in report.holdout_trajectory] == [2, 4]
    assert report.n_val > 0


def test_without_a_validation_block_the_curve_is_test_and_is_labelled_so():
    """DERIVED. Allowed as a diagnostic, but it must be recorded -- otherwise a reader cannot tell
    a tuned result from one selected on the block being reported."""
    report = _run(_cfg(), eval_every=2)
    assert report.eval_split == "test"
    assert report.best_epoch is None


def test_the_trajectory_survives_a_requeue(tmp_path):
    """The preemption guarantee, driven rather than asserted -- ad:ard-online timeouts and node
    failures both land here, and a partial curve looks like data."""
    ckdir = tmp_path / "ck"
    first = _run(_cfg(**{"data.val_fraction": 0.25}), eval_every=2, ckdir=ckdir)
    assert [e for e, _m in first.holdout_trajectory] == [2, 4]

    resumed = _run(
        _cfg(**{"data.val_fraction": 0.25, "training.epochs": 8}), eval_every=2, ckdir=ckdir
    )
    assert [e for e, _m in resumed.holdout_trajectory] == [2, 4, 6, 8]
    assert len(resumed.train_loss_history) == 8


def test_the_measurements_carry_per_cell_residuals_and_both_unit_systems(tmp_path):
    """One residual table per cell, each with timestamps and BOTH unit systems, so the arms can be
    era-split and bootstrapped later -- which the ablation's summary-only output can never be."""
    recorder = InMemoryRecorder()
    report = _run(_cfg(**{"data.val_fraction": 0.25}), eval_every=2, recorder=recorder)
    m = recorder.by_stage("train")

    assert len(m.tables) == len(report.cells)
    for table in m.tables.values():
        assert list(table.columns) == [
            "y_true_mJ",
            "y_pred_mJ",
            "residual_mJ",
            "y_true_scaled",
            "y_pred_scaled",
        ]
        assert isinstance(table.index, pd.DatetimeIndex)

    assert m.provenance["arm"].startswith("B ")
    assert m.provenance["mode_cols"] == ["mode__sase", "mode__xleap"]
    assert m.provenance["eval_split"] == "validation"
    assert len(m.series["train_loss"]) == 4


def test_the_summary_warns_about_the_two_unit_systems():
    """A reader who compares scaled RMSE to the single-cell run's mJ figure gets a wrong answer
    that looks plausible. The summary says so where it will actually be read."""
    text = _run(_cfg()).summary()
    assert "scaled" in text and "mJ" in text
    assert "Never mix" in text


# --- agreement plots --------------------------------------------------------------------------
def test_each_cell_gets_its_own_agreement_plots(tmp_path):
    """The regression. Arm B routes every row through the ``all`` head, so stemming the filename on
    that head gave BOTH cells the same path and the second silently overwrote the first -- leaving
    one figure that looked like a complete result.
    """
    run_mode_feature_training(
        _cfg(),
        CELLS,
        calendar_csv="unused",
        data_source=_FakeSource(_frame()),
        labeler=_FakeLabeler(),
        plots_dir=tmp_path,
    )
    written = sorted(p.name for p in tmp_path.glob("*.png"))
    assert written == [
        "sase__HXR__NC_agreement_parity.png",
        "sase__HXR__NC_agreement_timeseries.png",
        "xleap__HXR__NC_agreement_parity.png",
        "xleap__HXR__NC_agreement_timeseries.png",
    ], f"expected one pair per cell, got {written}"
    assert all(p.stat().st_size > 0 for p in tmp_path.glob("*.png"))


def test_the_plotted_values_are_physical_mJ_not_scaled(tmp_path, monkeypatch):
    """The second bug: arm B scores in the target scaler's space, so plotting raw model output
    under a "(mJ)" axis label puts a scaled number under a physical unit. Captured by intercepting
    the plot call and checking the values against the recorded mJ metrics.
    """
    captured: dict[str, object] = {}

    import xfel.evaluate.plots as plots_mod

    real = plots_mod.plot_timeseries

    def _spy(timestamps, y_true, y_pred, **kw):
        captured.setdefault("y_true", np.asarray(y_true, float))
        captured.setdefault("ylabel", kw.get("ylabel"))
        return real(timestamps, y_true, y_pred, **kw)

    monkeypatch.setattr(plots_mod, "plot_timeseries", _spy)

    report = run_mode_feature_training(
        _cfg(),
        CELLS,
        calendar_csv="unused",
        data_source=_FakeSource(_frame()),
        labeler=_FakeLabeler(),
        plots_dir=tmp_path,
    )
    assert "(mJ)" in str(captured["ylabel"])
    # The fixture's sase target is centred near 1.0 mJ; the min-max scaled version lives in [0, 1]
    # and would sit far below that. This separates the two unit systems concretely.
    assert float(np.nanmax(captured["y_true"])) > 0.5
    assert report.per_cell_mj[report.cells[0]]["rmse"] > 0
