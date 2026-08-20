"""Train / validation / test -- three blocks, and which one you are allowed to look at.

WHY. With only train/test, choosing the epoch count off the test curve is SELECTION ON THE TEST
SET: you pick the point that happened to look best on the block you then report, and the number is
optimistically biased. It is the same family of error as fitting fences on the holdout (CLAUDE.md
invariant 2) -- selection counts as fitting. Validation is the block you may look at repeatedly;
test is the one you touch once.

``data.val_fraction`` defaults to 0.0, so every one of these behaviours is off unless asked for and
the historical two-way path is untouched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.measure import InMemoryRecorder  # noqa: E402
from xfel.preprocess.datasets import build_cell_dataset, build_cell_datasets  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.preprocess.scaling import fit_scaler  # noqa: E402
from xfel.train.retrain import run_training  # noqa: E402

CELL = Cell("sase", "HXR", "NC")
MODE_COL = "primary_class"


def _cfg(**overrides):
    opts = ["data.test_fraction=0.2", "data.split_embargo=0s"]
    opts += [f"data.{k}={v}" for k, v in overrides.items()]
    _meta, cfg = load_recipe("sase_hxr", overrides=opts)
    return cfg


def _frame(n: int = 500):
    feats = feature_list("HXR")
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-07-01", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats, index=idx)
    frame[TARGET] = np.abs(rng.normal(1.0, 0.2, size=n))
    frame[MODE_COL] = "sase"
    frame["line"] = "HXR"
    frame["machine"] = "NC"
    frame["delivered"] = True
    return frame


# --- the split itself ---------------------------------------------------------------------
def test_no_validation_block_by_default():
    """DERIVED. ``val_fraction`` defaults to 0.0, so nothing changes for existing callers."""
    assert _cfg().data.val_fraction == 0.0
    train, val, test = build_cell_datasets(_frame(), CELL, _cfg().data, mode_col=MODE_COL)
    assert val is None
    assert (len(train), len(test)) == (400, 100)


def test_the_three_blocks_partition_the_cell():
    """DERIVED. 500 rows: test is round(500*0.2)=100, leaving 400; validation is round(400*0.25)
    =100, leaving 300 for train. Nothing is lost and nothing is double-counted."""
    train, val, test = build_cell_datasets(
        _frame(), CELL, _cfg(val_fraction=0.25).data, mode_col=MODE_COL
    )
    assert (len(train), len(val), len(test)) == (300, 100, 100)
    assert len(train) + len(val) + len(test) == 500


def test_the_blocks_are_ordered_in_time():
    """DERIVED. train < validation < test, strictly. Validation sits BETWEEN them, so it is a
    genuine future block relative to train and a genuine past block relative to test."""
    train, val, test = build_cell_datasets(
        _frame(), CELL, _cfg(val_fraction=0.25).data, mode_col=MODE_COL
    )
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()


def test_the_test_block_is_identical_with_and_without_validation():
    """DERIVED, and it is what makes the two configurations comparable.

    Validation is carved out of the TRAIN block, so the test block must not move. If it did, a run
    with validation and a run without would be scoring different rows and no comparison between
    them would mean anything.
    """
    _tr_a, val_a, test_a = build_cell_datasets(_frame(), CELL, _cfg().data, mode_col=MODE_COL)
    _tr_b, val_b, test_b = build_cell_datasets(
        _frame(), CELL, _cfg(val_fraction=0.25).data, mode_col=MODE_COL
    )
    assert val_a is None and val_b is not None
    assert test_a.index.equals(test_b.index)


def test_the_scaler_is_fit_on_train_proper_not_on_train_plus_validation():
    """DERIVED, and it is the leakage property.

    If the scaler saw the validation rows, the block used to CHOOSE the epoch count would no longer
    be clean and the selection would be mildly self-confirming. Checked by refitting on the
    returned train block and reproducing its standardisation exactly.

    rtol=1e-9: float64 mean/std over the same 300 rows; the tolerance absorbs summation order, not
    a different row set -- a scaler fit on 400 rows instead of 300 would differ in the 2nd digit.
    """
    cfg = _cfg(val_fraction=0.25).data
    train, val, _test = build_cell_datasets(_frame(), CELL, cfg, mode_col=MODE_COL)
    cols = [c for c in train.columns if c != TARGET]

    # The returned train block is already scaled, so refitting on it must give offset~0, scale~1.
    refit = fit_scaler(train, columns=cols, kind="standard")
    np.testing.assert_allclose(refit.offset, np.zeros(len(cols)), atol=1e-9)
    np.testing.assert_allclose(refit.scale, np.ones(len(cols)), rtol=1e-9)

    # Validation is NOT centred on itself -- it was transformed by the train statistics.
    val_mean = val[cols].to_numpy().mean(axis=0)
    assert np.abs(val_mean).max() > 1e-6, "validation looks centred on itself -- scaler saw it"


def test_build_cell_dataset_still_returns_two_blocks():
    """DERIVED. The two-way helper delegates to the three-way one, so there is a single
    implementation, and its signature is unchanged for every existing caller."""
    train, test = build_cell_dataset(_frame(), CELL, _cfg().data, mode_col=MODE_COL)
    assert (len(train), len(test)) == (400, 100)


# --- what the driver does with it -----------------------------------------------------------
class _FakeSource:
    def __init__(self, frame):
        self._frame = frame

    def get_data(self, _cfg):
        return self._frame


class _FakeLabeler:
    def label(self, df, _csv, *, line, floor=0.0, use_taper=False, use_mode_pv=False):
        return df.assign(primary_class="sase", line=line, machine="NC")


def _run(cfg, *, eval_every: int, recorder=None, ckdir=None):
    return run_training(
        cfg,
        CELL,
        calendar_csv="unused",
        data_source=_FakeSource(_frame()),
        labeler=_FakeLabeler(),
        eval_every=eval_every,
        recorder=recorder,
        checkpoint_dir=ckdir,
    )


def _small(**overrides):
    return _cfg(
        **overrides,
        **{},
    )


def test_the_epoch_curve_scores_validation_when_there_is_one():
    """The point of the whole exercise: with a validation block the mid-run curve is on
    VALIDATION, so choosing an epoch from it does not touch the reported block."""
    cfg = _cfg(val_fraction=0.25)
    cfg.training.epochs = 4
    cfg.training.batch_size = 64
    report = _run(cfg, eval_every=2)

    assert report.eval_split == "validation"
    assert report.n_val == 100
    assert report.val_metrics != {}


def test_the_epoch_curve_falls_back_to_test_and_says_so():
    """DERIVED. Without a validation block the curve is on TEST. That is allowed as a diagnostic,
    but it must be RECORDED as such -- a reader cannot otherwise tell a tuned result from one."""
    cfg = _cfg()
    cfg.training.epochs = 4
    cfg.training.batch_size = 64
    report = _run(cfg, eval_every=2)

    assert report.eval_split == "test"
    assert report.n_val == 0
    assert report.val_metrics == {}


def test_best_epoch_selection_only_runs_against_validation():
    """DERIVED. Restoring the best-scoring weights is legitimate against validation and is
    selection-on-test against test, so it must not fire in the two-way configuration."""
    cfg = _cfg()
    cfg.training.epochs = 4
    cfg.training.batch_size = 64
    assert _run(cfg, eval_every=2).best_epoch is None


def test_the_reported_weights_are_the_best_validation_epoch(tmp_path):
    """DERIVED. With validation + eval_every, the run reports the epoch validation liked best --
    not whichever epoch the budget happened to end on. ``best_epoch`` names it."""
    cfg = _cfg(val_fraction=0.25)
    cfg.training.epochs = 6
    cfg.training.batch_size = 64
    report = _run(cfg, eval_every=2, ckdir=tmp_path / "ck")

    assert report.best_epoch in {2, 4, 6}
    assert (tmp_path / "ck" / "sase__HXR__NC_best.pt").is_file()


def test_the_measurements_record_which_block_was_scored():
    """A dump that does not say whether the curve was validation or test cannot be read. Nor can
    one that does not say whether the weights are the best epoch or the last."""
    cfg = _cfg(val_fraction=0.25)
    cfg.training.epochs = 4
    cfg.training.batch_size = 64
    recorder = InMemoryRecorder()
    _run(cfg, eval_every=2, recorder=recorder)

    prov = recorder.by_stage("train").provenance
    assert prov["eval_split"] == "validation"
    assert prov["val_fraction"] == 0.25
    assert prov["n_val"] == 100
    assert prov["weights_reported"] in {"best-validation", "final-epoch"}
