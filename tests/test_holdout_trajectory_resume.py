"""The mid-run holdout curve must survive preemption.

WHY THIS EXISTS. ``ad:default`` QOS is preemptable on every S3DF partition, so a long run WILL be
requeued -- "CANCELLED by 0" is eviction, not a bug. ``train_cell`` persists (model, optimizer,
epoch, history) so the TRAINING loss curve is restored on resume, but the holdout trajectory lives
in ``run_training`` and, as first written on 2026-08-18, restarted empty on every requeue.

That failure mode is worse than a crash: a 10,000-epoch run evicted at 6,000 would come back with
a holdout curve covering 6,000-10,000 and no indication that the first 6,000 were missing. It
would look like data. The trajectory is now persisted in a sidecar JSON next to the checkpoint,
and these tests drive an actual interrupted run rather than asserting the intent.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.measure import InMemoryRecorder  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.train.retrain import run_training  # noqa: E402

_CELL = Cell("sase", "HXR", "NC")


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


def _env(epochs: int):
    feats = feature_list("HXR")
    n = 200
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-07-01", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats, index=idx)
    frame[TARGET] = np.abs(rng.normal(loc=2.0, scale=0.5, size=n))

    _meta, cfg = load_recipe(
        "sase_hxr",
        overrides=[
            "data.test_fraction=0.25",
            "data.split_embargo=0s",
            f"training.epochs={epochs}",
            "training.batch_size=32",
            "training.learning_rate=0.01",
            "model.trunk_dims=[8, 4]",
            "model.head_dims=[4]",
        ],
    )
    return _FakeSource(frame), _FakeLabeler(), cfg


def _run(epochs: int, ckdir, *, eval_every: int, recorder=None):
    source, labeler, cfg = _env(epochs)
    return run_training(
        cfg,
        _CELL,
        calendar_csv="unused",
        checkpoint_dir=ckdir,
        data_source=source,
        labeler=labeler,
        eval_every=eval_every,
        recorder=recorder,
    )


# --- the uninterrupted case ---------------------------------------------------------------
def test_the_holdout_is_scored_on_the_expected_epochs(tmp_path):
    """DERIVED. ``eval_every=2`` over 6 epochs scores at 2, 4, 6. The final epoch is always
    scored, so the curve ends where the run ends."""
    report = _run(6, tmp_path / "ck", eval_every=2)
    assert [e for e, _m in report.holdout_trajectory] == [2, 4, 6]


def test_the_final_epoch_is_scored_even_when_it_is_not_a_multiple(tmp_path):
    """DERIVED. ``eval_every=4`` over 6 epochs scores at 4 and 6 -- without the final-epoch case
    the curve would stop at 4 and the endpoint would be missing from its own trajectory."""
    report = _run(6, tmp_path / "ck", eval_every=4)
    assert [e for e, _m in report.holdout_trajectory] == [4, 6]


def test_eval_every_zero_records_no_trajectory(tmp_path):
    """DERIVED. Empty means "not evaluated during training", never "evaluated and found nothing"."""
    report = _run(4, tmp_path / "ck", eval_every=0)
    assert report.holdout_trajectory == ()
    assert not list((tmp_path / "ck").glob("*_holdout.json"))


# --- the preemption case: the reason this file exists ---------------------------------------
def test_the_trajectory_survives_a_requeue(tmp_path):
    """The regression. Run 4 epochs, then "get preempted" and resume to 10 in a fresh process-like
    call against the same checkpoint dir. The final trajectory must cover the WHOLE run.

    Before the sidecar fix this returned only [6, 8, 10] -- the first four epochs' evaluations were
    silently gone, and nothing in the output said so.
    """
    ckdir = tmp_path / "ck"
    first = _run(4, ckdir, eval_every=2)
    assert [e for e, _m in first.holdout_trajectory] == [2, 4]

    resumed = _run(10, ckdir, eval_every=2)
    assert [e for e, _m in resumed.holdout_trajectory] == [2, 4, 6, 8, 10], (
        "the pre-preemption holdout evaluations were lost on resume -- a partial curve that "
        "looks like a complete one"
    )


def test_the_training_curve_also_survives_a_requeue(tmp_path):
    """The companion guarantee, from ``train_cell``'s own checkpoint. Both curves must span the
    full run or they cannot be plotted against each other."""
    ckdir = tmp_path / "ck"
    _run(4, ckdir, eval_every=2)
    resumed = _run(10, ckdir, eval_every=2)

    assert len(resumed.train_loss_history) == 10
    assert len(resumed.holdout_trajectory) == 5


def test_the_sidecar_is_written_next_to_the_checkpoint(tmp_path):
    """DERIVED. One file per cell, named off the same slug, so a multi-cell run cannot collide."""
    ckdir = tmp_path / "ck"
    _run(4, ckdir, eval_every=2)
    sidecar = ckdir / "sase__HXR__NC_holdout.json"

    assert sidecar.is_file()
    assert [e for e, _m in json.loads(sidecar.read_text())] == [2, 4]
    assert not list(ckdir.glob("*.tmp")), "an atomic write left a temp file behind"


def test_deleting_the_sidecar_reproduces_the_original_defect(tmp_path):
    """The control, and the proof the sidecar is what carries the curve across a requeue.

    Removing it puts the code back in the pre-fix state -- the driver's list starts empty on
    resume -- and the trajectory comes back covering only the epochs since the eviction. If this
    ever stops being partial, the fix has been superseded by something else and
    ``test_the_trajectory_survives_a_requeue`` is no longer testing what it claims.
    """
    ckdir = tmp_path / "ck"
    _run(4, ckdir, eval_every=2)
    (ckdir / "sase__HXR__NC_holdout.json").unlink()

    resumed = _run(10, ckdir, eval_every=2)
    assert [e for e, _m in resumed.holdout_trajectory] == [6, 8, 10], (
        "without the sidecar the curve should be partial; if it is complete, something else is "
        "now persisting it and this test no longer guards the right thing"
    )
    # The training curve still spans the full run -- it rides in train_cell's own checkpoint.
    assert len(resumed.train_loss_history) == 10


def test_without_a_checkpoint_dir_the_trajectory_is_in_memory_only(tmp_path):
    """DERIVED. No checkpoint dir means no resume, so there is nothing to persist -- but the
    trajectory must still ride home on the report."""
    report = _run(4, None, eval_every=2)
    assert [e for e, _m in report.holdout_trajectory] == [2, 4]


# --- the trajectory reaches the recorder ------------------------------------------------------
def test_the_resumed_trajectory_reaches_the_recorder(tmp_path):
    """The whole chain: interrupted run -> sidecar -> report -> Measurements. A curve that survives
    the requeue but not the record would be just as lost."""
    ckdir = tmp_path / "ck"
    _run(4, ckdir, eval_every=2)
    recorder = InMemoryRecorder()
    _run(10, ckdir, eval_every=2, recorder=recorder)

    series = recorder.by_stage("train").series
    assert list(series["holdout_epoch"]) == [2, 4, 6, 8, 10]
    assert len(series["train_loss"]) == 10
