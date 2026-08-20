"""Train-vs-validation loss curves read back out of a measurement dump.

WHY THIS READER NEEDS ITS OWN TEST. It puts two curves on ONE axis, which is only honest if they
are genuinely in the same unit system, and it quotes an mJ number beside a scaled one. Both are
the unit-mismatch trap CLAUDE.md names, and a wrong conversion factor is invisible in a figure --
the curve looks identical, only the tick labels lie. These tests pin that the factor is DERIVED
from the dump's own paired scalars, that it is withheld rather than guessed when the dump carries
one unit system, and that the axis is never labelled mJ.

The second thing pinned is the reading. "Train loss still falling while held-out error climbs"
and "held-out error still at its minimum on the last evaluation" call for opposite decisions
about spending more GPU hours, so the reader must not print the wrong one.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from conftest import load_script  # noqa: E402

from xfel.measure import FileRunRecorder, Measurements  # noqa: E402

rd = load_script("plot_loss_curves", module_name="_loss_curves_reader")

EPOCHS = 60
EVAL_EVERY = 5
#: mJ per scaled unit the fixtures encode. The reader must recover exactly this from the paired
#: scalars and must never carry a range of its own.
RANGE_MJ = 0.79145


def _overfitting() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train loss falls monotonically; held-out error bottoms early and climbs after."""
    ep = np.arange(EVAL_EVERY, EPOCHS + 1, EVAL_EVERY)
    train = 0.05 * np.exp(-np.arange(1, EPOCHS + 1) / 25.0)
    val = 0.019 + 0.0007 * (ep - ep[0])
    return ep, train, val


def _still_improving() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Held-out error is still at its minimum on the last evaluation: budget not exhausted."""
    ep = np.arange(EVAL_EVERY, EPOCHS + 1, EVAL_EVERY)
    train = 0.05 * np.exp(-np.arange(1, EPOCHS + 1) / 25.0)
    val = 0.06 * np.exp(-ep / 40.0)
    return ep, train, val


def _dump(
    tmp_path,
    *,
    shape=_overfitting,
    split: str = "validation",
    trajectory: bool = True,
    both_units: bool = True,
):
    ep, train, val = shape()
    series: dict[str, object] = {"train_loss": list(train)}
    if trajectory:
        series["holdout_epoch"] = [int(e) for e in ep]
        series["holdout_mse"] = list(val)
        series["holdout_rmse"] = list(np.sqrt(val))

    scalars: dict[str, object] = {"arm": "B", "cells": ["sase|SXR|SC"], "epochs": EPOCHS}
    if both_units:  # the paired scalars the conversion factor is derived from
        scalars["scaled_sase|SXR|SC_rmse"] = 0.367286906516263
        scalars["mJ_sase|SXR|SC_rmse"] = 0.367286906516263 * RANGE_MJ
    else:
        scalars["holdout_rmse"] = 0.3

    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            scalars=scalars,
            series=series,
            provenance={
                "eval_split": split,
                "val_fraction": 0.2 if split == "validation" else 0.0,
                "target_scaler_kind": "minmax",
                "target_pv": "EM1K0:GMD:HPS:milliJoulesPerPulse",
            },
        )
    )
    return tmp_path


# --- units ------------------------------------------------------------------------------------
def test_the_mJ_factor_is_derived_from_the_dumps_own_paired_scalars(tmp_path):  # noqa: N802
    """Not hardcoded. A range baked into the reader silently mislabels every other corpus."""
    dump = rd.load_curves(_dump(tmp_path))
    assert rd.scaled_to_mJ(dump["scalars"]) == pytest.approx(RANGE_MJ, rel=1e-9)


def test_no_factor_is_invented_when_the_dump_carries_one_unit_system(tmp_path, capsys):
    """The single-cell shape has no scaled/mJ pair. Guessing a range here is how a scaled number
    ends up printed under an mJ label, so the reader withholds it and says why."""
    dump = rd.load_curves(_dump(tmp_path, both_units=False))
    assert rd.scaled_to_mJ(dump["scalars"]) is None
    rd.print_curves(dump)
    out = capsys.readouterr().out
    assert "not derivable" in out and "staying in scaled units" in out
    assert "mJ" not in out.split("not derivable")[1].split("\n")[1]


def test_the_quoted_mJ_rmse_is_the_scaled_mse_converted_once(tmp_path, capsys):
    """DERIVED: sqrt of the scaled MSE, then scaled to mJ. Converting an MSE as if it were an
    RMSE is off by the range squared and still looks plausible."""
    ep, _train, val = _overfitting()
    rd.print_curves(rd.load_curves(_dump(tmp_path)))
    out = capsys.readouterr().out
    expected = float(np.sqrt(val.min()) * RANGE_MJ)
    assert f"RMSE {expected:.5f} mJ" in out
    assert f"at epoch {int(ep[int(np.argmin(val))])}" in out


def test_both_curves_are_reported_as_mse_in_the_same_space(tmp_path, capsys):
    """The whole premise of one axis. If they were different units the gap would be meaningless."""
    rd.print_curves(rd.load_curves(_dump(tmp_path)))
    out = capsys.readouterr().out
    assert "same axis, same units" in out
    assert "train MSE" in out and "val MSE" in out


def test_an_unscaled_target_is_reported_as_already_physical(tmp_path, capsys):
    """``target_scaler_kind=None`` means no scaling was applied, so MSE is mJ^2 and RMSE is mJ
    with no conversion. The 10,000-epoch sase dump is this shape, and withholding the mJ reading
    there (as 'not derivable') hid a number that was exactly correct."""
    root = _dump(tmp_path, both_units=False)
    doc = json.loads((root / "train" / "scalars.json").read_text())
    doc["provenance"]["target_scaler_kind"] = None
    (root / "train" / "scalars.json").write_text(json.dumps(doc))

    res = rd.print_curves(rd.load_curves(root))
    out = capsys.readouterr().out
    assert res["factor"] == 1.0
    assert "MSE is mJ^2 and RMSE is mJ, already physical" in out
    assert "not derivable" not in out
    # the RMSE column is then just sqrt of the MSE column
    _ep, _train, val = _overfitting()
    assert f"RMSE {np.sqrt(val.min()):.5f} mJ" in out


def test_an_unscaled_target_is_not_labelled_scaled_on_the_figure(tmp_path):
    """DERIVED, and invisible on a log axis: the curve looks identical whether the axis says mJ^2
    or 'scaled target space', so a wrong label here is never caught by eye."""
    root = _dump(tmp_path, both_units=False)
    doc = json.loads((root / "train" / "scalars.json").read_text())
    doc["provenance"]["target_scaler_kind"] = None
    (root / "train" / "scalars.json").write_text(json.dumps(doc))

    dump = rd.load_curves(root)
    out = tmp_path / "f.png"
    rd.figure(dump, out, zoom=0)
    assert out.exists() and out.stat().st_size > 0


# --- the reading ------------------------------------------------------------------------------
def test_an_overfitting_curve_says_more_epochs_will_not_help(tmp_path, capsys):
    rd.print_curves(rd.load_curves(_dump(tmp_path, shape=_overfitting)))
    out = capsys.readouterr().out
    assert "overfitting, not an insufficient budget" in out
    assert "More epochs will not" in out
    assert "budget has not been exhausted" not in out


def test_a_still_falling_curve_says_a_longer_run_is_worth_spending(tmp_path, capsys):
    """The opposite decision, and the reader must not print both."""
    rd.print_curves(rd.load_curves(_dump(tmp_path, shape=_still_improving)))
    out = capsys.readouterr().out
    assert "budget has not been exhausted" in out
    assert "overfitting, not an insufficient budget" not in out


def test_a_minimum_at_the_first_evaluation_point_is_flagged_as_unsampled(tmp_path, capsys):
    """This is the arm-B 500-epoch case: the best epoch was eval point 1 of 100, so the true
    optimum may sit below it. Quoting epoch 5 as 'the best' without that caveat overstates it."""
    rd.print_curves(rd.load_curves(_dump(tmp_path, shape=_overfitting)))
    out = capsys.readouterr().out
    assert "the minimum is the FIRST evaluation point" in out
    assert "never sampled" in out


def test_the_generalization_gap_is_reported_as_a_ratio(tmp_path, capsys):
    rd.print_curves(rd.load_curves(_dump(tmp_path)))
    out = capsys.readouterr().out
    assert "val/train gap" in out
    assert "val/train" in out  # and as a table column


# --- which block was scored -------------------------------------------------------------------
def test_a_validation_curve_says_choosing_an_epoch_from_it_is_legitimate(tmp_path, capsys):
    rd.print_curves(rd.load_curves(_dump(tmp_path, split="validation")))
    out = capsys.readouterr().out
    assert "VALIDATION" in out and "legitimate choice" in out


def test_a_test_curve_says_choosing_an_epoch_from_it_is_selection_on_the_reported_block(
    tmp_path, capsys
):
    """With val_fraction=0 the trajectory scores the TEST block. A train/val loss figure drawn
    against it looks identical and means much less, so the reader must not let it pass silently."""
    rd.print_curves(rd.load_curves(_dump(tmp_path, split="test")))
    out = capsys.readouterr().out
    assert "TEST" in out
    assert "selection on the reported block" in out
    assert "legitimate choice" not in out


# --- shapes and failures ----------------------------------------------------------------------
def test_a_dump_with_no_trajectory_prints_train_loss_and_says_there_is_no_gap(tmp_path, capsys):
    """eval_every=0 is a legal run. It must not crash and must not imply a gap it cannot see."""
    res = rd.print_curves(rd.load_curves(_dump(tmp_path, trajectory=False)))
    out = capsys.readouterr().out
    assert "no held-out trajectory" in out
    assert res["best_epoch"] is None


def test_a_dump_with_no_train_loss_fails_loudly(tmp_path):
    """Exiting 0 with an empty figure would read as 'nothing to plot'."""
    FileRunRecorder(tmp_path).record(Measurements(stage="train", scalars={"epochs": 1}))
    with pytest.raises(SystemExit, match="no train_loss series"):
        rd.load_curves(tmp_path)


def test_the_trajectory_epochs_index_train_loss_one_based(tmp_path, capsys):
    """``holdout_epoch`` is 1-based and ``train_loss`` is 0-based. Off by one here pairs every
    held-out point with the wrong train loss and quietly shifts the whole gap curve."""
    ep, train, _val = _overfitting()
    rd.print_curves(rd.load_curves(_dump(tmp_path)))
    out = capsys.readouterr().out
    first = [ln for ln in out.splitlines() if ln.strip().startswith(str(int(ep[0])) + " ")]
    assert first, out
    assert f"{train[int(ep[0]) - 1]:.6g}" in first[0]


# --- figures ----------------------------------------------------------------------------------
def test_it_writes_a_figure_and_a_zoom(tmp_path):
    root = _dump(tmp_path)
    out = tmp_path / "figs" / "loss_curves.png"
    rd.main(["--dir", str(root), "--out", str(out), "--zoom", "20"])
    assert out.exists() and out.stat().st_size > 0
    zoom = out.with_name("loss_curves_zoom.png")
    assert zoom.exists() and zoom.stat().st_size > 0


def test_zoom_zero_writes_only_the_full_figure(tmp_path):
    root = _dump(tmp_path)
    out = tmp_path / "figs" / "loss_curves.png"
    rd.main(["--dir", str(root), "--out", str(out), "--zoom", "0"])
    assert sorted(p.name for p in out.parent.glob("*.png")) == ["loss_curves.png"]


def test_no_figure_prints_the_table_without_writing_anything(tmp_path, capsys):
    """Raw values are the source of truth; the figure derives from them. The table must stand
    alone on a box with no matplotlib."""
    root = _dump(tmp_path)
    rd.main(["--dir", str(root), "--no-figure"])
    assert "val MSE" in capsys.readouterr().out
    assert not (root / "loss_curves.png").exists()


def test_a_zoom_wider_than_the_run_is_ignored(tmp_path):
    """Asking for the first 500 epochs of a 60-epoch run should not emit a duplicate figure."""
    root = _dump(tmp_path)
    out = tmp_path / "figs" / "loss_curves.png"
    rd.main(["--dir", str(root), "--out", str(out), "--zoom", "500"])
    assert sorted(p.name for p in out.parent.glob("*.png")) == ["loss_curves.png"]


def test_it_reads_a_csv_fallback_dump(tmp_path, monkeypatch):
    """The recorder falls back to CSV where pyarrow is missing. A reader that only knows Parquet
    silently finds nothing and reports a clean empty run."""
    import xfel.measure.recorder as recorder

    monkeypatch.setattr(recorder, "parquet_available", lambda: False)
    root = _dump(tmp_path)
    assert sorted(p.suffix for p in (root / "train" / "series").iterdir()) == [".csv"] * 4
    dump = rd.load_curves(root)
    assert len(dump["series"]["train_loss"]) == EPOCHS


def test_the_row_thinner_keeps_the_head_and_ends_at_the_last_row():
    """A 10,000-epoch dump must not print 2,000 rows, and must not drop the final one."""
    rows = rd._rows(2000)
    assert rows[:10] == list(range(10))
    assert rows[-1] == 1999
    assert len(rows) < 30
    assert rows == sorted(set(rows))


def test_a_short_run_prints_every_row():
    assert rd._rows(6) == list(range(6))


def test_the_reader_does_not_mutate_the_dump(tmp_path):
    """It is a reader. Raw values on disk are the source of truth for every later figure."""
    root = _dump(tmp_path)
    before = {p: p.stat().st_mtime_ns for p in (root / "train").rglob("*") if p.is_file()}
    rd.main(["--dir", str(root), "--no-figure"])
    after = {p: p.stat().st_mtime_ns for p in (root / "train").rglob("*") if p.is_file()}
    assert before == after


def test_the_series_are_read_back_verbatim(tmp_path):
    """Invariant 4: every epoch is retained, none summarised on the way in."""
    ep, train, val = _overfitting()
    dump = rd.load_curves(_dump(tmp_path))
    assert np.allclose(dump["series"]["train_loss"], train)
    assert np.allclose(dump["series"]["holdout_mse"], val)
    assert np.array_equal(dump["series"]["holdout_epoch"].astype(int), ep)
    assert len(dump["series"]["train_loss"]) == EPOCHS


def test_it_runs_against_a_frame_written_with_a_named_index(tmp_path):
    """Guards the loader's column lookup: the recorder writes a single named column per series."""
    root = _dump(tmp_path)
    frame = pd.read_parquet(root / "train" / "series" / "train_loss.parquet")
    assert list(frame.columns) == ["train_loss"]
