"""The raw-value sink: what a stage measures must survive the run.

CLAUDE.md: "a stage that computes a number and drops it is unfinished", and "aggregates may
accompany raw values, they may not replace them". Until 2026-08-18 ``run_training`` computed a
mean training loss for every epoch and kept ``history[-1]`` -- at a 10,000-epoch budget, one
number out of ten thousand. These tests pin that the values now arrive intact.

The two things worth breaking separately:

- the RECORD is complete (every epoch, every residual, provenance with n/units/slice)
- the RECORDER writes it faithfully, including when pyarrow is absent

Nothing here trains a real model; ``train_measurements`` is pure, so it is tested directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.measure import FileRunRecorder, InMemoryRecorder, Measurements, parquet_available
from xfel.train.retrain import TrainReport, train_measurements

CELL = Cell("sase", "HXR", "NC")
N_TEST = 40
N_EPOCHS = 25


def _report(*, epochs: int = N_EPOCHS, eval_points: int = 5) -> TrainReport:
    rng = np.random.default_rng(0)
    history = tuple(float(x) for x in np.linspace(1.0, 0.1, epochs) + rng.normal(0, 0.01, epochs))
    if eval_points <= 0:  # eval_every=0 -- the holdout is scored only at the end
        trajectory: tuple[tuple[int, dict[str, float]], ...] = ()
    else:
        every = max(epochs // eval_points, 1)
        trajectory = tuple(
            (e, {"rmse": 0.5 - e * 1e-3, "mae": 0.4, "r2": 0.6, "mse": 0.25, "medae": 0.3})
            for e in range(every, epochs + 1, every)
        )
    return TrainReport(
        cell=CELL.key,
        n_train=120,
        n_test=N_TEST,
        input_dim=6,
        epochs=epochs,
        final_train_loss=history[-1],
        metrics={"rmse": 0.42, "mae": 0.33, "r2": 0.61},
        train_metrics={"rmse": 0.21, "r2": 0.88},
        baseline_metrics={"rmse": 0.77},
        target_train_std=0.9,
        target_test_std=0.8,
        train_loss_history=history,
        holdout_trajectory=trajectory,
    )


@pytest.fixture
def measurements() -> Measurements:
    _meta, cfg = load_recipe("sase_hxr")
    rng = np.random.default_rng(1)
    index = pd.date_range("2026-03-01", periods=N_TEST, freq="1min", tz="US/Pacific")
    y_true = np.abs(rng.normal(1.0, 0.2, N_TEST))
    return train_measurements(
        _report(),
        cfg,
        CELL,
        y_true=y_true,
        y_pred=y_true + rng.normal(0, 0.05, N_TEST),
        test_index=index,
        elapsed_s=12.5,
    )


# --- the record is complete ---------------------------------------------------------------
def test_every_epoch_survives(measurements: Measurements):
    """The defect this whole file exists for: N epochs in, N losses out -- not one."""
    assert len(measurements.series["train_loss"]) == N_EPOCHS


def test_the_training_trajectory_is_in_order_and_finite(measurements: Measurements):
    """An out-of-order or NaN-padded trajectory is unreadable as a convergence curve."""
    losses = list(measurements.series["train_loss"])
    assert all(np.isfinite(losses))
    assert losses[0] > losses[-1], "the fixture must actually descend, or this proves nothing"


def test_the_holdout_trajectory_is_recorded_with_its_epoch_index(measurements: Measurements):
    """A holdout score without the epoch it was taken at cannot be plotted against training."""
    epochs = list(measurements.series["holdout_epoch"])
    rmse = list(measurements.series["holdout_rmse"])
    assert len(epochs) == len(rmse) > 0
    assert epochs == sorted(epochs)
    assert epochs[-1] == N_EPOCHS, "the final epoch must always be scored"


def test_every_holdout_row_survives_as_a_residual(measurements: Measurements):
    """All 40 residuals, not a summary of them. Era splits, cap sensitivity and block bootstraps
    are then free and need no rerun -- the ablation's summary-only output is precisely why its
    numbers can never be era-split."""
    table = measurements.tables["holdout_residuals"]
    assert len(table) == N_TEST
    assert list(table.columns) == ["y_true", "y_pred", "residual"]
    np.testing.assert_allclose(table["residual"], table["y_pred"] - table["y_true"], rtol=1e-12)


def test_the_residual_table_keeps_its_timestamps(measurements: Measurements):
    """Residuals without time cannot be era-split, and era 0 is the only uncensored slice."""
    table = measurements.tables["holdout_residuals"]
    assert isinstance(table.index, pd.DatetimeIndex)
    assert table.index.tz is not None
    assert table.index.is_monotonic_increasing


def test_aggregates_accompany_the_raw_values_rather_than_replacing_them(
    measurements: Measurements,
):
    """``rmse = 0.42`` is allowed to be there. It is not allowed to be all that is there."""
    assert measurements.scalars["test_rmse"] == 0.42
    assert len(measurements.series["train_loss"]) == N_EPOCHS
    assert len(measurements.tables["holdout_residuals"]) == N_TEST


def test_provenance_carries_n_units_and_slice(measurements: Measurements):
    """CLAUDE.md invariant 8: every claim has provenance -- an artifact path, n, slice, and units.
    A number without them cannot be compared to another number."""
    prov = measurements.provenance
    assert prov["n"] == N_TEST
    assert prov["units"] == "mJ"
    assert "holdout" in prov["slice"]
    assert prov["cell"] == CELL.key
    assert prov["target_pv"] == "GDET:FEE1:241:ENRC"


def test_provenance_carries_the_leakage_knobs(measurements: Measurements):
    """The methodology a metric was produced under, recorded next to the metric.

    Measured 2026-08-18: flipping these moves all 7 Tukey fences and leaves every RMSE identical.
    A dump that does not carry them cannot tell two such runs apart.
    """
    prov = measurements.provenance
    assert prov["fit_selection_on_train"] is True
    assert prov["fit_fences_on_train"] is True
    assert prov["cell_safe_fit_block"] is True


def test_provenance_carries_the_target_scaling(measurements: Measurements):
    """Invariant 6: ``distribution=gamma`` means scale-only handling, which changes the fit, not
    just the units. An RMSE compared across gamma and min-max runs is not a comparison."""
    assert "distribution" in measurements.provenance


def test_a_run_without_mid_training_evaluation_records_no_holdout_series():
    """An absent series means "not evaluated", never "evaluated and found nothing"."""
    _meta, cfg = load_recipe("sase_hxr")
    index = pd.date_range("2026-03-01", periods=4, freq="1min", tz="US/Pacific")
    m = train_measurements(
        _report(epochs=3, eval_points=0),
        cfg,
        CELL,
        y_true=np.ones(4),
        y_pred=np.ones(4),
        test_index=index,
        elapsed_s=1.0,
    )
    assert "train_loss" in m.series
    assert "holdout_rmse" not in m.series


def test_the_note_states_how_many_of_how_many(measurements: Measurements):
    """A reader must be able to see the trajectory is complete without counting the file."""
    assert f"{N_EPOCHS} of {N_EPOCHS}" in measurements.notes[0]


# --- the recorder writes it faithfully ----------------------------------------------------
def test_the_file_recorder_writes_scalars_series_tables_and_a_manifest(
    tmp_path: Path, measurements: Measurements
):
    """DERIVED. Four artifact kinds; the manifest names all of them."""
    written = FileRunRecorder(tmp_path).record(measurements)

    assert (tmp_path / "train" / "scalars.json").is_file()
    assert (tmp_path / "train" / "manifest.json").is_file()
    assert list((tmp_path / "train" / "series").iterdir())
    assert list((tmp_path / "train" / "tables").iterdir())
    assert len(written) == 2 + len(measurements.series) + len(measurements.tables)


def test_the_manifest_records_the_format_actually_used(tmp_path: Path, measurements: Measurements):
    """pyarrow is optional and absent from the local dev venv. Falling back to CSV keeps the raw
    values; pretending it was Parquet would make the dump self-describing AND wrong."""
    FileRunRecorder(tmp_path).record(measurements)
    manifest = json.loads((tmp_path / "train" / "manifest.json").read_text())

    expected = "parquet" if parquet_available() else "csv"
    assert manifest["parquet_available"] is parquet_available()
    for artifact in manifest["artifacts"]:
        if artifact["kind"] in ("series", "table"):
            assert artifact["format"] == expected
            assert Path(artifact["path"]).is_file()


def test_the_written_trajectory_round_trips(tmp_path: Path, measurements: Measurements):
    """The values on disk must equal the values in the record -- the whole point of writing them.

    rtol=1e-12: float64 through Parquet is exact, and through CSV pandas writes a round-trip repr.
    The tolerance absorbs neither; it is there so a genuine precision loss in a future format
    change fails loudly instead of drifting.
    """
    FileRunRecorder(tmp_path).record(measurements)
    manifest = json.loads((tmp_path / "train" / "manifest.json").read_text())
    entry = next(a for a in manifest["artifacts"] if a.get("name") == "train_loss")

    read = pd.read_parquet if entry["format"] == "parquet" else pd.read_csv
    values = read(entry["path"])["train_loss"].to_numpy()
    np.testing.assert_allclose(values, list(measurements.series["train_loss"]), rtol=1e-12)


def test_the_written_residuals_round_trip_with_their_index(
    tmp_path: Path, measurements: Measurements
):
    """The timestamps are data. A writer that dropped the index would silently make the residuals
    un-era-splittable, which is the one thing they exist for."""
    FileRunRecorder(tmp_path).record(measurements)
    manifest = json.loads((tmp_path / "train" / "manifest.json").read_text())
    entry = next(a for a in manifest["artifacts"] if a.get("name") == "holdout_residuals")

    if entry["format"] == "parquet":
        table = pd.read_parquet(entry["path"])
    else:
        table = pd.read_csv(entry["path"], index_col="timestamp", parse_dates=["timestamp"])
    original = measurements.tables["holdout_residuals"]

    assert len(table) == len(original)
    np.testing.assert_allclose(table["residual"], original["residual"], rtol=1e-12)
    assert str(table.index[0]) == str(original.index[0])


def test_scalars_json_is_readable_and_carries_provenance(
    tmp_path: Path, measurements: Measurements
):
    """DERIVED. Lineage rides with the numbers in one file, not in a log nobody kept."""
    FileRunRecorder(tmp_path).record(measurements)
    payload = json.loads((tmp_path / "train" / "scalars.json").read_text())

    assert payload["scalars"]["n_test"] == N_TEST
    assert payload["provenance"]["units"] == "mJ"
    assert payload["notes"]


def test_recording_twice_replaces_only_that_stage(tmp_path: Path, measurements: Measurements):
    """DERIVED. A rerun overwrites its own artifacts; a sibling stage's are untouched."""
    recorder = FileRunRecorder(tmp_path)
    other = tmp_path / "evaluate" / "scalars.json"
    other.parent.mkdir(parents=True)
    other.write_text('{"kept": true}')

    recorder.record(measurements)
    recorder.record(measurements)

    assert json.loads(other.read_text()) == {"kept": True}
    assert len(list((tmp_path / "train" / "series").iterdir())) == len(measurements.series)


def test_the_in_memory_recorder_satisfies_the_same_contract(measurements: Measurements):
    """The Protocol claims a real seam. This is the second implementation that makes it one --
    it lets a stage be tested for "did it ship its measurements?" with no filesystem."""
    from xfel.core.contracts import RunRecorder

    recorder = InMemoryRecorder()
    assert isinstance(recorder, RunRecorder)
    assert isinstance(FileRunRecorder("/tmp/unused"), RunRecorder)

    recorder.record(measurements)
    assert recorder.by_stage("train") is measurements
    with pytest.raises(KeyError):
        recorder.by_stage("verdict")
