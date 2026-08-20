"""What an ingested frame must LOOK like. Schema only -- never values.

Values are a pickle read: volume without information, and pinning them would be a golden test of
the archiver rather than of this pipeline. What must not drift is the shape everything downstream
assumes: the tag columns exist and carry the right dtype, the index is a tz-aware
``DatetimeIndex``, and every candidate PV the model expects is present.

These run against :mod:`contracts.fixtures.schema_real` -- synthetic values on the real 280-PV SXR
schema. No ``XFEL_DATA_ROOT``, no S3DF, no real measurement.

⚠ Two of these assert things the pipeline does NOT currently enforce (index uniqueness,
monotonicity). They hold for the fixture and are the checks a real ingested frame should pass; the
gate that would enforce them on real data is :mod:`xfel.validate`, which is a seam, not code. Each
such test says so.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from contracts.fixtures import schema_real as sr

from xfel.preprocess.features import feature_list, target_for

#: The non-PV columns the labeling and cell-selection stages key on.
TAG_COLUMNS = ("primary_class", "line", "machine", "delivered")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return sr.schema_real_frame()


# --- columns ------------------------------------------------------------------------------------
def test_every_candidate_pv_is_present(frame: pd.DataFrame):
    """DERIVED. ``_check_schema`` raises if any of the line's features is missing, so a frame that
    is short a PV cannot train at all. Asserted against ``feature_list`` rather than a literal."""
    missing = [pv for pv in feature_list(sr.LINE) if pv not in frame.columns]
    assert missing == [], f"{len(missing)} SXR feature PVs absent, e.g. {missing[:5]}"


def test_the_target_column_is_present(frame: pd.DataFrame):
    """DERIVED. The target's absence is fatal, not a curation decision -- there is nothing to fit."""
    assert target_for(sr.LINE) in frame.columns


def test_the_tag_columns_are_present(frame: pd.DataFrame):
    """DERIVED. ``select_cell_rows`` narrows on ``primary_class``, ``line`` and ``machine``, and
    silently skips the narrowing for a column that is absent -- so a missing ``machine`` column
    does not raise, it just merges two machines into one cell."""
    for col in TAG_COLUMNS:
        assert col in frame.columns, f"tag column {col!r} missing"


def test_the_column_set_is_exactly_features_plus_target_plus_tags(frame: pd.DataFrame):
    """DERIVED. An unexpected extra column is how a label input reaches the feature vector; the
    whitelist is what stops it, and this states the whitelist is complete."""
    expected = {*feature_list(sr.LINE), target_for(sr.LINE), *TAG_COLUMNS}
    assert set(frame.columns) == expected


def test_the_column_count(frame: pd.DataFrame):
    """DERIVED. 280 PVs + 1 target + 4 tags = 285. Stated as arithmetic, not as a literal."""
    assert len(frame.columns) == len(feature_list(sr.LINE)) + 1 + len(TAG_COLUMNS) == 285


# --- dtypes --------------------------------------------------------------------------------------
def test_every_pv_and_the_target_are_float64(frame: pd.DataFrame):
    """DERIVED. ``fit_scaler`` calls ``to_numpy(dtype=np.float64)``; an object-dtype PV column
    (a string that slipped through a pull) raises there rather than here, far from the cause."""
    numeric = [*feature_list(sr.LINE), target_for(sr.LINE)]
    wrong = {c: str(frame[c].dtype) for c in numeric if frame[c].dtype != np.float64}
    assert wrong == {}, f"non-float64 measurement columns: {wrong}"


def test_the_delivery_flag_is_boolean(frame: pd.DataFrame):
    """DERIVED. The gate does ``out.loc[~out["delivered"], ...]``; a float or object column makes
    ``~`` mean something else entirely."""
    assert frame["delivered"].dtype == np.bool_


def test_the_mode_column_is_not_numeric(frame: pd.DataFrame):
    """DERIVED. ``primary_class`` is compared to mode NAMES. Mode is CONDITIONING, never an output
    and never a magnitude -- a numeric encoding here would make ``== "sase"`` silently false."""
    assert not pd.api.types.is_numeric_dtype(frame["primary_class"])
    assert set(frame["primary_class"].unique()) <= {"sase", "xleap", "not_delivering"}


# --- the index -----------------------------------------------------------------------------------
def test_the_index_is_a_timezone_aware_datetime_index(frame: pd.DataFrame):
    """DERIVED. ``TimeBasedSplit`` raises without a ``DatetimeIndex``, and tz-awareness is not
    cosmetic: the archiver pull carries local wall-clock because the program calendar is written in
    it, and comparing a tz-aware index against a naive ``Timestamp`` raises rather than guessing.
    That exact mismatch killed a job after a full corpus load (job 34607522).
    """
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.tz is not None


def test_the_index_is_monotonically_increasing(frame: pd.DataFrame):
    """Holds for the fixture; NOT enforced by the pipeline.

    ``TimeBasedSplit`` sorts defensively, so an unsorted frame is handled -- but a frame that
    arrives unsorted usually means two pulls were concatenated, and that is worth knowing before
    anything is fitted. The enforcement point is :mod:`xfel.validate`, which is a seam, not code.
    """
    assert frame.index.is_monotonic_increasing


def test_the_index_is_unique(frame: pd.DataFrame):
    """Holds for the fixture; NOT enforced by the pipeline.

    Measured 2026-08-18: nothing rejects duplicate timestamps, and a duplicate landing on the split
    boundary breaks ``train.index.max() < test.index.min()`` silently -- see
    ``test_split_contract.py::test_a_duplicate_on_the_boundary_breaks_the_ordering_guarantee``.
    This is the check that would prevent it, asserted here on the shape a real frame should have.
    """
    assert frame.index.is_unique


def test_the_cadence_is_regular(frame: pd.DataFrame):
    """DERIVED for the fixture (1 Hz by construction), and it is the reason a row count is not a
    time window. On the real corpus the cadence is nominally 1 Hz but delivery is intermittent, so
    500 rows is ~46 min on sase and a median of 123 min on xleap -- report windows in TIME.
    """
    deltas = frame.index.to_series().diff().dropna().unique()
    assert list(deltas) == [pd.Timedelta(seconds=1)]


# --- population ------------------------------------------------------------------------------------
def test_both_cells_are_populated(frame: pd.DataFrame):
    """DERIVED. 600 rows, 25% xleap per block -> 450 sase / 150 xleap. A schema fixture with one
    empty cell would make every per-cell test vacuous."""
    assert frame["primary_class"].value_counts().to_dict() == {"sase": 450, "xleap": 150}


def test_no_measurement_column_is_all_nan(frame: pd.DataFrame):
    """DERIVED. An all-NaN PV survives curation only to be mean-imputed to a constant, which is a
    column of zero information occupying an input slot. Worth catching at ingestion."""
    numeric = [*feature_list(sr.LINE), target_for(sr.LINE)]
    empty = [c for c in numeric if frame[c].isna().all()]
    assert empty == []


def test_the_target_is_non_negative(frame: pd.DataFrame):
    """DERIVED from physics: pulse energy in mJ cannot be negative, and the model's head is Softplus
    (output >= 0). A negative target is a broken read, not an outlier -- so it belongs to the
    validation gate, not to the Tukey fence, which would merely clip it into range."""
    assert (frame[target_for(sr.LINE)].dropna() >= 0).all()


def test_the_fixture_carries_no_real_measurement():
    """DERIVED, and it is the property that makes this fixture committable.

    Two independent seeds must produce different values on the same schema. If they did not, the
    generator would be returning stored data rather than drawing it.
    """
    a = sr.schema_real_frame(n_rows=120, seed=0)
    b = sr.schema_real_frame(n_rows=120, seed=1)
    target = target_for(sr.LINE)

    assert list(a.columns) == list(b.columns), "the schema must not depend on the seed"
    assert not np.allclose(a[target].to_numpy(), b[target].to_numpy())


def test_the_fixture_is_reproducible_at_a_fixed_seed():
    """DERIVED. Same seed, same frame -- otherwise every pin built on it is noise."""
    a = sr.schema_real_frame(n_rows=120, seed=0)
    b = sr.schema_real_frame(n_rows=120, seed=0)
    pd.testing.assert_frame_equal(a, b)
