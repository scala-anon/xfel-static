"""Unarchived PV spans must not stop a model being built -- on EVERY training path.

WHY THIS EXISTS. Hit on S3DF 2026-08-18, submitting the epoch sweep:

    ValueError: FELDataset inputs contain 5598 non-finite value(s) across 1 column(s):
    ['SIOC:SYS0:ML00:CALC038']. Drop or impute these rows upstream.

The coverage-honest v2 puller leaves genuine NaN where a PV was unarchived for a span, rather than
zero-filling like v1. ``prepare_cells`` (the multi-cell ablation path) has mean-imputed since
2026-08-11 and even names CALC038 in its comment -- but ``build_cell_dataset``, the path
``xfel train`` uses, never did. So the static pipeline's PRIMARY command could not run on its
PRIMARY corpus, and nothing caught it because every test fixture is dense.

Two properties, and the second is the one that makes the fill defensible rather than convenient:

1. a frame with unarchived spans produces a usable dataset instead of raising;
2. the fill is the TRAIN mean and no held-out row contributes to it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.preprocess.datasets import build_cell_dataset
from xfel.preprocess.features import TARGET, feature_list
from xfel.preprocess.impute import impute_scaled_feature_nan

CELL = Cell("sase", "HXR", "NC")
MODE_COL = "primary_class"
#: The PV that actually failed on S3DF. Named so the test reads as the incident it pins.
DARK_PV = "SIOC:SYS0:ML00:CALC038"


def _cfg():
    _meta, cfg = load_recipe(
        "sase_hxr", overrides=["data.test_fraction=0.25", "data.split_embargo=0s"]
    )
    return cfg.data


def _frame(n: int = 200, *, dark_rows: slice | None = None, dark_pv: str = DARK_PV):
    """A dense single-cell frame, optionally with ``dark_pv`` unarchived over ``dark_rows``."""
    feats = feature_list("HXR")
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-07-01", periods=n, freq="min", tz="US/Pacific")
    frame = pd.DataFrame(rng.normal(size=(n, len(feats))), columns=feats, index=idx)
    frame[TARGET] = np.abs(rng.normal(1.0, 0.2, size=n))
    if dark_rows is not None:
        frame.iloc[dark_rows, frame.columns.get_loc(dark_pv)] = np.nan
    frame[MODE_COL] = "sase"
    frame["line"] = "HXR"
    frame["machine"] = "NC"
    frame["delivered"] = True
    return frame


# --- the incident ------------------------------------------------------------------------
def test_an_unarchived_span_no_longer_breaks_the_training_path():
    """The regression. Before 2026-08-18 this raised out of ``FELDataset``."""
    from xfel.model.dataset import create_dataloaders

    frame = _frame(dark_rows=slice(0, 40))
    report: dict = {}
    train, test = build_cell_dataset(frame, CELL, _cfg(), mode_col=MODE_COL, impute_report=report)

    assert report["n_imputed"] == 40
    input_cols = [c for c in train.columns if c != TARGET]
    # The real check: the loader FELDataset rejected now builds.
    create_dataloaders(train, test, input_cols, [TARGET], batch_size=16, num_workers=0)


def test_a_dense_frame_imputes_nothing():
    """The control. If this ever reports a fill, the imputer is inventing values."""
    report: dict = {}
    build_cell_dataset(_frame(), CELL, _cfg(), mode_col=MODE_COL, impute_report=report)
    assert report["n_imputed"] == 0


def test_the_report_names_the_column_and_the_count():
    """A repair must be STATED. "5598 values filled" is a population fact a reader needs; a silent
    fill makes a model over filled cells indistinguishable from one over measured cells."""
    frame = _frame(dark_rows=slice(0, 40))
    report: dict = {}
    build_cell_dataset(frame, CELL, _cfg(), mode_col=MODE_COL, impute_report=report)

    per_col = {**report["train"]["per_column"], **report["test"]["per_column"]}
    assert set(per_col) == {DARK_PV}
    assert sum(per_col.values()) == 40


def test_imputation_repairs_and_never_removes():
    """DERIVED. 200 rows in, 150/50 out at test_fraction=0.25 -- the fill must not drop a row."""
    frame = _frame(dark_rows=slice(0, 40))
    train, test = build_cell_dataset(frame, CELL, _cfg(), mode_col=MODE_COL)
    assert (len(train), len(test)) == (150, 50)


# --- the fill is the train mean, and it is leakage-safe -------------------------------------
def test_the_fill_is_zero_in_scaled_space():
    """DERIVED, and this is what makes the fill legitimate.

    Inputs use a standard scaler whose ``offset`` IS the train-block mean, so 0.0 in scaled space
    is exactly the train mean -- a value no held-out row contributed to. Filling 0.0 in RAW space
    would inject a physically meaningless number; filling the column mean in raw space would
    compute a statistic over the holdout.
    """
    frame = _frame(dark_rows=slice(0, 40))
    train, _test = build_cell_dataset(frame, CELL, _cfg(), mode_col=MODE_COL)
    assert (train[DARK_PV].iloc[:40] == 0.0).all()


def test_a_holdout_only_gap_does_not_move_the_fitted_scaler():
    """The leakage property, tested as a difference between two runs.

    An unarchived span present ONLY in the holdout must not change what the train block fits, so
    the training rows must come back byte-identical. rtol=0: the scaler saw literally the same
    rows, so any difference at all is a leak, and a tolerance would hide it.
    """
    clean = _frame()
    poisoned = _frame()
    poisoned.iloc[-30:, poisoned.columns.get_loc(DARK_PV)] = np.nan

    a_train, _a_test = build_cell_dataset(clean, CELL, _cfg(), mode_col=MODE_COL)
    b_train, _b_test = build_cell_dataset(poisoned, CELL, _cfg(), mode_col=MODE_COL)

    np.testing.assert_array_equal(a_train[DARK_PV].to_numpy(), b_train[DARK_PV].to_numpy())


def test_the_target_is_never_imputed():
    """DERIVED. A NaN target is the ``not_delivering`` class, already removed by cell selection.
    Inventing a label is not a repair, and a filled target would be scored as if measured."""
    frame = _frame(dark_rows=slice(0, 40))
    report: dict = {}
    build_cell_dataset(frame, CELL, _cfg(), mode_col=MODE_COL, impute_report=report)
    per_col = {**report["train"]["per_column"], **report["test"]["per_column"]}
    assert TARGET not in per_col


# --- the helper itself ------------------------------------------------------------------------
def test_infinities_count_as_missing():
    """DERIVED. ``FELDataset`` rejects any non-finite value, so +/-inf must be filled too --
    an inf is equally a sign the PV was not properly archived."""
    df = pd.DataFrame({"a": [1.0, np.inf, -np.inf, np.nan, 2.0]})
    out, report = impute_scaled_feature_nan(df, ["a"])
    assert report["n_imputed"] == 3
    assert np.isfinite(out["a"].to_numpy()).all()


def test_an_absent_column_is_not_an_error():
    """DERIVED. ``input_cols`` is resolved against the curated frame, but a caller may pass a name
    that curation dropped; that is not a reason to fail."""
    df = pd.DataFrame({"a": [1.0, 2.0]})
    out, report = impute_scaled_feature_nan(df, ["a", "NOT:PRESENT"])
    assert report["n_imputed"] == 0
    assert list(out.columns) == ["a"]


def test_an_all_nan_column_fills_entirely():
    """DERIVED, and worth stating: a PV dark for the WHOLE span becomes a constant-zero column.
    That is a column of zero information occupying an input slot -- not an error here, but the
    reason the report exists, because only the count makes it visible."""
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan]})
    out, report = impute_scaled_feature_nan(df, ["a"])
    assert report["n_imputed"] == 3
    assert (out["a"] == 0.0).all()


@pytest.mark.parametrize("n_bad", [0, 1, 7])
def test_the_count_is_exact(n_bad: int):
    """DERIVED. The reported count must equal the number of cells actually filled."""
    values = np.arange(20, dtype=float)
    values[:n_bad] = np.nan
    _out, report = impute_scaled_feature_nan(pd.DataFrame({"a": values}), ["a"])
    assert report["n_imputed"] == n_bad
