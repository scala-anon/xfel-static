"""The time split: boundaries, counts, embargo, and the one guarantee that matters.

**Every test timestamp is strictly later than every train timestamp.** Archiver snapshots are
~1 Hz and heavily autocorrelated, so a random split leaks near-duplicate neighbours across the
boundary and inflates the score (Auralee's rule, CLAUDE.md invariant 1). Chronological holdout with
an embargo gap is what buys that guarantee.

⚠ **A row count is not a time window.** Boundaries are asserted as timestamps, per cell. On the
real corpus 500 rows is ~46 min on sase and a median of 123 min (p90 ~5 days) on xleap -- the same
row count, two different questions.
"""

from __future__ import annotations

import pandas as pd
import pytest
from contracts.fixtures import edge_cases as ec
from contracts.fixtures import schema_real as sr

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.prepare import prepare_cells
from xfel.preprocess.preprocessing import preprocess_pipeline
from xfel.preprocess.split import TimeBasedSplit

SXR_CELLS = [Cell("sase", "SXR", "SC"), Cell("xleap", "SXR", "SC")]


def _cfg(recipe: str = "sase_hxr", **overrides):
    opts = ["data.test_fraction=0.25", "data.split_embargo=0s"]
    opts += [f"data.{k}={v}" for k, v in overrides.items()]
    _meta, cfg = load_recipe(recipe, overrides=opts)
    return cfg


def _prep(frame, line: str = "HXR", cfg=None, group_col: str | None = None):
    cfg = cfg if cfg is not None else _cfg()
    return preprocess_pipeline(
        frame,
        candidate_inputs=feature_list(line),
        output_cols=[target_for(line)],
        config=cfg.data,
        group_col=group_col,
    )


# --- the guarantee ----------------------------------------------------------------------------
def test_every_train_row_precedes_every_test_row():
    """DERIVED. Invariant 1, stated directly. A random split breaks this immediately."""
    frame = ec.base_frame()
    train, test = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(frame, time_col=None)
    assert train.index.max() < test.index.min()


def test_the_split_is_by_position_in_time_order():
    """DERIVED. 160 rows, ``round(160 * 0.25) = 40`` test rows, 120 train. The boundary is the
    121st row by time -- 120 minutes after the 00:00 start on a 1-minute cadence."""
    frame = ec.base_frame()
    train, test = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(frame, time_col=None)

    assert (len(train), len(test)) == (120, 40)
    assert test.index.min() == pd.Timestamp("2026-02-01 02:00:00", tz="US/Pacific")


def test_an_unsorted_frame_is_sorted_before_splitting():
    """DERIVED. ``TimeBasedSplit`` sorts by the index first, so input order cannot change the cut.
    A splitter that trusted input order would silently produce a random split on a shuffled frame."""
    frame = ec.base_frame()
    shuffled = frame.sample(frac=1.0, random_state=0)
    a = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(frame, time_col=None)
    b = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(shuffled, time_col=None)
    assert a[0].index.equals(b[0].index)
    assert a[1].index.equals(b[1].index)


def test_an_empty_frame_cannot_be_split():
    """DERIVED. Silently returning two empty frames would let a run "succeed" with no holdout."""
    with pytest.raises(ValueError, match="cannot split an empty"):
        TimeBasedSplit().split(ec.base_frame().iloc[:0], time_col=None)


def test_a_test_fraction_that_yields_no_test_rows_raises():
    """DERIVED. ``round(160 * 0.001) = 0``. An empty holdout is not a small holdout."""
    with pytest.raises(ValueError, match="yields 0 test rows"):
        TimeBasedSplit(test_fraction=0.001).split(ec.base_frame(), time_col=None)


# --- embargo -----------------------------------------------------------------------------------
def test_the_embargo_drops_train_rows_and_never_test_rows():
    """DERIVED. On a 1-minute cadence a 10-minute embargo removes the 10 train rows within 10
    minutes of the test start. The test block is untouched -- the embargo protects the holdout by
    shrinking the training set, not by moving the boundary.

    ``keep = train_times < (test_start - embargo)`` is strict, so a row exactly at the cutoff goes.
    """
    frame = ec.base_frame()
    plain = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(frame, time_col=None)
    gapped = TimeBasedSplit(test_fraction=0.25, embargo="10min").split(frame, time_col=None)

    assert len(gapped[1]) == len(plain[1]) == 40
    assert len(gapped[0]) == len(plain[0]) - 10
    assert gapped[1].index.min() == plain[1].index.min()
    assert gapped[1].index.min() - gapped[0].index.max() >= pd.Timedelta("10min")


# --- per-cell boundaries -----------------------------------------------------------------------
def test_each_cell_splits_at_its_own_boundary():
    """DERIVED from the schema-real fixture's interleave, and this is the geometry that makes the
    cell-safe fit block necessary.

    sase holds 450 rows (positions 0-224 and 300-524), xleap 150 (225-299 and 525-599). Each cell
    cuts at ``round(n * 0.75)`` of ITS OWN rows: sase's 338th row is at position 413, xleap's 112th
    at 562. On a 1-second cadence from 00:00:00 that is 00:06:53 and 00:09:22 -- **two different
    times**, 2m29s apart, which is exactly why a union-wide fit block reaches into sase's holdout.
    """
    prepared = prepare_cells(
        sr.schema_real_frame(), SXR_CELLS, _cfg("static_sxr_v2"), mode_col=sr.MODE_COL
    )
    counts = {c.key: (len(tr), len(te)) for c, (tr, te) in prepared.per_cell_frames.items()}
    bounds = {c.key: te.index.min() for c, (_tr, te) in prepared.per_cell_frames.items()}

    assert counts == {"sase|SXR|SC": (338, 112), "xleap|SXR|SC": (112, 38)}
    assert bounds == {
        "sase|SXR|SC": pd.Timestamp("2026-01-05 00:06:53", tz="US/Pacific"),
        "xleap|SXR|SC": pd.Timestamp("2026-01-05 00:09:22", tz="US/Pacific"),
    }
    assert bounds["sase|SXR|SC"] < bounds["xleap|SXR|SC"]


def test_the_ordering_guarantee_holds_within_every_cell():
    """DERIVED. Asserted per cell, because it is a per-cell property: the cells interleave in time,
    so a sase training row IS genuinely later than many xleap holdout rows and a union-wide check
    would be both wrong and meaningless."""
    prepared = prepare_cells(
        sr.schema_real_frame(), SXR_CELLS, _cfg("static_sxr_v2"), mode_col=sr.MODE_COL
    )
    for cell, (train, test) in prepared.per_cell_frames.items():
        assert train.index.max() < test.index.min(), f"{cell.key}: split is not chronological"


def test_split_boundaries_do_not_depend_on_scaling():
    """DERIVED. Scaling is an affine map on values; it cannot move a boundary defined by row order
    in time. Splitting the unscaled curated frame must reproduce ``prepare_cells``'s boundaries."""
    frame = sr.schema_real_frame()
    cfg = _cfg("static_sxr_v2")
    curated = _prep(frame, line="SXR", cfg=cfg, group_col=sr.MODE_COL)
    prepared = prepare_cells(frame, SXR_CELLS, cfg, mode_col=sr.MODE_COL)

    splitter = TimeBasedSplit(test_fraction=0.25, embargo="0s")
    for cell in SXR_CELLS:
        sub = curated["df"][curated["df"][sr.MODE_COL] == cell.mode].sort_index()
        _train, test = splitter.split(sub, time_col=None)
        _ptrain, ptest = prepared.per_cell_frames[cell]
        assert test.index.min() == ptest.index.min()
        assert len(test) == len(ptest)


def test_a_cell_with_too_few_rows_is_skipped_with_a_note():
    """DERIVED. A cell with a single row cannot be split; ``prepare_cells`` records it and carries
    on. A crash here would let one thin mode take down a whole comparison."""
    frame = ec.cell_with_one_row()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    prepared = prepare_cells(frame, cells, _cfg(), mode_col=ec.MODE_COL)

    assert [c.key for c in prepared.per_cell_frames] == ["sase|HXR|NC"]
    assert prepared.notes == ("cell xleap|HXR|NC: <2 clean rows -- skipped",)


# --- duplicate timestamps: what actually happens ------------------------------------------------
def test_duplicate_timestamps_are_not_rejected():
    """DERIVED by measurement, and it CONTRADICTS the design note that predicted a hard failure.

    Measured 2026-08-18: nothing in ``preprocess_pipeline`` or ``TimeBasedSplit`` checks index
    uniqueness. A frame with duplicated timestamps passes through with every row intact.

    Pinned as current behavior, not endorsed. Duplicate 1 Hz snapshots are a pull artifact, and the
    validation gate (``src/xfel/validate/``, not yet built) is where a check belongs -- see that
    package's docstring. If a uniqueness check is added, this test is the one to update, and
    deliberately.
    """
    frame = ec.duplicate_timestamp(n_dupes=3)
    assert not frame.index.is_unique
    result = _prep(frame)
    assert len(result["df"]) == len(frame) == 163


def test_a_duplicate_on_the_boundary_breaks_the_ordering_guarantee():
    """DERIVED, and it is the concrete harm the test above only hints at.

    ``TimeBasedSplit`` cuts by row POSITION, so two rows sharing the boundary timestamp land on
    opposite sides: ``train.index.max() == test.index.min()``. Every row is still in time order and
    nothing raises -- the guarantee fails silently. That is precisely the shape of defect a
    validation gate exists to catch, and the reason index uniqueness is worth checking upstream.
    """
    frame = ec.duplicate_at_split_boundary()
    curated = _prep(frame)["df"]
    train, test = TimeBasedSplit(test_fraction=0.25, embargo="0s").split(curated, time_col=None)

    assert train.index.max() == test.index.min()
    assert not (train.index.max() < test.index.min()), (
        "if this now passes, index uniqueness is being enforced somewhere -- good, but update "
        "this test deliberately rather than deleting it"
    )
