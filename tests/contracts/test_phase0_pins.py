"""Phase 0 characterization pins: the DECISIONS the static pipeline makes today.

Why these exist. ``tests/golden/test_golden_numeric.py`` pins the numbers, and it is a strong
anchor -- but it is blind to a whole class of change. Measured in this repo on 2026-08-18:
flipping ``fit_selection_on_train`` / ``fit_fences_on_train`` moved all 7 Tukey fences, including
the target's, and left every RMSE byte-identical. A metric pin cannot see that. These pins can.

They exist to make a structural refactor a *verified* pure move: if a symbol relocation changes
which columns survive curation, how many rows the fitting block sees, or where a split boundary
falls, one of these fails by name.

Provenance of each value is stated per test as **DERIVED** (reasoned from the fixture geometry and
the configuration, and the reasoning is in the docstring) or **SNAPSHOT** (read off the current
implementation because it is a float or an RNG draw). Snapshots are flagged deliberately: the
hazard in unsupervised pin construction is cementing a current bug as the expected answer.

Fixture: ``tests/golden/test_golden_numeric.py::_labeled_frame`` via ``conftest.py`` -- imported,
never retyped. 240 rows = 2 cycles x 2 modes x 60, 1-minute cadence from 2024-07-01 00:00 Pacific,
6 noise features drawn ``N(0, 1)``, target ``abs(N(offset + 1.0, 0.3))``, ``default_rng(0)``.
Config: recipe ``sase_hxr`` with ``test_fraction=0.25``, ``split_embargo=0s``.

Produced by: ``.venv/bin/python -m pytest -q tests/contracts``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.preprocess.datasets import select_cell_rows
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.prepare import prepare_cells
from xfel.preprocess.preprocessing import preprocess_pipeline
from xfel.preprocess.split import TimeBasedSplit

MODE_COL = "primary_class"
LINE = "HXR"
CELLS = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]

# The 6 columns the fixture actually carries: ``feature_list("HXR")[:6]``. Order is load-bearing --
# it indexes the model's input array -- so this is compared as an ordered list, never as a set.
EXPECTED_INPUT_COLS = [
    "QUAD:LI21:211:BACT",
    "QUAD:LI21:221:BACT",
    "QUAD:LI21:243:BACT",
    "QUAD:LI21:251:BACT",
    "QUAD:LI21:271:BACT",
    "QUAD:LI21:335:BACT",
]
EXPECTED_TARGET = "GDET:FEE1:241:ENRC"


# --- fixtures ------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def combined_frame(labeled_frame):
    """The two cells' rows concatenated and time-sorted -- what ``prepare_cells`` curates on."""
    present = [select_cell_rows(labeled_frame, c, MODE_COL) for c in CELLS]
    return pd.concat(present).sort_index()


@pytest.fixture(scope="session")
def prep_ungrouped(combined_frame, ablation_cfg):
    """``preprocess_pipeline`` with ``group_col=None`` -- the path the golden's prep takes."""
    return preprocess_pipeline(
        combined_frame,
        candidate_inputs=feature_list(LINE),
        output_cols=[target_for(LINE)],
        config=ablation_cfg.data,
    )


@pytest.fixture(scope="session")
def prep_grouped(combined_frame, ablation_cfg):
    """``preprocess_pipeline`` with ``group_col=MODE_COL`` -- the path ``prepare_cells`` takes."""
    return preprocess_pipeline(
        combined_frame,
        candidate_inputs=feature_list(LINE),
        output_cols=[target_for(LINE)],
        config=ablation_cfg.data,
        group_col=MODE_COL,
    )


@pytest.fixture(scope="session")
def prepared(labeled_frame, ablation_cfg):
    """The full curate -> scale -> per-cell-split product."""
    return prepare_cells(labeled_frame, CELLS, ablation_cfg, mode_col=MODE_COL)


# --- the fixture's own geometry (so every later "derived" claim rests on something checked) --
def test_the_fixture_is_the_240_row_two_mode_frame(combined_frame):
    """DERIVED. 2 cycles x 2 modes x 60 rows = 240, one row per minute, no gaps, no duplicates."""
    assert len(combined_frame) == 240
    assert combined_frame.index.is_monotonic_increasing
    assert combined_frame.index.is_unique
    assert combined_frame.index[0] == pd.Timestamp("2024-07-01 00:00:00", tz="US/Pacific")
    deltas = combined_frame.index.to_series().diff().dropna().unique()
    assert list(deltas) == [pd.Timedelta(minutes=1)]
    assert combined_frame[MODE_COL].value_counts().to_dict() == {"sase": 120, "xleap": 120}


# --- repair vs removal ----------------------------------------------------------------------
def test_preprocess_pipeline_removes_no_rows(combined_frame, prep_ungrouped):
    """DERIVED. Preprocessing CLIPS and CAPS; only ``dataset_filter`` removes rows, and the
    ``sase_hxr`` recipe declares no ``filter_bounds`` and no ``exclusion_windows``. Row count out
    must therefore equal row count in. This is the most misread behavior in the pipeline: a drop
    appearing here would be a new censoring mechanism, not a tuning change.
    """
    assert len(prep_ungrouped["df"]) == len(combined_frame) == 240


def test_preprocess_pipeline_preserves_the_index(combined_frame, prep_ungrouped):
    """DERIVED. Clipping is in-place on values; the DatetimeIndex the split depends on is untouched."""
    assert prep_ungrouped["df"].index.equals(combined_frame.index)


# --- curation decisions ----------------------------------------------------------------------
def test_curated_input_columns_are_the_six_fixture_features_in_order(prep_ungrouped):
    """DERIVED. ``select_features`` keeps candidates PRESENT in the frame, minus low-variability
    and minus the output column. The fixture carries exactly ``feature_list("HXR")[:6]`` plus the
    target, all drawn from N(0,1), so all six survive -- in candidate order.

    ORDER is asserted, not membership: ``input_cols`` indexes the model's input array, so a
    reordering silently permutes every learned weight.
    """
    assert list(prep_ungrouped["input_cols"]) == EXPECTED_INPUT_COLS


def test_input_dim_is_six(prep_ungrouped):
    """DERIVED. ``input_dim`` is ``len(input_cols)``; six features are present and none is dropped."""
    assert len(prep_ungrouped["input_cols"]) == 6


def test_the_target_is_never_an_input(prep_ungrouped):
    """DERIVED. ``select_features`` excludes ``output_cols`` from the inputs -- structurally, so a
    refactor that reintroduced it would leak the label straight into the feature vector."""
    assert prep_ungrouped["output_cols"] == [EXPECTED_TARGET]
    assert EXPECTED_TARGET not in prep_ungrouped["input_cols"]


def test_curation_candidate_and_availability_counts(prep_ungrouped):
    """DERIVED. 343 HXR candidates are offered; 6 are present in the fixture; 6 are selected.
    ``n_available < n_candidates`` is expected here and is not a defect -- the fixture is narrow
    on purpose. What must not change is that availability is computed against the frame.
    """
    report = prep_ungrouped["curation_report"]
    assert report["n_candidates"] == 343
    assert report["n_available"] == 6
    assert report["n_selected"] == 6


def test_no_column_is_dropped_as_low_variability(prep_ungrouped):
    """DERIVED. All six features are ``N(0, 1)`` draws: full range (P99-P1) is O(4), far above the
    1e-6 absolute threshold, and relative IQR is ~0.3, far above the 0.01 threshold. Nothing is
    near-constant, so nothing is dropped and nothing is retained.
    """
    report = prep_ungrouped["curation_report"]
    assert report["dropped_low_variability"] == []
    assert report["retained_low_variability"] == []
    assert report["drop_reasons"] == {}


def test_retention_policy_is_the_historical_default(prep_ungrouped):
    """DERIVED. ``sase_hxr`` sets none of the retention knobs, so the schema defaults apply and the
    column set is the historical one. Recording "no column was rescued" is itself the statement."""
    assert prep_ungrouped["curation_report"]["retention_policy"] == {
        "retain_configuration_features": False,
        "curation_exempt": [],
        "extra_exempt": [],
    }


def test_nothing_is_exempt_from_the_tukey_clip(prep_ungrouped):
    """DERIVED. ``clip_exempt`` is the intersection of retained/derived columns with the inputs.
    Nothing was retained and no machine indicator was added, so it is empty."""
    assert prep_ungrouped["curation_report"]["clip_exempt"] == []


# --- leakage provenance (CLAUDE.md invariant 2, as an assertion) ------------------------------
def test_feature_selection_is_fitted_on_the_train_block(prep_ungrouped):
    """DERIVED from the shipped schema defaults, which were flipped from a leaky ``False`` on
    2026-08-18. ``selection_fit_on == "train"`` is the recorded provenance that holdout rows did
    not decide which columns exist. Turning this back to ``"combined"`` is a leak, not a tuning.
    """
    assert prep_ungrouped["curation_report"]["selection_fit_on"] == "train"


def test_tukey_fences_are_fitted_on_the_train_block(prep_ungrouped):
    """DERIVED, same source. ``fences_fit_on == "train"`` is the provenance that held-out rows did
    not move the clipping bounds -- including the fence on the TARGET column."""
    assert prep_ungrouped["curation_report"]["fences_fit_on"] == "train"


def test_ungrouped_fit_block_is_the_earliest_three_quarters(prep_ungrouped):
    """DERIVED. Without ``group_col`` the fit block is ``round(240 * (1 - 0.25)) = 180`` rows --
    the earliest 180 by time. This is the number that says how much data the statistics saw."""
    assert prep_ungrouped["curation_report"]["n_selection_fit_rows"] == 180


def test_cell_safe_fit_block_stops_at_the_earliest_cell_holdout(prep_grouped):
    """DERIVED, and this is the pin that matters most.

    With ``cell_safe_fit_block=True`` and ``group_col``, the block ends at the EARLIEST cell's
    holdout start, not the union cut. Arithmetic on this fixture: each cell has 120 rows, so its
    cut is ``round(120 * 0.75) = 90``. sase occupies minutes 0-59 and 120-179, so its 90th row
    (0-indexed) is minute 150; xleap occupies 60-119 and 180-239, so its 90th is minute 210. The
    boundary is ``min(150, 210) = 150``, leaving rows at minutes 0-149 -> 150 rows.

    That 150 < 180 is the whole point: the union block would have reached 30 rows into sase's
    holdout. On the real SXR corpus the same gap swallows all of xleap era 0.
    """
    assert prep_grouped["curation_report"]["n_selection_fit_rows"] == 150


def test_prepare_cells_uses_the_cell_safe_block(prepared):
    """DERIVED. ``prepare_cells`` passes ``group_col=MODE_COL``, so the report it hands on is the
    grouped one. The provenance must survive the pass-through, or a job cannot report what prep saw.
    """
    report = prepared.curation_report
    assert report["selection_fit_on"] == "train"
    assert report["fences_fit_on"] == "train"
    assert report["n_selection_fit_rows"] == 150


# --- outlier (Tukey fence) accounting ---------------------------------------------------------
def test_fences_are_computed_for_every_input_and_the_target(prep_ungrouped):
    """DERIVED. ``clip_targets`` is True on this recipe, so the clip column list is the six inputs
    plus the target; all seven have >= 100 finite rows, so all seven get a fence."""
    assert list(prep_ungrouped["outlier_report"]) == [*EXPECTED_INPUT_COLS, EXPECTED_TARGET]


def test_no_value_is_clipped_when_fences_are_fitted_on_the_union_cut(prep_ungrouped):
    """SNAPSHOT (RNG-dependent). Every count is 0.

    Plausibility, not proof: a 3xIQR Tukey fence on a normal sample sits at roughly +/-4.2 sigma,
    and 240 draws from N(0,1) reach ~3.2 sigma. Zero clipped is the expected outcome, and the
    design doc measured the same zero. But the exact counts are a property of ``default_rng(0)``,
    so this is flagged as a snapshot: it pins that the accounting did not change, not that 0 is
    the only defensible answer.
    """
    counts = {c: r["n_outliers"] for c, r in prep_ungrouped["outlier_report"].items()}
    assert counts == dict.fromkeys([*EXPECTED_INPUT_COLS, EXPECTED_TARGET], 0)


def test_cell_safe_fences_clip_exactly_one_value(prep_grouped):
    """SNAPSHOT (RNG-dependent), and worth stating plainly: the leakage-safe fit block is NARROWER
    (150 rows vs 180), so its fences are tighter and one value on ``QUAD:LI21:243:BACT`` now falls
    outside. That single clip is the visible cost of not fitting on the holdout -- it is the
    correct behavior, not a defect. Every other column still clips nothing.
    """
    counts = {c: r["n_outliers"] for c, r in prep_grouped["outlier_report"].items()}
    assert counts == {
        "QUAD:LI21:211:BACT": 0,
        "QUAD:LI21:221:BACT": 0,
        "QUAD:LI21:243:BACT": 1,
        "QUAD:LI21:251:BACT": 0,
        "QUAD:LI21:271:BACT": 0,
        "QUAD:LI21:335:BACT": 0,
        EXPECTED_TARGET: 0,
    }


def test_the_fit_block_choice_actually_moves_the_fences(prep_ungrouped, prep_grouped):
    """DERIVED (a difference, not a value). The two fit blocks are different row sets, so their
    quantiles differ and every fence must differ. This is the property that makes the provenance
    pins load-bearing: the golden RMSEs are byte-identical across this change.
    """
    for col in prep_ungrouped["outlier_report"]:
        a = prep_ungrouped["outlier_report"][col]["bounds"]
        b = prep_grouped["outlier_report"][col]["bounds"]
        assert a != b, f"{col}: fences identical across fit blocks -- the group_col had no effect"


def test_fence_bounds_on_the_union_cut(prep_ungrouped):
    """SNAPSHOT (floats). Pinned so a change in the quantile computation is visible.

    rtol=1e-12: these are float64 quantile arithmetic on 180 values with no reduction ordering
    ambiguity, so they reproduce to the last bit on one machine; the tolerance exists only to
    absorb a BLAS/numpy reassociation, not to give the values room to move. Anything looser could
    hide a genuine change in which rows define the fence.
    """
    expected = {
        "QUAD:LI21:211:BACT": (-4.2710392773955945, 4.104847864199641),
        "QUAD:LI21:221:BACT": (-4.6981769997467495, 4.620433792084742),
        "QUAD:LI21:243:BACT": (-4.1438463146668525, 4.131629113396266),
        "QUAD:LI21:251:BACT": (-4.794266541148459, 4.809108117322915),
        "QUAD:LI21:271:BACT": (-4.404064730610748, 4.261074592726942),
        "QUAD:LI21:335:BACT": (-5.422696158029982, 5.282246725665412),
        EXPECTED_TARGET: (-13.743725094328743, 20.416037750297942),
    }
    for col, bounds in expected.items():
        np.testing.assert_allclose(
            prep_ungrouped["outlier_report"][col]["bounds"], bounds, rtol=1e-12
        )


# --- validity cap (repair, counted separately from removal) ------------------------------------
def test_no_validity_cap_report_when_no_cap_is_configured(prep_ungrouped, ablation_cfg):
    """DERIVED. ``sase_hxr`` leaves ``target_validity_cap`` unset, so the cap stage does not run
    and the report is empty. An empty report means "not applied", never "applied and found nothing".
    """
    assert ablation_cfg.data.target_validity_cap is None
    assert prep_ungrouped["validity_cap_report"] == {}


def test_validity_cap_counts_rows_above_the_cap_and_drops_none(combined_frame):
    """DERIVED. The cap is a repair: ``n_capped`` must equal the number of rows strictly above the
    cap, ``n_finite`` the number of finite target rows, and the row count must not change.

    Both sides are computed here rather than pinned as literals, so this asserts the *rule*.
    On this fixture with cap=1.5 the numbers land at 125 of 240 (xleap's target is centred at 6.0,
    so most of it caps) -- a deliberately biting cap, chosen so the assertion has teeth.
    """
    cap = 1.5
    _meta, cfg = load_recipe(
        "sase_hxr",
        overrides=[
            "data.test_fraction=0.25",
            "data.split_embargo=0s",
            f"data.target_validity_cap={cap}",
        ],
    )
    expected_capped = int((combined_frame[EXPECTED_TARGET] > cap).sum())
    expected_finite = int(combined_frame[EXPECTED_TARGET].notna().sum())

    result = preprocess_pipeline(
        combined_frame,
        candidate_inputs=feature_list(LINE),
        output_cols=[target_for(LINE)],
        config=cfg.data,
    )
    report = result["validity_cap_report"][EXPECTED_TARGET]

    assert report["n_capped"] == expected_capped == 125
    assert report["n_finite"] == expected_finite == 240
    assert report["cap"] == cap
    assert len(result["df"]) == 240, "the validity cap must repair, never remove"
    assert result["df"][EXPECTED_TARGET].max() <= cap


# --- split contract -----------------------------------------------------------------------------
def test_per_cell_split_row_counts(prepared):
    """DERIVED. Each cell has 120 rows; ``TimeBasedSplit`` takes ``round(120 * 0.25) = 30`` as test
    and the remaining 90 as train. Embargo is 0s, so no train row is dropped in the gap."""
    counts = {c.key: (len(tr), len(te)) for c, (tr, te) in prepared.per_cell_frames.items()}
    assert counts == {"sase|HXR|NC": (90, 30), "xleap|HXR|NC": (90, 30)}


def test_per_cell_split_boundary_timestamps(prepared):
    """DERIVED from the fixture's interleave. sase holds minutes 0-59 and 120-179, so its 90th row
    is minute 150 -> 02:30 Pacific. xleap holds 60-119 and 180-239, so its 90th is minute 210 ->
    03:30. The boundary is reported in TIME, not in row index, because a row count is not a window.
    """
    boundaries = {c.key: te.index.min() for c, (_tr, te) in prepared.per_cell_frames.items()}
    assert boundaries == {
        "sase|HXR|NC": pd.Timestamp("2024-07-01 02:30:00", tz="US/Pacific"),
        "xleap|HXR|NC": pd.Timestamp("2024-07-01 03:30:00", tz="US/Pacific"),
    }


def test_every_train_row_precedes_every_test_row(prepared):
    """DERIVED, and it is Auralee's rule made checkable: a random split would break this and would
    leak autocorrelated neighbours across the boundary."""
    for cell, (train, test) in prepared.per_cell_frames.items():
        assert train.index.max() < test.index.min(), f"{cell.key}: split is not chronological"


def test_no_cell_is_skipped(prepared):
    """DERIVED. Both cells have 120 clean rows, well above the 2-row floor, so neither is skipped
    and ``notes`` is empty. A note appearing here means a cell silently left the comparison."""
    assert set(prepared.per_cell_frames) == set(CELLS)
    assert prepared.notes == ()


def test_split_boundaries_are_independent_of_scaling(prep_ungrouped, prepared):
    """DERIVED. Scaling is an affine map on values; it cannot move a boundary defined by row order
    in time. Splitting the UNSCALED curated frame must reproduce ``prepare_cells``'s boundaries."""
    splitter = TimeBasedSplit(test_fraction=0.25, embargo="0s")
    for cell in CELLS:
        sub = select_cell_rows(prep_ungrouped["df"], cell, MODE_COL).sort_index()
        _train, test = splitter.split(sub, time_col=None)
        _ptrain, ptest = prepared.per_cell_frames[cell]
        assert test.index.min() == ptest.index.min()
        assert len(test) == len(ptest)


# --- feature contract -----------------------------------------------------------------------------
def test_feature_set_lengths():
    """SNAPSHOT of a declared surface. 343 HXR / 280 SXR. The SXR count is the asserted set
    (2026-07-22 archiver probe) and CLAUDE.md states it; the HXR count is read off the table.
    ``FEATURE_SETS`` defines ``input_dim``, so a silent addition or deletion changes the model's
    input width -- that is why the pin is exact rather than ``> 200``.
    """
    assert len(feature_list("HXR")) == 343
    assert len(feature_list("SXR")) == 280


def test_feature_lists_have_no_duplicates():
    """DERIVED. A duplicated PV would occupy two input slots with one signal."""
    for line in ("HXR", "SXR"):
        pvs = feature_list(line)
        assert len(pvs) == len(set(pvs)), f"{line}: duplicate PV in FEATURE_SETS"


def test_target_pv_per_line():
    """DERIVED from the beamline definitions: HXR reads the gas detector, SXR the GMD in mJ."""
    assert target_for("HXR") == "GDET:FEE1:241:ENRC"
    assert target_for("SXR") == "EM1K0:GMD:HPS:milliJoulesPerPulse"


def test_no_target_is_in_its_own_feature_list():
    """DERIVED. The target must not be offered as a candidate input on any line."""
    for line in ("HXR", "SXR"):
        assert target_for(line) not in feature_list(line)
