"""Repair and removal are different operations and must be counted separately.

The most misreadable behavior in this pipeline. Preprocessing **clips and caps**; it does not drop.
The only thing that removes a row is ``dataset_filter`` (plus ``apply_exclusion_windows``), and the
delivery gate -- which drops by RELABELLING upstream, in a different stage entirely.

Reading a capped row as a dropped row, or the reverse, changes what a number means:

- a **capped** target row is still scored, against a value that is partly synthetic. On the real
  corpus ``target_validity_cap = 0.859267`` mJ pins 24.15% of the sase holdout and 8.88% of xleap
  (0% in era 0), and a level-tracking baseline earns exact-zero error on such a row.
- a **dropped** row is not scored at all, so it changes n and the population the claim covers.

Each test names which of the two it is asserting.
"""

from __future__ import annotations

from contracts.fixtures import edge_cases as ec
from contracts.fixtures import schema_real as sr

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.preprocess.datasets import select_cell_rows
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.label.fuse import add_delivery_flag
from xfel.preprocess.preprocessing import preprocess_pipeline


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


# --- REPAIR: the Tukey clip -------------------------------------------------------------------
def test_a_value_beyond_the_fence_is_clipped_and_the_row_is_kept():
    """REPAIR. DERIVED. The out-of-fence value is pulled to the fence; the row count is unchanged.

    Clipped rather than dropped on purpose: dropping would tear a hole in the DatetimeIndex that
    the leakage-safe split cuts on.
    """
    frame = ec.value_beyond_fence()
    col = ec.FEATS[0]
    result = _prep(frame)

    assert len(result["df"]) == len(frame) == 160, "the Tukey clip must not remove a row"
    upper = result["outlier_report"][col]["bounds"][1]
    assert frame[col].iloc[0] == 50.0
    assert result["df"][col].iloc[0] == upper


def test_the_clip_is_counted_on_exactly_the_perturbed_column():
    """REPAIR. DERIVED. One value was moved, so exactly one clip is reported, on that column."""
    result = _prep(ec.value_beyond_fence())
    counts = {c: r["n_outliers"] for c, r in result["outlier_report"].items()}
    assert counts.pop(ec.FEATS[0]) == 1
    assert set(counts.values()) == {0}


def test_a_column_below_min_samples_gets_no_fence_at_all():
    """REPAIR. DERIVED, and it is a silent no-op worth pinning.

    ``clip_outliers_iqr`` skips a column with fewer than 100 finite values in the FIT frame. Under
    ``fit_fences_on_train=True`` the fit frame is the train block, so a 120-row frame (block of 90)
    produces an EMPTY report -- no fences, nothing clipped, no error. Measured 2026-08-18; it is why
    the edge-case fixtures are 160 rows.

    "No entry in the report" therefore means "not fenced", never "fenced and found nothing".
    """
    small = ec.base_frame(n_rows=120)
    assert _prep(small)["outlier_report"] == {}

    large = ec.base_frame(n_rows=160)
    assert _prep(large)["outlier_report"] != {}


# --- REPAIR: the validity cap -----------------------------------------------------------------
def test_a_target_above_the_validity_cap_is_capped_not_dropped():
    """REPAIR. DERIVED -- the expected count is computed from the frame, not pinned as a literal.

    The cap is a CONSTANT, never derived from the data: a data-derived fence is computed on a block
    that excludes the post-shutdown regime and therefore censors exactly the rows under test.
    """
    frame, cap, n_over = ec.target_above_cap()
    expected = int((frame[ec.TARGET] > cap).sum())
    result = _prep(frame, cfg=_cfg(target_validity_cap=cap))
    report = result["validity_cap_report"][ec.TARGET]

    assert report["n_capped"] == expected == n_over
    assert report["n_finite"] == len(frame)
    assert len(result["df"]) == len(frame), "the validity cap must repair, never remove"
    assert result["df"][ec.TARGET].max() <= cap


def test_the_cap_report_states_the_affected_fraction():
    """REPAIR. DERIVED. ``frac_capped`` is a POPULATION statement, so a table downstream can say
    what was censored instead of silently absorbing it."""
    frame, cap, n_over = ec.target_above_cap()
    report = _prep(frame, cfg=_cfg(target_validity_cap=cap))["validity_cap_report"][ec.TARGET]
    assert report["frac_capped"] == n_over / len(frame)
    assert report["cap"] == cap


def test_no_cap_report_means_the_cap_did_not_run():
    """REPAIR. DERIVED. An empty report distinguishes "not applied" from "applied and found
    nothing"; the two would otherwise be indistinguishable in a dump."""
    frame, cap, _n = ec.target_above_cap()
    assert _cfg().data.target_validity_cap is None
    assert _prep(frame)["validity_cap_report"] == {}

    high = _prep(frame, cfg=_cfg(target_validity_cap=1e6))["validity_cap_report"]
    assert high[ec.TARGET]["n_capped"] == 0, "applied-and-found-nothing must still report"


# --- REMOVAL: the delivery gate ---------------------------------------------------------------
def test_a_target_below_the_delivery_floor_is_dropped_not_capped():
    """REMOVAL. DERIVED, and the mechanism matters as much as the count.

    The drop happens in LABELING, not preprocessing: ``add_delivery_flag`` sets ``delivered=False``,
    the gate relabels those rows ``not_delivering``, and ``select_cell_rows`` leaves them out of the
    cell. Preprocessing never sees them, so they appear in no repair report -- which is exactly why
    a reader who conflates the two stages will misattribute the missing rows.
    """
    frame, floor, n_under = ec.target_below_floor()
    flagged = add_delivery_flag(frame, target=ec.TARGET, floor=floor)

    assert int((~flagged["delivered"]).sum()) == n_under
    assert (flagged.loc[~flagged["delivered"], ec.TARGET] <= floor).all()

    # The gate's own step, spelled out: relabel, then select.
    gated = flagged.copy()
    gated.loc[~gated["delivered"], ec.MODE_COL] = "not_delivering"
    kept = select_cell_rows(gated, Cell("sase", "HXR", "NC"), ec.MODE_COL)
    assert len(kept) == len(frame) - n_under


def test_preprocessing_alone_removes_no_row():
    """REMOVAL. DERIVED. The recipes declare no ``filter_bounds`` and no ``exclusion_windows``, so
    the only two removal mechanisms are inert and rows in must equal rows out.

    A drop appearing here is a NEW censoring mechanism, not a tuning change.
    """
    for frame in (ec.base_frame(), ec.value_beyond_fence(), ec.constant_column()):
        result = _prep(frame)
        assert len(result["df"]) == len(frame)
        assert result["df"].index.equals(frame.index)


def test_removal_and_repair_are_reported_in_different_places():
    """DERIVED, and it is the whole point of this file.

    A row count answers removal. ``outlier_report`` and ``validity_cap_report`` answer repair.
    Neither can be read off the other, and a run that reports only one of them is unreadable.
    """
    frame, cap, n_over = ec.target_above_cap()
    result = _prep(frame, cfg=_cfg(target_validity_cap=cap))

    assert len(frame) - len(result["df"]) == 0, "nothing was removed"
    assert sum(r["n_outliers"] for r in result["outlier_report"].values()) > 0, (
        "the fixture must actually repair something, or this proves nothing"
    )
    assert result["validity_cap_report"][ec.TARGET]["n_capped"] == n_over


def test_repair_counts_are_per_mechanism_and_must_not_be_summed():
    """DERIVED, and it was a surprise. ⚠ **Repair counts double-count rows.**

    The two repair mechanisms run in sequence on the same column. On this fixture 10 target rows
    are set to 3.5. The Tukey fence (fitted on the train block, upper ~1.9) clips all 10 -> 10
    ``n_outliers``. The validity cap at 1.5 then clips the SAME 10 rows again -> 10 ``n_capped``.
    Summing gives 20 "repairs" on 10 rows.

    So a repair count is per (column, mechanism), never per row, and "12.5% of rows were repaired"
    cannot be computed by adding the two reports. Measured 2026-08-18; the first draft of this test
    asserted the sum equalled the row count and was wrong.
    """
    frame, cap, n_over = ec.target_above_cap()
    result = _prep(frame, cfg=_cfg(target_validity_cap=cap))

    n_fenced = result["outlier_report"][ec.TARGET]["n_outliers"]
    n_capped = result["validity_cap_report"][ec.TARGET]["n_capped"]

    assert n_fenced == n_over
    assert n_capped == n_over
    assert n_fenced + n_capped == 2 * n_over, (
        "both mechanisms fire on the same rows; the sum is not a row count"
    )
    # The affected ROWS, computed the only correct way: against the original values.
    n_rows_touched = int((frame[ec.TARGET] > cap).sum())
    assert n_rows_touched == n_over


def test_the_real_schema_frame_is_repaired_never_removed():
    """DERIVED at realistic width. 600 rows in, 600 out, across 276 fenced columns."""
    frame = sr.schema_real_frame()
    result = _prep(frame, line="SXR", cfg=_cfg("static_sxr_v2"), group_col=sr.MODE_COL)

    assert len(result["df"]) == len(frame) == 600
    # 275 surviving inputs + the target; clip_targets is on, so the target is fenced too.
    assert len(result["outlier_report"]) == 276
    assert set(result["outlier_report"]) == {*result["input_cols"], target_for("SXR")}
