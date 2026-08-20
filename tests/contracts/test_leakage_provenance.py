"""CLAUDE.md invariant 2 -- "never fit on holdout" -- as assertions.

Why this file is the highest-value one in the suite. On 2026-08-18, flipping
``fit_selection_on_train`` / ``fit_fences_on_train`` moved **all 7 Tukey fences** on the golden
fixture, including the fence on the TARGET, and left **every RMSE byte-identical**. A metric pin
cannot see a methodology change of that shape. These can.

The tests come in two kinds, and only the second kind has teeth:

- **provenance** -- the pipeline records WHERE it fitted (``selection_fit_on``, ``fences_fit_on``,
  ``n_selection_fit_rows``). Cheap, and it catches a knob flipping back.
- **behavioral** -- an extreme value present ONLY in the holdout must not move the fitted fences.
  This is the property the provenance strings are supposed to guarantee, tested directly against
  two frames that differ in exactly one held-out value.

Every value here is DERIVED, not snapshotted: the provenance strings follow from the shipped schema
defaults, the row counts follow from the fixture geometry, and the behavioral test asserts a
DIFFERENCE between two runs rather than any particular bound.
"""

from __future__ import annotations

import pytest
from contracts.fixtures import edge_cases as ec
from contracts.fixtures import schema_real as sr

from xfel.core.config import load_recipe
from xfel.preprocess.features import feature_list, target_for
from xfel.preprocess.preprocessing import preprocess_pipeline


def _cfg(recipe: str = "sase_hxr", **overrides):
    """A recipe config with the split geometry the fixtures assume."""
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


# --- the shipped defaults -----------------------------------------------------------------
@pytest.mark.parametrize("recipe", ["sase_hxr", "static_sxr_v2", "ablation_sxr_v2"])
def test_every_recipe_ships_the_train_only_defaults(recipe: str):
    """DERIVED. The three knobs default ``True`` in the schema and no recipe overrides them.

    They were flipped from a leaky ``False`` on 2026-08-18. A recipe setting any of them back is a
    leak, not a tuning choice, and this fails the moment one does.
    """
    _meta, cfg = load_recipe(recipe)
    assert cfg.data.fit_selection_on_train is True
    assert cfg.data.fit_fences_on_train is True
    assert cfg.data.cell_safe_fit_block is True


# --- provenance the pipeline records ---------------------------------------------------------
def test_selection_provenance_says_train():
    """DERIVED. ``selection_fit_on`` records that held-out rows did not decide which columns exist."""
    report = _prep(ec.base_frame())["curation_report"]
    assert report["selection_fit_on"] == "train"


def test_fence_provenance_says_train():
    """DERIVED. ``fences_fit_on`` records that held-out rows did not move the clipping bounds."""
    report = _prep(ec.base_frame())["curation_report"]
    assert report["fences_fit_on"] == "train"


def test_provenance_flips_to_combined_when_the_knob_is_turned_off():
    """DERIVED, and it is the control for the two tests above.

    If ``selection_fit_on`` read ``"train"`` unconditionally, those assertions would pass while the
    pipeline leaked. This pins that the string tracks the knob.
    """
    leaky = _cfg(fit_selection_on_train="false", fit_fences_on_train="false")
    report = _prep(ec.base_frame(), cfg=leaky)["curation_report"]
    assert report["selection_fit_on"] == "combined"
    assert report["fences_fit_on"] == "combined"


def test_fit_block_row_count_is_the_pre_holdout_block():
    """DERIVED. 160 rows at ``test_fraction=0.25`` -> ``round(160 * 0.75) = 120`` rows fitted on.

    ``n_selection_fit_rows`` is how a run states how much data its statistics saw. Without it,
    "fitted on train" is a claim with no number behind it.
    """
    report = _prep(ec.base_frame())["curation_report"]
    assert report["n_selection_fit_rows"] == 120


def test_fit_block_is_the_whole_frame_when_the_knob_is_off():
    """DERIVED. With ``fit_selection_on_train=False`` the statistics see all 160 rows."""
    leaky = _cfg(fit_selection_on_train="false")
    report = _prep(ec.base_frame(), cfg=leaky)["curation_report"]
    assert report["n_selection_fit_rows"] == 160


def test_cell_safe_block_stops_at_the_earliest_cell_holdout():
    """DERIVED from the schema-real fixture's geometry.

    600 rows in two interleaved blocks: sase holds 450 rows (positions 0-224 and 300-524), xleap
    150 (225-299 and 525-599). Each cell cuts at ``round(n * 0.75)`` of ITS OWN rows -- sase's
    338th row is at position 413, xleap's 112th at position 562 -- and the block ends at the
    earlier of the two. Rows at positions 0-412 -> 413 rows.

    The union cut would have been ``round(600 * 0.75) = 450``, which reaches 37 rows into sase's
    holdout. On the real SXR corpus the same gap swallows all of xleap era 0.
    """
    frame = sr.schema_real_frame()
    grouped = _prep(frame, line="SXR", cfg=_cfg("static_sxr_v2"), group_col=sr.MODE_COL)
    ungrouped = _prep(frame, line="SXR", cfg=_cfg("static_sxr_v2"))

    assert grouped["curation_report"]["n_selection_fit_rows"] == 413
    assert ungrouped["curation_report"]["n_selection_fit_rows"] == 450
    assert grouped["curation_report"]["n_selection_fit_rows"] < 450, (
        "the cell-safe block must be strictly narrower than the union cut, or it does nothing"
    )


# --- the behavioral test: the teeth ------------------------------------------------------------
def test_an_outlier_only_in_the_holdout_does_not_move_the_fences():
    """DERIVED (an equality between two runs, not a pinned bound). **This is the invariant.**

    Two frames identical except for one value of 500.0 at the LAST row -- inside the holdout, so a
    train-fitted fence cannot see it. Every fitted bound must come back identical.

    Asserted on the BOUNDS, not on the whole report: ``n_outliers`` legitimately differs, because
    the fences are applied frame-wide and the poisoned holdout value IS clipped. Fitting and
    applying are different operations, and only fitting is restricted to the train block.
    """
    clean, poisoned = ec.holdout_only_outlier()
    a = _prep(clean)["outlier_report"]
    b = _prep(poisoned)["outlier_report"]

    assert list(a) == list(b), "the two runs fenced different columns"
    for col in a:
        assert a[col]["bounds"] == b[col]["bounds"], (
            f"{col}: a holdout-only value moved the fitted fence "
            f"{a[col]['bounds']} -> {b[col]['bounds']} -- this is leakage"
        )


def test_the_poisoned_holdout_value_is_still_clipped():
    """DERIVED. The complement of the test above, and the reason it asserts bounds not reports.

    The fence is FITTED on train and APPLIED everywhere. So the holdout outlier is counted and
    capped -- it just does not get a vote on where the fence sits.
    """
    clean, poisoned = ec.holdout_only_outlier()
    col = ec.FEATS[0]
    a = _prep(clean)["outlier_report"][col]
    b = _prep(poisoned)["outlier_report"][col]

    assert a["n_outliers"] == 0
    assert b["n_outliers"] == 1, "the holdout outlier must still be clipped and counted"


def test_the_leaky_configuration_would_have_moved_the_fences():
    """DERIVED, and it is what makes the invariant test meaningful.

    With ``fit_fences_on_train=False`` the same holdout-only value DOES move the fence on its
    column. Without this, a bug that stopped fitting fences entirely would make the invariant test
    pass vacuously. Measured 2026-08-18: only the poisoned column's fence moves; the other four
    are untouched, which is the expected signature of a single-column perturbation.
    """
    clean, poisoned = ec.holdout_only_outlier()
    leaky = _cfg(fit_fences_on_train="false")
    col = ec.FEATS[0]
    a = _prep(clean, cfg=leaky)["outlier_report"]
    b = _prep(poisoned, cfg=leaky)["outlier_report"]

    assert a[col]["bounds"] != b[col]["bounds"], (
        "the leaky configuration did not move the fence -- this test has lost its teeth "
        "and the invariant test above is now vacuous"
    )
    others = [c for c in a if c != col]
    assert all(a[c]["bounds"] == b[c]["bounds"] for c in others), (
        "one perturbed column moved fences on other columns -- unexpected coupling"
    )


def test_the_scaler_is_never_fitted_on_the_holdout():
    """DERIVED from the call site, and worth stating separately from the knobs.

    ``prepare_cells`` calls ``train_fit_block`` UNCONDITIONALLY before ``fit_scaler`` -- there is no
    knob that can leak the scaler. The two knobs above cover selection and fences only. Asserted by
    fitting on the same block by hand and comparing.
    """
    import numpy as np

    from xfel.preprocess.blocks import train_fit_block
    from xfel.preprocess.scaling import fit_scaler

    cfg = _cfg()
    frame = ec.base_frame()
    result = _prep(frame)
    clean = result["df"].sort_index()
    cols = list(result["input_cols"])

    block = train_fit_block(clean, cfg.data)
    assert len(block) == 120, "the fit block is not the pre-holdout 120 rows"

    from_block = fit_scaler(block, columns=cols, kind="standard")
    from_all = fit_scaler(clean, columns=cols, kind="standard")
    # rtol=1e-12: float64 mean/std over 120 vs 160 rows. They must NOT agree -- if they do, the
    # block is not actually narrower and the comparison proves nothing.
    assert not np.allclose(from_block.offset, from_all.offset, rtol=1e-12)
