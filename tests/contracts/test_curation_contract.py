"""Which columns become features -- and in what ORDER.

``input_cols`` is the model's input array. Its length is ``input_dim`` and its order indexes every
learned weight, so a silent reordering permutes the model without changing a single metric on a
retrain. Membership is asserted as an ORDERED LIST throughout; nothing here compares sets.

Two drop rules, and they mean different things:

- ``constant``      -- full range (P99-P1) below 1e-6. The column carries no information anywhere.
- ``relative_iqr``  -- (P75-P25)/(P99-P1) below 0.01. The column has a WIDE range and sits still
                       inside each operating configuration. That is machine STATE, not an absent
                       signal, and it is the class the retention knobs exist to rescue.

Collapsing the two would make ``retain_configuration_features`` unimplementable, which is why
``detect_low_variability_pvs`` reports machine-readable ``kinds`` rather than only reason strings.
"""

from __future__ import annotations

import pytest
from contracts.fixtures import edge_cases as ec
from contracts.fixtures import schema_real as sr

from xfel.core.config import load_recipe
from xfel.preprocess.curate import detect_low_variability_pvs
from xfel.preprocess.features import feature_list, target_for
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


# --- the two drop rules, told apart -------------------------------------------------------
def test_a_constant_column_is_dropped_as_constant():
    """DERIVED. An exactly-constant column has range 0.0, below the 1e-6 absolute threshold."""
    result = _prep(ec.constant_column())
    report = result["curation_report"]
    assert report["dropped_low_variability"] == [ec.FEATS[0]]
    assert report["drop_reasons"][ec.FEATS[0]].startswith("constant")


def test_a_two_level_column_is_dropped_as_low_variability_not_as_constant():
    """DERIVED. Range is ~100 -- nowhere near constant -- but P25 and P75 both sit on the dominant
    level, so IQR/range is ~1e-5 and the relative rule fires.

    The two rules must stay distinguishable: ``retain_configuration_features`` rescues exactly this
    kind and not the other, so a reason string that said ``constant`` here would make the retention
    knob rescue the wrong columns.
    """
    result = _prep(ec.near_constant_column())
    report = result["curation_report"]
    assert report["dropped_low_variability"] == [ec.FEATS[0]]
    assert report["drop_reasons"][ec.FEATS[0]].startswith("low-variability")


def test_the_detector_reports_machine_readable_kinds():
    """DERIVED. ``kinds`` is what a caller keys on; the reason string is for humans.

    Asserted directly on the detector so the contract does not depend on string parsing anywhere.
    """
    frame = ec.constant_column()
    frame[ec.FEATS[1]] = ec.near_constant_column()[ec.FEATS[0]]
    detected = detect_low_variability_pvs(frame, list(ec.FEATS))
    assert detected["kinds"][ec.FEATS[0]] == "constant"
    assert detected["kinds"][ec.FEATS[1]] == "relative_iqr"


def test_a_balanced_two_level_column_is_NOT_low_variability():
    """DERIVED, and it is the boundary that makes the rule readable.

    With the two levels at 50/50, P25 sits on one and P75 on the other, so IQR equals the range and
    the ratio is 1.0. The rule is about a column that is STILL most of the time, not about a column
    with only two values. Measured 2026-08-18 -- an earlier version of the fixture was balanced and
    silently tested nothing.
    """
    result = _prep(ec.near_constant_column(high_fraction=0.5))
    assert result["curation_report"]["dropped_low_variability"] == []


# --- retention ------------------------------------------------------------------------------
def test_retention_rescues_the_relative_iqr_kind_only():
    """DERIVED. ``retain_configuration_features=True`` keeps machine state; a genuinely constant
    column still drops, because a constant column carries no configuration information either."""
    frame = ec.constant_column()
    frame[ec.FEATS[1]] = ec.near_constant_column()[ec.FEATS[0]]
    report = _prep(frame, cfg=_cfg(retain_configuration_features="true"))["curation_report"]

    assert report["retained_low_variability"] == [ec.FEATS[1]]
    assert report["dropped_low_variability"] == [ec.FEATS[0]]


def test_a_retained_column_is_exempt_from_the_tukey_clip_too():
    """DERIVED, and this is the trap the code comments at length about.

    A retained configuration column is piecewise-constant, so its IQR is ~0 and the fence
    ``[Q25 - 3*IQR, Q75 + 3*IQR]`` collapses onto the modal value -- clipping every row from the
    OTHER configuration back onto the dominant one. The column would survive curation, reach the
    model, and carry no configuration information at all. "Kept but flattened" is never the intended
    meaning, so retention exempts from the clip as well as from the drop.
    """
    frame = ec.near_constant_column()
    result = _prep(frame, cfg=_cfg(retain_configuration_features="true"))

    assert result["curation_report"]["clip_exempt"] == [ec.FEATS[0]]
    assert ec.FEATS[0] not in result["outlier_report"], (
        "a retained configuration column was fenced -- the fence would flatten it back onto "
        "one machine configuration"
    )


def test_exemption_cannot_create_a_column_that_is_not_there():
    """DERIVED. ``curation_exempt`` retains, it never invents: a name that is not in the frame
    cannot be rescued into the feature vector."""
    result = _prep(ec.base_frame(), cfg=_cfg(curation_exempt='["NOT:A:REAL:PV"]'))
    assert "NOT:A:REAL:PV" not in result["input_cols"]


# --- order and width ------------------------------------------------------------------------
def test_input_columns_keep_candidate_order():
    """DERIVED. ``select_features`` filters the candidate list in place, so surviving columns keep
    their positions relative to each other. ORDER is the contract, not membership."""
    result = _prep(ec.base_frame())
    expected = [pv for pv in feature_list("HXR") if pv in set(ec.FEATS)]
    assert list(result["input_cols"]) == expected


def test_a_retained_column_keeps_its_original_position():
    """DERIVED. A rescued column is retained, not appended, so the feature vector stays a
    permutation-stable superset of the historical one. Appending would shift every later index."""
    frame = ec.near_constant_column(column=ec.FEATS[1])
    result = _prep(frame, cfg=_cfg(retain_configuration_features="true"))
    assert list(result["input_cols"]) == list(ec.FEATS)


def test_input_dim_on_the_real_schema():
    """DERIVED. 280 SXR candidates, all present; 3 exactly-constant and 2 piecewise columns are
    dropped, leaving 275. Both counts are properties of the fixture, stated in its docstring.

    This is the realistic-WIDTH case -- curation over 280 candidates, not 6 -- so ``input_dim`` is
    exercised at the shape the pipeline actually runs at.
    """
    frame = sr.schema_real_frame()
    result = _prep(frame, line="SXR", cfg=_cfg("static_sxr_v2"), group_col=sr.MODE_COL)
    report = result["curation_report"]

    assert report["n_candidates"] == 280
    assert report["n_available"] == 280
    assert report["n_selected"] == 275
    assert len(result["input_cols"]) == 275
    assert sorted(report["dropped_low_variability"]) == sorted(
        [*sr.CONSTANT_PVS, *sr.PIECEWISE_PVS]
    )


def test_the_real_schema_column_order_is_the_feature_list_order():
    """DERIVED. With 275 of 280 surviving, order is checked against the candidate list rather than
    a literal -- a hardcoded 275-name list would be a snapshot pretending to be a contract."""
    frame = sr.schema_real_frame()
    result = _prep(frame, line="SXR", cfg=_cfg("static_sxr_v2"), group_col=sr.MODE_COL)
    dropped = set(result["curation_report"]["dropped_low_variability"])
    expected = [pv for pv in feature_list("SXR") if pv not in dropped]
    assert list(result["input_cols"]) == expected


def test_the_target_is_excluded_from_the_inputs():
    """DERIVED, structurally. ``select_features`` removes ``output_cols``; reintroducing the target
    would feed the label straight into the feature vector."""
    result = _prep(ec.base_frame())
    assert ec.TARGET not in result["input_cols"]
    assert result["output_cols"] == [ec.TARGET]


def test_a_missing_target_is_fatal():
    """DERIVED. The target's absence is not a curation decision -- there is nothing to train on."""
    frame = ec.base_frame().drop(columns=[ec.TARGET])
    with pytest.raises(ValueError, match="Output columns not found"):
        _prep(frame)


def test_retention_policy_is_recorded_even_when_nothing_is_retained():
    """DERIVED. "No column was rescued" is itself the statement that this run used the historical
    feature set, and a reader should not have to infer it from an absence."""
    report = _prep(ec.base_frame())["curation_report"]
    assert report["retention_policy"] == {
        "retain_configuration_features": False,
        "curation_exempt": [],
        "extra_exempt": [],
    }
