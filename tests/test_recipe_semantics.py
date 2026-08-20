"""Recipe-semantic tests (audit §4.1): pin the DECISION, not the number it produced.

L1 -- ``use_taper`` silently absent from ``continual_sxr_v2.yaml`` (the pre-static-conversion
deliverable), so the K-taper detector never ran on the v2 corpus -- survived 373 numeric tests and
a byte-identical golden, because nothing asserted that the configuration a deliverable RESOLVES to
still expresses the decisions recorded in ``.claude/docs/decisions.md``. A golden that pins an RMSE
cannot see a label-definition change; it would happily re-pin the new number. This file is that
missing category.

``decisions.md`` is local (gitignored), so each expected value is copied here with its decision
date; the file is the provenance, this is the enforcement.

Where a recorded decision is currently UNSATISFIED by the resolved recipe, the test is a STRICT
xfail -- never a passing test of the wrong value, and never a recipe edit (the populations these
flags carve are experiments, not corrections). When the recipe is brought in line, the xfail
XPASSes loudly and the marker comes off consciously.

2026-08-18 static conversion: the continual-learning subtree (``continual_sxr_v2`` and its
taper-relabel sibling ``continual_sxr_v2_taper``) was removed. ``static_sxr_v2`` is now the
deliverable that shares the data block with ``ablation_sxr_v2``; the L1 use_taper gap and the
S3a/subsample-step traps are unchanged by that removal, so those invariants still apply to the new
deliverable pair.
"""

from __future__ import annotations

import pytest

from xfel.core.config import load_recipe

# The two deliverable recipes share one data block by design ("the data block MIRRORS
# ablation_sxr_v2.yaml exactly"); divergence silently breaks cross-diagnostic comparability.
DELIVERABLE_RECIPES = ("static_sxr_v2", "ablation_sxr_v2")


@pytest.fixture(scope="module", params=DELIVERABLE_RECIPES)
def deliverable(request):
    meta, cfg = load_recipe(request.param)
    return request.param, meta, cfg


def test_delivery_floor_is_the_registered_0p05(deliverable):
    # decisions.md 2026-08-03 (substrate correction, FINAL deviation): floor 0.05 mJ is the
    # registered deliverable corpus; the floor-0 excursion was reverted pre-results.
    _name, _meta, cfg = deliverable
    assert cfg.data.delivery_floor == 0.05


def test_machine_tag_is_pinned_to_the_corpus_identity(deliverable):
    # decisions.md A4 fix (calendar-coverage bug): the calendar supplies MODE only; the machine
    # tag is pinned to the corpus identity so the unreliable NC/SC prefix cannot veto rows.
    # NOTE audit L2/H1: the pin's JUSTIFICATION is under review (2026 SXR is probably the Cu
    # linac), but changing it awaits a human answer -- this pins the decision as recorded.
    _name, _meta, cfg = deliverable
    assert cfg.data.pin_machine is True


def test_v2_recipes_are_isolated_to_the_v2_corpus(deliverable):
    # Standing decision: never repoint the v1 recipe or blend v1 per-shot with v2 1 Hz pickles.
    # The sxr_1hz/ prefix is what makes blending structurally impossible.
    _name, _meta, cfg = deliverable
    assert cfg.data.pickle_pattern == "sxr_1hz/sxr_1hz_*.pkl"


@pytest.mark.xfail(
    strict=True,
    reason="audit §3.1 H2 (finding L1): the gated-XLEAP decision (decisions.md 2026-07-21, "
    "'xleap <=> scheduled AND taper-confirmed delivery') is unsatisfied -- use_taper was lost in "
    "the 2026-07-27 revert and never reinstated, so v2 xleap has zero beam confirmation. "
    "Reinstating it changes the cell population (a NEW experiment) and is gated on the human "
    "decision H2; do not silence this by editing the recipe. Unchanged by the 2026-08-18 static "
    "conversion -- static_sxr_v2 inherits the same unresolved gap.",
)
def test_use_taper_expresses_the_gated_xleap_decision(deliverable):
    _name, _meta, cfg = deliverable
    assert cfg.data.use_taper is True


@pytest.mark.xfail(
    strict=True,
    reason="audit finding S3a (the D-10 unit trap): the deliverable is the GAMMA head "
    "(decisions.md 2026-07-31 design review; the registered grid ran model.distribution=gamma), "
    "but the recipe leaves distribution unset and relies on each sbatch passing --set "
    "model.distribution=gamma. The D-10 probe forgot it and fit a min-max target on the wrong "
    "scale; the D-4/D-9 ablations still have. The decision belongs in the recipe.",
)
def test_distribution_is_gamma_in_the_recipe_itself(deliverable):
    _name, _meta, cfg = deliverable
    assert cfg.model.distribution == "gamma"


@pytest.mark.xfail(
    strict=True,
    reason="registered substrate is sub=5 (preregistration; every deliverable sbatch passes "
    "--set data.subsample_step=5), but the recipe resolves to 1 -- a probe run without the "
    "override silently streams a 5x different corpus. Same trap class as S3a.",
)
def test_subsample_step_matches_the_registered_substrate(deliverable):
    _name, _meta, cfg = deliverable
    assert cfg.data.subsample_step == 5
