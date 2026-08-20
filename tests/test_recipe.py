"""Recipe resolution: layering precedence, env profiles, cell/stage metadata."""

from __future__ import annotations

import pytest

from xfel.core.config import list_recipes, load_recipe
from xfel.core.config.recipe import RecipeMeta, recipe_path


def test_lists_the_packaged_recipes():
    names = list_recipes()
    assert {"sase_hxr", "xleap_sxr", "static_sxr_v2"} <= set(names)


def test_dashes_and_underscores_both_resolve():
    meta_a, _ = load_recipe("sase-hxr")
    meta_b, _ = load_recipe("sase_hxr")
    assert meta_a.name == meta_b.name == "sase_hxr"


def test_meta_carries_cell_and_stages():
    meta, cfg = load_recipe("sase_hxr")
    assert isinstance(meta, RecipeMeta)
    assert meta.cell == "sase|HXR|NC"
    assert meta.all_cells == ("sase|HXR|NC",)
    assert "train" in meta.stages
    assert cfg.data.pickle_pattern == "hxr_archiver_*.pkl"


def test_multi_cell_recipe_exposes_cells():
    meta, _ = load_recipe("static_sxr_v2")
    assert meta.cells == ("sase|SXR|SC", "xleap|SXR|SC")
    assert meta.all_cells == ("sase|SXR|SC", "xleap|SXR|SC")


def test_env_profile_supplies_s3df_pickle_dir():
    _m, local = load_recipe("sase_hxr", env="local")
    _m2, s3df = load_recipe("sase_hxr", env="s3df")
    assert local.data.pickle_dir is None
    assert s3df.data.pickle_dir.endswith("dataset_updated")


def test_overrides_win_over_recipe_body():
    _m, cfg = load_recipe("sase_hxr", overrides=["training.epochs=3"])
    assert cfg.training.epochs == 3


def test_unknown_recipe_lists_known_ones():
    with pytest.raises(FileNotFoundError, match="known recipes"):
        load_recipe("does-not-exist")


def test_unknown_env_is_an_error_when_explicit():
    with pytest.raises(FileNotFoundError, match="env profile"):
        load_recipe("sase_hxr", env="nope")


def test_recipe_path_points_into_the_package():
    p = recipe_path("sase_hxr")
    assert p.name == "sase_hxr.yaml"
    assert p.parent.name == "recipes"
