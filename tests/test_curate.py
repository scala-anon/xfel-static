"""Tests for the curation stage: transforms, features, split, pickle source, glue.

All fixtures are synthetic pandas frames -- no real data files, no cluster, no
``meme``. The archiver path is only asserted to raise clearly when ``meme`` is
absent (which it is off-site).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xfel.core.cell import Cell
from xfel.ingest import archiver
from xfel.core.config.schema import DataConfig, FilterBounds
from xfel.preprocess.datasets import build_cell_dataset
from xfel.preprocess.features import FEATURE_SETS, TARGET, feature_list
from xfel.preprocess.preprocessing import (
    apply_scaler,
    clip_outliers_iqr,
    dataset_filter,
    detect_low_variability_pvs,
    fit_scaler,
    invert_scaler,
)


def test_dataset_filter_drops_out_of_bounds_rows():
    df = pd.DataFrame({"g": [-1.0, 0.5, 1.0, 5.0]})
    bounds = [FilterBounds(column="g", min_val=0.0, max_val=2.0)]
    out = dataset_filter(df, bounds)
    assert list(out["g"]) == [0.5, 1.0]  # open interval drops -1 and 5


def test_dataset_filter_skips_missing_column():
    df = pd.DataFrame({"g": [1.0, 2.0]})
    out = dataset_filter(df, [FilterBounds(column="absent", min_val=0.0)])
    assert len(out) == 2  # unknown column ignored, no rows dropped


def test_clip_outliers_iqr_clips_extremes():
    values = list(np.linspace(0.0, 1.0, 200)) + [1000.0, -1000.0]
    df = pd.DataFrame({"g": values})
    cleaned, report = clip_outliers_iqr(df, ["g"], iqr_multiplier=3.0, min_samples=10)
    assert cleaned["g"].max() < 1000.0
    assert cleaned["g"].min() > -1000.0
    assert report["g"]["n_outliers"] == 2


def test_clip_outliers_iqr_fences_fit_on_fit_df_only():
    # U2: with fit_df, the fences come from the fit frame alone -- the clipped frame's own
    # (possibly garbage) tail cannot move them.
    fit = pd.DataFrame({"g": np.linspace(0.0, 1.0, 200)})
    full = pd.DataFrame({"g": list(np.linspace(0.0, 1.0, 200)) + [1e6] * 50})
    cleaned, report = clip_outliers_iqr(full, ["g"], iqr_multiplier=3.0, min_samples=10, fit_df=fit)
    lower, upper = report["g"]["bounds"]
    expected_iqr = 0.75 - 0.25
    assert upper == pytest.approx(0.75 + 3.0 * expected_iqr)
    assert lower == pytest.approx(0.25 - 3.0 * expected_iqr)
    assert cleaned["g"].max() == pytest.approx(upper)  # the 1e6 tail is clipped to the fit fence
    assert report["g"]["n_outliers"] == 50


def test_detect_low_variability_flags_constant_column():
    df = pd.DataFrame({"const": [1.0] * 50, "varies": np.linspace(0, 100, 50)})
    result = detect_low_variability_pvs(df, ["const", "varies"])
    assert "const" in result["low_variability"]
    assert "varies" not in result["low_variability"]


def test_minmax_scaler_maps_train_range_into_unit_interval():
    train = pd.DataFrame({"a": np.linspace(2.0, 10.0, 100), "b": np.linspace(-5.0, 5.0, 100)})
    scaler = fit_scaler(train, ["a", "b"], kind="minmax")
    scaled = apply_scaler(train, scaler)
    assert scaled["a"].min() == 0.0 and scaled["a"].max() == 1.0
    assert scaled["b"].min() == 0.0 and scaled["b"].max() == 1.0


def test_scaler_round_trip_recovers_raw_values():
    train = pd.DataFrame({"a": np.linspace(2.0, 10.0, 50), "b": np.linspace(-5.0, 5.0, 50)})
    scaler = fit_scaler(train, ["a", "b"], kind="standard")
    recovered = invert_scaler(apply_scaler(train, scaler), scaler)
    assert np.allclose(recovered[["a", "b"]].to_numpy(), train[["a", "b"]].to_numpy())


def test_standard_scaler_standardizes_train():
    train = pd.DataFrame({"a": np.linspace(2.0, 10.0, 200)})
    scaled = apply_scaler(train, fit_scaler(train, ["a"], kind="standard"))
    assert abs(scaled["a"].mean()) < 1e-9
    assert abs(scaled["a"].std(ddof=0) - 1.0) < 1e-9


# --- feature-set data --------------------------------------------------------
def test_feature_list_matches_hxr_set_and_excludes_target():
    hxr = feature_list("HXR")
    assert hxr == FEATURE_SETS["HXR"]
    assert TARGET not in hxr


# --- archiver source ---------------------------------------------------------
def test_get_data_rejects_unknown_source():
    cfg = DataConfig(source="pickle")
    cfg.source = "bogus"  # bypass the Literal validator to hit the dispatch guard
    with pytest.raises(ValueError, match="Unknown data source"):
        archiver.get_data(cfg)


def test_pickle_source_requires_a_dir():
    cfg = DataConfig(source="pickle", pickle_dir=None)
    with pytest.raises(ValueError, match="pickle_dir"):
        archiver.get_data(cfg)


def test_pickle_source_concats_monthly_files(tmp_path):
    idx1 = pd.date_range("2024-01-01", periods=5, freq="1min", tz="US/Pacific")
    idx2 = pd.date_range("2024-02-01", periods=5, freq="1min", tz="US/Pacific")
    pd.DataFrame({"g": range(5)}, index=idx1).to_pickle(tmp_path / "hxr_archiver_2024-01.pkl")
    pd.DataFrame({"g": range(5)}, index=idx2).to_pickle(tmp_path / "hxr_archiver_2024-02.pkl")
    cfg = DataConfig(source="pickle", pickle_dir=str(tmp_path), pickle_pattern="hxr_archiver_*.pkl")
    out = archiver.get_data(cfg)
    assert len(out) == 10
    assert out.index.is_monotonic_increasing or out.index.min() == idx1[0]


def test_pickle_source_subsamples_per_file(tmp_path):
    # 10 rows/file, subsample_step=5 -> 2 rows/file kept (strided before concat).
    for month in ("2024-01", "2024-02"):
        idx = pd.date_range(f"{month}-01", periods=10, freq="1min", tz="US/Pacific")
        pd.DataFrame({"g": range(10)}, index=idx).to_pickle(tmp_path / f"hxr_archiver_{month}.pkl")
    cfg = DataConfig(
        source="pickle",
        pickle_dir=str(tmp_path),
        pickle_pattern="hxr_archiver_*.pkl",
        subsample_step=5,
    )
    out = archiver.get_data(cfg)
    assert len(out) == 4  # 2 files x (10 // 5) rows


def test_pickle_source_rejects_duplicate_timestamps(tmp_path):
    # I1 guard: overlapping monthly files would silently duplicate rows (double-weighted scaler,
    # identical rows on both sides of the split). The load must fail loudly, naming the offenders.
    idx1 = pd.date_range("2024-01-01", periods=5, freq="1min", tz="US/Pacific")
    overlap = idx1[-2:].append(pd.date_range("2024-02-01", periods=3, freq="1min", tz="US/Pacific"))
    pd.DataFrame({"g": range(5)}, index=idx1).to_pickle(tmp_path / "hxr_archiver_2024-01.pkl")
    pd.DataFrame({"g": range(5)}, index=overlap).to_pickle(tmp_path / "hxr_archiver_2024-02.pkl")
    cfg = DataConfig(source="pickle", pickle_dir=str(tmp_path), pickle_pattern="hxr_archiver_*.pkl")
    with pytest.raises(ValueError, match=r"duplicate timestamp.*2024-01-01 00:03"):
        archiver.load_pickle_data(cfg)


def test_pickle_cache_with_duplicate_timestamps_is_rejected(tmp_path):
    # A consolidated cache written before the I1 guard existed could carry duplicates; reading it
    # must fail the same way instead of resurrecting them silently.
    idx = pd.date_range("2024-01-01", periods=4, freq="1min", tz="US/Pacific")
    stale = pd.DataFrame({"g": range(8)}, index=idx.append(idx))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cfg = DataConfig(
        source="pickle",
        pickle_dir=str(tmp_path),
        pickle_pattern="hxr_archiver_*.pkl",
        save_pickle=True,
        pickle_output_dir=str(cache_dir),
    )
    from xfel.ingest.archiver import _cache_paths

    cache, _parts = _cache_paths(cfg)
    stale.to_pickle(cache)
    with pytest.raises(ValueError, match="duplicate timestamp"):
        archiver.load_pickle_data(cfg)


def test_pickle_cache_is_written_then_reused(tmp_path):
    idx = pd.date_range("2024-01-01", periods=10, freq="1min", tz="US/Pacific")
    pd.DataFrame({"g": range(10)}, index=idx).to_pickle(tmp_path / "hxr_archiver_2024-01.pkl")
    cache_dir = tmp_path / "cache"
    cfg = DataConfig(
        source="pickle",
        pickle_dir=str(tmp_path),
        pickle_pattern="hxr_archiver_*.pkl",
        subsample_step=2,
        save_pickle=True,
        pickle_output_dir=str(cache_dir),
    )
    first = archiver.load_pickle_data(cfg)
    caches = list(cache_dir.glob("cache_*_sub2.pkl"))
    assert len(caches) == 1  # consolidated cache written on the first build

    # Delete the source; a second load must come from the cache alone.
    (tmp_path / "hxr_archiver_2024-01.pkl").unlink()
    second = archiver.load_pickle_data(cfg)
    assert second.equals(first)


def test_pickle_cache_resumes_from_per_file_parts(tmp_path):
    for month in ("2024-01", "2024-02"):
        idx = pd.date_range(f"{month}-01", periods=10, freq="1min", tz="US/Pacific")
        pd.DataFrame({"g": range(10)}, index=idx).to_pickle(tmp_path / f"hxr_archiver_{month}.pkl")
    cache_dir = tmp_path / "cache"
    cfg = DataConfig(
        source="pickle",
        pickle_dir=str(tmp_path),
        pickle_pattern="hxr_archiver_*.pkl",
        subsample_step=2,
        save_pickle=True,
        pickle_output_dir=str(cache_dir),
    )
    first = archiver.load_pickle_data(cfg)
    assert len(list(cache_dir.glob("parts_*/*.pkl"))) == 2  # one durable part per month

    # Drop the consolidated cache, then CHANGE a source file. A rerun must read the
    # already-written part (not re-read the source) -> the result matches the original,
    # proving a preempted build resumes from processed months instead of redoing them.
    next(cache_dir.glob("cache_*.pkl")).unlink()
    idx = pd.date_range("2024-01-01", periods=10, freq="1min", tz="US/Pacific")
    pd.DataFrame({"g": range(100, 110)}, index=idx).to_pickle(tmp_path / "hxr_archiver_2024-01.pkl")
    second = archiver.load_pickle_data(cfg)
    assert second.equals(first)  # used the cached part, ignored the changed source


# --- per-cell dataset glue ---------------------------------------------------
def _labeled_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=400, freq="1min", tz="US/Pacific")
    rng = np.random.default_rng(0)
    data = {pv: rng.normal(size=len(idx)) for pv in FEATURE_SETS["HXR"]}
    data[TARGET] = rng.normal(size=len(idx))
    data["primary_class"] = ["xleap" if i % 2 else "sase" for i in range(len(idx))]
    data["line"] = "HXR"
    data["machine"] = "NC"
    return pd.DataFrame(data, index=idx)


def test_build_cell_dataset_filters_and_time_splits():
    df = _labeled_frame()
    cell = Cell(mode="sase", line="HXR", machine="NC")
    cfg = DataConfig(source="pickle", test_fraction=0.25, split_embargo="0s")
    train, test = build_cell_dataset(df, cell, cfg, mode_col="primary_class")
    # cell filter keeps only the 200 "sase" rows; outlier clipping may drop a few.
    assert 0 < len(train) + len(test) <= 200
    assert train.index.max() < test.index.min()
    assert TARGET in train.columns


# --- Target censoring controls (2026-08-09 audit addendum) -------------------------------
# The default clip list includes the TARGET with fences fit on the full frame before the split,
# which winsorized 24.15% of the sase holdout at 0.859267 mJ (0% in era 0, 40.1% post-shutdown).
# Both knobs default to that historical behaviour so the golden test stays byte-identical; these
# tests pin the default AND the opt-out, so the censoring can never be reintroduced silently.
def _censoring_frame() -> pd.DataFrame:
    """A target whose bulk is O(0.2) with a real heavy tail -- the SXR shape in miniature."""
    idx = pd.date_range("2025-01-01", periods=210, freq="1min")
    bulk = list(np.linspace(0.05, 0.5, 200))
    tail = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 30.0, 54.0]
    return pd.DataFrame({"x": np.linspace(0.0, 1.0, 210), TARGET: bulk + tail}, index=idx)


def _data_config(**kw) -> DataConfig:
    return DataConfig(low_variance_percentile_threshold=0.0, **kw)


def test_default_config_still_clips_the_target():
    """Regression guard: the historical (golden-pinned) behaviour is unchanged by the new knobs."""
    from xfel.preprocess.preprocessing import preprocess_pipeline

    cfg = _data_config()
    assert cfg.clip_targets is True and cfg.target_validity_cap is None
    res = preprocess_pipeline(_censoring_frame(), ["x"], [TARGET], cfg)
    assert TARGET in res["outlier_report"]  # target was clipped
    fence = res["outlier_report"][TARGET]["bounds"][1]
    assert res["df"][TARGET].max() == pytest.approx(fence)
    assert res["df"][TARGET].max() < 54.0  # the real tail was censored


def test_clip_targets_false_leaves_the_target_untouched():
    from xfel.preprocess.preprocessing import preprocess_pipeline

    res = preprocess_pipeline(_censoring_frame(), ["x"], [TARGET], _data_config(clip_targets=False))
    assert TARGET not in res["outlier_report"]  # target excluded from the Tukey clip
    assert res["df"][TARGET].max() == pytest.approx(54.0)  # raw tail preserved
    assert "x" in res["outlier_report"]  # inputs are still clipped


def test_validity_cap_is_absolute_and_reports_the_population():
    """The cap is a constant, and it states N/% excluded so tables can quote it."""
    from xfel.preprocess.preprocessing import preprocess_pipeline

    res = preprocess_pipeline(
        _censoring_frame(),
        ["x"],
        [TARGET],
        _data_config(clip_targets=False, target_validity_cap=10.0),
    )
    assert res["df"][TARGET].max() == pytest.approx(10.0)
    rep = res["validity_cap_report"][TARGET]
    assert rep["cap"] == 10.0
    assert rep["n_capped"] == 4  # 12, 20, 30, 54 exceed the cap
    assert rep["frac_capped"] == pytest.approx(4 / 210)


def test_validity_cap_is_independent_of_the_data_block():
    """A fixed cap must give the SAME bound on a dim block and a bright one -- unlike a quantile,
    which is why train-only p99.9 (= 3.11 mJ) censored 9.3% of the sase holdout."""
    from xfel.preprocess.preprocessing import apply_validity_cap

    dim = pd.DataFrame({TARGET: np.linspace(0.05, 0.5, 300)})
    bright = pd.DataFrame({TARGET: np.linspace(0.05, 20.0, 300)})
    a, ra = apply_validity_cap(dim, [TARGET], 10.0)
    b, rb = apply_validity_cap(bright, [TARGET], 10.0)
    assert ra[TARGET]["cap"] == rb[TARGET]["cap"] == 10.0
    assert ra[TARGET]["n_capped"] == 0  # nothing in the dim block reaches the cap
    assert rb[TARGET]["n_capped"] > 0
    assert b[TARGET].max() == pytest.approx(10.0)


def test_validity_cap_rejects_non_finite():
    from xfel.preprocess.preprocessing import apply_validity_cap

    with pytest.raises(ValueError, match="finite"):
        apply_validity_cap(pd.DataFrame({TARGET: [1.0]}), [TARGET], float("inf"))


def test_curation_report_surfaces_dropped_columns_and_reasons():
    """The dropped-column list must be persistable: low-variability curation runs over the union
    of cells, so an XLEAP-only PV can be dropped for near-zero relative IQR."""
    from xfel.preprocess.preprocessing import preprocess_pipeline

    df = _censoring_frame()
    df["frozen_pv"] = 1.0  # constant -> must be curated out
    res = preprocess_pipeline(df, ["x", "frozen_pv"], [TARGET], DataConfig())
    cur = res["curation_report"]
    assert "frozen_pv" in cur["dropped_low_variability"]
    assert "frozen_pv" in cur["drop_reasons"]
    assert cur["n_selected"] == len(res["input_cols"])
    assert TARGET not in res["input_cols"]
