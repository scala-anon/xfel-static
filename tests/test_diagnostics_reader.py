"""Standard regression diagnostics, driven against both dump shapes.

WHY. These four panels are the ones that say HOW a model is wrong, and each has a way of lying.
The rolling window can score a partial population and flatter the early rows; the calibration
bins can be built on the wrong vector; the baselines can be scored on a different row set than
the model. Each of those produces a plausible figure, so they are pinned here rather than eyeballed.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from conftest import load_script  # noqa: E402

from xfel.measure import FileRunRecorder, Measurements  # noqa: E402

rd = load_script("plot_diagnostics", module_name="_diagnostics_reader")

N = 4000


def _residuals(seed: int = 0, *, physical: bool, bias: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.abs(np.cumsum(rng.normal(0, 0.02, N)) + 1.0)
    p = y + rng.normal(0, 0.05, N) + bias
    idx = pd.DatetimeIndex(
        pd.date_range("2026-02-01", periods=N, freq="1s", tz="UTC"), name="timestamp"
    )
    if physical:
        return pd.DataFrame(
            {"y_true_mJ": y, "y_pred_mJ": p, "y_true_scaled": y / 10, "y_pred_scaled": p / 10},
            index=idx,
        )
    return pd.DataFrame({"y_true": y, "y_pred": p, "residual": p - y}, index=idx)


def _dump(tmp_path, *, arm_b: bool = False, bias: float = 0.0):
    tables = (
        {"residuals__sase__SXR__SC": _residuals(0, physical=True, bias=bias)}
        if arm_b
        else {"holdout_residuals": _residuals(0, physical=False, bias=bias)}
    )
    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            scalars={"n_test": N},
            tables=tables,
            provenance={"cell": "sase|SXR|SC", "target_pv": "EM1K0:GMD:HPS:milliJoulesPerPulse"},
        )
    )
    return tmp_path


# --- both dump shapes -------------------------------------------------------------------------
def test_it_runs_on_a_single_cell_dump(tmp_path):
    assert rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"]) == 0


def test_it_runs_on_an_arm_b_dump(tmp_path):
    assert rd.main(["--dir", str(_dump(tmp_path, arm_b=True)), "--no-figure"]) == 0


def test_the_physical_columns_win_when_both_systems_are_present(tmp_path):
    frame, _prov = rd.load_residuals(_dump(tmp_path, arm_b=True))
    assert rd._columns(frame) == ("y_true_mJ", "y_pred_mJ")


def test_a_dump_with_no_residual_table_fails_loudly(tmp_path):
    FileRunRecorder(tmp_path).record(Measurements(stage="train", scalars={"n": 1}))
    with pytest.raises(SystemExit, match="no residual table"):
        rd.load_residuals(tmp_path)


# --- the rolling window -------------------------------------------------------------------------
def test_the_rolling_window_is_nan_until_it_fills(tmp_path):
    """A partial window scores fewer rows and reads artificially good, which would put a fake
    dip at the start of every run's error curve."""
    y = np.arange(100, dtype=float)
    r = rd.rolling_rmse(y, y + 1.0, window=10)
    assert np.all(np.isnan(r[:9]))
    assert np.allclose(r[9:], 1.0)


def test_the_rolling_window_is_trailing_not_centred(tmp_path):
    """A centred window leaks future rows into the current score."""
    y = np.zeros(50)
    pred = np.zeros(50)
    pred[25:] = 1.0  # error starts exactly at row 25
    r = rd.rolling_rmse(y, pred, window=5)
    assert r[24] == pytest.approx(0.0)  # before the step, still clean
    assert r[29] == pytest.approx(1.0)  # five rows after, fully inside


# --- fairness of the comparison -----------------------------------------------------------------
def test_every_arm_is_scored_on_the_same_rows(tmp_path):
    """persistence leaves row 0 NaN and blocked_level leaves a longer cold start. Scoring each on
    its own coverage compares them on different populations."""
    frame, _prov = rd.load_residuals(_dump(tmp_path))
    y = frame["y_true"].to_numpy(float)
    p = frame["y_pred"].to_numpy(float)
    ref = rd.arms(y, p)
    assert set(ref) >= {"model", "persistence"}
    from xfel.evaluate.freshness import common_mask

    mask = common_mask(*ref.values())
    assert mask.sum() < len(y), "the mask should exclude the baselines' cold start"
    for name, arr in ref.items():
        assert np.isfinite(arr[mask]).all(), f"{name} has NaN inside the common mask"


def test_the_baselines_include_a_matched_freshness_reference(tmp_path):
    """Beating a stale baseline is not skill. blocked_level is the matched one."""
    frame, _prov = rd.load_residuals(_dump(tmp_path))
    ref = rd.arms(frame["y_true"].to_numpy(float), frame["y_pred"].to_numpy(float))
    assert any("blocked_level" in k for k in ref)


# --- what it reports ----------------------------------------------------------------------------
def test_a_biased_model_is_reported_as_biased(tmp_path, capsys):
    """DERIVED: a constant +0.3 offset must show up as a non-zero residual mean, because that is
    the single number that separates 'noisy' from 'systematically wrong'."""
    rd.main(["--dir", str(_dump(tmp_path, bias=0.3)), "--no-figure"])
    out = capsys.readouterr().out
    assert "RESIDUAL DISTRIBUTION" in out
    line = next(ln for ln in out.splitlines() if "mean      :" in ln)
    assert "+0.29" in line or "+0.30" in line


def test_a_flat_prediction_triggers_the_predict_the_mean_reading(tmp_path, capsys):
    """THE failure this panel exists to catch, and the one a parity scatter hides: the prediction
    barely moves with the truth. Pinned with a deliberately constant prediction."""
    idx = pd.DatetimeIndex(
        pd.date_range("2026-02-01", periods=N, freq="1s", tz="UTC"), name="timestamp"
    )
    rng = np.random.default_rng(0)
    y = np.abs(np.cumsum(rng.normal(0, 0.02, N)) + 1.0)
    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            tables={
                "holdout_residuals": pd.DataFrame({"y_true": y, "y_pred": y.mean()}, index=idx)
            },
            provenance={"cell": "sase|SXR|SC", "target_pv": "x:milliJoulesPerPulse"},
        )
    )
    rd.main(["--dir", str(tmp_path), "--no-figure"])
    out = capsys.readouterr().out
    assert "predict something near the mean regardless of input" in out


def test_a_well_calibrated_model_does_not_trigger_that_reading(tmp_path, capsys):
    """The control. Without this the reading above could fire on everything and mean nothing."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    assert "regardless of input" not in capsys.readouterr().out


def test_it_reports_n_span_and_the_common_mask(tmp_path, capsys):
    """Invariant 8: every claim carries its n and its slice."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    assert "common mask" in out and "span" in out and "sase|SXR|SC" in out


def test_units_come_from_provenance_not_a_hardcoded_string(tmp_path, capsys):
    """A non-mJ target must not be labelled mJ."""
    root = _dump(tmp_path)
    doc = json.loads((root / "train" / "scalars.json").read_text())
    doc["provenance"]["target_pv"] = "SOME:OTHER:PV"
    (root / "train" / "scalars.json").write_text(json.dumps(doc))
    rd.main(["--dir", str(root), "--no-figure"])
    out = capsys.readouterr().out
    assert "target units" in out
    assert "mJ" not in out


# --- the figure ---------------------------------------------------------------------------------
def test_it_writes_one_figure_not_four(tmp_path):
    """These panels are read together. Four files would be four things to keep in sync."""
    root = _dump(tmp_path)
    out = tmp_path / "figs" / "diagnostics.png"
    rd.main(["--dir", str(root), "--out", str(out)])
    assert out.is_file() and out.stat().st_size > 0
    assert len(list(out.parent.glob("*.png"))) == 1


def test_no_figure_writes_nothing(tmp_path):
    root = _dump(tmp_path)
    rd.main(["--dir", str(root), "--no-figure"])
    assert not (root / "diagnostics.png").exists()


# --- small blocks -------------------------------------------------------------------------------
def test_a_block_shorter_than_the_baseline_window_drops_the_baselines(tmp_path, capsys):
    """REGRESSION. blocked_level needs 500 rows of cold start, so on a shorter block every row is
    NaN, the common mask empties, and the reader used to die on `index -1 out of bounds`. A short
    dump is a legal smoke test; the model-only panels still mean something."""
    idx = pd.DatetimeIndex(
        pd.date_range("2026-02-01", periods=300, freq="1s", tz="UTC"), name="timestamp"
    )
    rng = np.random.default_rng(0)
    y = np.abs(rng.normal(0.2, 0.05, 300))
    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            tables={
                "holdout_residuals": pd.DataFrame({"y_true": y, "y_pred": y + 0.01}, index=idx)
            },
            provenance={"cell": "sase|SXR|SC", "target_pv": "x:milliJoulesPerPulse"},
        )
    )
    assert rd.main(["--dir", str(tmp_path), "--no-figure"]) == 0
    out = capsys.readouterr().out
    assert "no matched-freshness" in out
    assert "RESIDUAL DISTRIBUTION" in out  # the model-only panels still ran


def test_the_rolling_window_shrinks_to_fit_the_block(tmp_path):
    """A window wider than the block yields an all-NaN curve and an empty panel."""
    assert rd.effective_window(100_000, 2000) == 2000  # plenty of rows: unchanged
    assert rd.effective_window(500, 2000) == 100  # a fifth of the block
    assert rd.effective_window(20, 2000) == 10  # never below 10, where RMSE is noise


def test_a_short_block_still_writes_a_figure(tmp_path):
    idx = pd.DatetimeIndex(
        pd.date_range("2026-02-01", periods=300, freq="1s", tz="UTC"), name="timestamp"
    )
    rng = np.random.default_rng(0)
    y = np.abs(rng.normal(0.2, 0.05, 300))
    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            tables={
                "holdout_residuals": pd.DataFrame({"y_true": y, "y_pred": y + 0.01}, index=idx)
            },
            provenance={"cell": "sase|SXR|SC", "target_pv": "x:milliJoulesPerPulse"},
        )
    )
    out = tmp_path / "d.png"
    rd.main(["--dir", str(tmp_path), "--out", str(out)])
    assert out.is_file() and out.stat().st_size > 0
