"""The post-run batch driver.

WHY IT NEEDS TESTS. It decides WHERE figures go and WHICH readers can run, and both decisions
fail silently if wrong: figures land somewhere nobody looks, or a reader that could have run is
skipped. Neither raises. The path convention in particular has already gone wrong once by hand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from conftest import load_script  # noqa: E402

from xfel.measure import FileRunRecorder, Measurements  # noqa: E402

rd = load_script("run_all", module_name="_postrun_driver")

N_EPOCHS, N_ROWS = 40, 500


def _dump(tmp_path, *, with_residuals: bool = True, with_curve: bool = True):
    idx = pd.DatetimeIndex(
        pd.date_range("2026-02-01", periods=N_ROWS, freq="1min", tz="UTC"), name="timestamp"
    )
    rng = np.random.default_rng(0)
    y = np.abs(np.cumsum(rng.normal(0, 0.02, N_ROWS)) + 1.0)

    series = {}
    if with_curve:
        series["train_loss"] = list(0.05 * np.exp(-np.arange(1, N_EPOCHS + 1) / 20.0))
        series["holdout_epoch"] = list(range(5, N_EPOCHS + 1, 5))
        series["holdout_mse"] = [0.02 + 0.001 * i for i in range(len(series["holdout_epoch"]))]
        series["holdout_rmse"] = [v**0.5 for v in series["holdout_mse"]]

    tables = {}
    if with_residuals:
        p = y + rng.normal(0, 0.05, N_ROWS)
        tables["holdout_residuals"] = pd.DataFrame(
            {"y_true": y, "y_pred": p, "residual": p - y}, index=idx
        )

    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            scalars={"n_train": 4000, "n_test": N_ROWS, "epochs": N_EPOCHS},
            series=series,
            tables=tables,
            provenance={
                "cell": "sase|SXR|SC",
                "eval_split": "validation",
                "val_fraction": 0.2,
                "target_scaler_kind": None,
                "target_pv": "EM1K0:GMD:HPS:milliJoulesPerPulse",
                "weights_reported": "best-validation",
                "best_epoch": 5,
                "n_val": 900,
            },
        )
    )
    return tmp_path


# --- where the figures go -----------------------------------------------------------------------
def test_a_measurements_path_maps_to_the_matching_plot_path(tmp_path):
    """THE convention. Figures written next to raw values get mistaken for raw values."""
    dump = tmp_path / "Documents" / "xfel-measurements" / "epoch_sweep" / "sxr_sase_e60"
    dump.mkdir(parents=True)
    got = rd.plot_dir_for(dump)
    assert got == tmp_path / "Documents" / "xfel-plots" / "epoch_sweep" / "sxr_sase_e60"


def test_the_cluster_layout_maps_too(tmp_path):
    """On S3DF the tree is measurements/ and plots/, without the xfel- prefix."""
    dump = tmp_path / "xfel-static" / "measurements" / "epoch_sweep" / "tag"
    dump.mkdir(parents=True)
    got = rd.plot_dir_for(dump)
    assert got == tmp_path / "xfel-static" / "plots" / "epoch_sweep" / "tag"


def test_an_unrecognised_layout_still_separates_figures_from_raw(tmp_path):
    """Never write figures INTO the dump just because the path was unfamiliar."""
    dump = tmp_path / "somewhere" / "odd"
    dump.mkdir(parents=True)
    assert rd.plot_dir_for(dump) == dump.resolve() / "plots"


def test_out_overrides_the_convention(tmp_path):
    root = _dump(tmp_path / "dump")
    out = tmp_path / "elsewhere"
    rd.main(["--dir", str(root), "--out", str(out), "--quiet"])
    assert list(out.glob("*.png"))


# --- which readers run --------------------------------------------------------------------------
def test_a_full_dump_runs_every_reader(tmp_path, capsys):
    root = _dump(tmp_path / "dump")
    assert rd.main(["--dir", str(root), "--out", str(tmp_path / "figs"), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "skipped 0" in out and "failed 0" in out


def test_a_dump_with_no_residuals_skips_rather_than_crashes(tmp_path, capsys):
    """A curve-only dump is legal. The loss curves should still be drawn."""
    root = _dump(tmp_path / "dump", with_residuals=False)
    assert rd.main(["--dir", str(root), "--out", str(tmp_path / "figs"), "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "failed 0" in out
    assert "skip  plot_diagnostics" in out
    assert (tmp_path / "figs" / "loss_curves.png").exists()


def test_a_dump_with_no_curve_skips_the_loss_reader(tmp_path, capsys):
    root = _dump(tmp_path / "dump", with_curve=False)
    rd.main(["--dir", str(root), "--out", str(tmp_path / "figs"), "--quiet"])
    out = capsys.readouterr().out
    assert "skip  plot_loss_curves" in out
    assert "failed 0" in out


def test_only_runs_one_reader(tmp_path):
    root = _dump(tmp_path / "dump")
    out = tmp_path / "figs"
    rd.main(["--dir", str(root), "--out", str(out), "--only", "plot_diagnostics", "--quiet"])
    assert sorted(p.name for p in out.glob("*.png")) == ["diagnostics.png"]


# --- it is a reader, not a writer ---------------------------------------------------------------
def test_it_does_not_mutate_the_dump(tmp_path):
    """Raw values are the source of truth. A read-out that edits them is a bug."""
    root = _dump(tmp_path / "dump")
    before = {p: p.stat().st_mtime_ns for p in (root / "train").rglob("*") if p.is_file()}
    rd.main(["--dir", str(root), "--out", str(tmp_path / "figs"), "--quiet"])
    after = {p: p.stat().st_mtime_ns for p in (root / "train").rglob("*") if p.is_file()}
    assert before == after


def test_it_writes_no_pdf(tmp_path):
    """plot_epoch_sweep defaults to PDF on its own; the batch must override that."""
    root = _dump(tmp_path / "dump")
    out = tmp_path / "figs"
    rd.main(["--dir", str(root), "--out", str(out), "--quiet"])
    assert not list(out.glob("*.pdf"))
    assert (out / "epoch_sweep.png").exists()


def test_a_missing_dump_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        rd.main(["--dir", str(tmp_path / "nope")])


def test_a_directory_that_is_not_a_dump_fails_loudly(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no manifest.json"):
        rd.main(["--dir", str(tmp_path / "empty")])


# --- the summary ---------------------------------------------------------------------------------
def test_the_summary_reports_the_block_the_curve_was_scored_on(tmp_path, capsys):
    """Which block chose the epoch decides whether the test number is reportable."""
    root = _dump(tmp_path / "dump")
    rd.main(["--dir", str(root), "--out", str(tmp_path / "figs"), "--quiet"])
    out = capsys.readouterr().out
    assert "VALIDATION" in out and "best-validation" in out


def test_the_summary_reports_all_three_row_counts(tmp_path, capsys):
    """n_val lives in provenance on this path, not scalars -- easy to drop silently."""
    root = _dump(tmp_path / "dump")
    rd.main(["--dir", str(root), "--out", str(tmp_path / "figs"), "--quiet"])
    out = capsys.readouterr().out
    assert "train 4,000" in out and "val 900" in out and "test 500" in out
