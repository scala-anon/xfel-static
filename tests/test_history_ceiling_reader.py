"""End-to-end smoke for the ceiling reader, against synthetic dumps.

A reader that first runs on the day the cluster results land is a reader that eats the results. So
this builds npz dumps with the exact shape ``scripts/probes/probe_history_ceiling.py`` writes -- same
filenames, same keys, same units convention -- and drives the whole path: load -> era split ->
ceiling table -> the 4-vs-3 mode test -> cap sensitivity -> pre-stated readings -> figure.

It asserts PLUMBING, not physics: that the mJ conversion is applied, that a cold-started arm cannot
be scored against another arm's coverage, that the mode test is reported as a DIFFERENCE with a
confidence interval, and that the monitoring-configuration caveat is printed. The numbers here are
meaningless by construction.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from conftest import load_script

pytest.importorskip("matplotlib")

CELL_FILES = ("sase_SXR_SC", "xleap_SXR_SC")
DIVISOR = 0.8593  # stands in for the gamma scale-only p99 divisor; dumps are in SCALED units
WINDOW = 500
N_ROWS = 1500


def _load(name: str):
    return load_script(name, module_name=f"{name}_undertest")


def _timestamps(n: int) -> np.ndarray:
    """A two-era holdout: a contiguous block, a >30 day gap, then the post-restart block."""
    ts = np.arange(n, dtype="int64") * 5_000_000_000  # 5 s cadence
    ts[n // 2 :] += int(45 * 86400 * 1e9)
    return ts


def _write_dumps(tmp_path: Path, *, with_mlp: bool = False) -> list:
    probe = _load("probe_history_ceiling")
    arms = probe.build_arms(
        scopes=("hpool", "hcell"), cadences=("once", "rolling"), with_mlp=with_mlp
    )
    rng = np.random.default_rng(0)
    ts = _timestamps(N_ROWS)
    for cell in CELL_FILES:
        y = np.abs(rng.normal(0.4, 0.15, N_ROWS))
        for arm in arms:
            pred = y + rng.normal(0.0, 0.05, N_ROWS)
            if arm.cadence == "rolling":
                pred[:WINDOW] = np.nan  # the cold start fit_rolling really leaves behind
            np.savez_compressed(
                tmp_path / f"{arm.name}__{cell}.npz",
                ts_ns=ts,
                y_true=y,
                y_pred=pred,
                arm=arm.name,
                cell=cell.replace("_SXR_SC", "|SXR|SC"),
                kind=arm.kind,
                cadence=arm.cadence,
                features=arm.features,
                history_scope=arm.scope or "none",
                section=arm.features,
                window=WINDOW,
                refit_every=200,
                seed=42,
                target_offset=0.0,
                target_divisor=DIVISOR,
                clip_targets=False,
            )
    return arms


def _run_reader(tmp_path: Path, *extra: str):
    """Run the reader in-process with its figure redirected into the tmp dir."""
    module = _load("plot_history_ceiling")
    module.OUT = tmp_path / "history_ceiling.pdf"
    argv = sys.argv
    sys.argv = ["plot_history_ceiling.py", "--dir", str(tmp_path), *extra]
    try:
        module.main()
    finally:
        sys.argv = argv
    return module


def _summary(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "history_ceiling_summary.json").read_text())


# --- end to end ---------------------------------------------------------------
def test_reader_runs_end_to_end_and_writes_its_summary(tmp_path, capsys):
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert (tmp_path / "history_ceiling_summary.json").exists()
    for cell in ("SASE", "XLEAP"):
        assert f"=== {cell} — the ceiling table" in out


def test_reader_reports_the_era_split_and_the_time_meaning_of_every_row_window(tmp_path, capsys):
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "[windows] era 0:" in out and "era 1:" in out
    assert "what a ROW WINDOW means in TIME" in out
    assert "a row window is NOT a time window" in out


def test_the_mode_test_is_reported_as_a_difference_with_an_interval(tmp_path, capsys):
    """4 vs 3 must appear as a delta with a CI, never as two bare levels a reader has to subtract."""
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "THE MODE TEST (H2 = 4 vs 3" in out
    assert "H2 mode|history+controls" in out
    assert "H3 mode|history" in out
    assert "block sweep, H2 primary pair" in out
    assert "H2 4-vs-3, era 0, hpool" in out


def test_the_mode_delta_carries_a_bootstrap_interval_in_the_summary(tmp_path):
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    entry = _summary(tmp_path)["sase"]["mode"]["H2 mode|history+controls|gbt|rolling|hpool"]
    assert entry["hi"] == "gbt_rolling_history_controls_mode_hpool"
    assert entry["lo"] == "gbt_rolling_history_controls_hpool"
    for key in ("delta", "lo", "hi", "p_le_zero", "n", "block"):
        assert key in entry["bootstrap_era0"]


def test_low_power_is_reported_as_unmeasurable_rather_than_as_inert(tmp_path, capsys):
    """Too few rows to score a block is UNMEASURABLE, not refuted. The two must not share words."""
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "UNMEASURABLE" in out
    assert "not refuted" in out


def test_both_history_scopes_are_reported_so_routing_cannot_hide(tmp_path, capsys):
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "hpool" in out and "hcell" in out
    assert "H4 hpool" in out


def test_the_monitoring_caveat_is_printed(tmp_path, capsys):
    """The caveat must survive a copy-paste of the tail of the output."""
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "MONITORING configuration" in out
    assert "what happens if I set" in out


def test_matched_freshness_and_persistence_are_in_the_same_table(tmp_path, capsys):
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    for ref in ("blocked_level", "roll_w200", "roll_w500", "persistence"):
        assert ref in out
    assert "matched-information reference" in out


def test_metrics_are_reported_in_mj_not_scaled_units(tmp_path):
    """The dumps are in scaled units; every reported RMSE/MAE must be multiplied by the divisor."""
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    mae_mj = _summary(tmp_path)["sase"]["headline"]["gbt_once_controls"]["all"]["mae"]
    # the scaled MAE is ~0.04 (noise sd 0.05); in mJ it must be that times the divisor
    assert 0.02 * DIVISOR < mae_mj < 0.08 * DIVISOR


def test_arms_are_scored_on_shared_rows_only(tmp_path):
    """A fit-once arm is finite everywhere, but it must still be scored on the rolling arms' rows."""
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    head = _summary(tmp_path)["sase"]["headline"]
    assert head["gbt_once_controls"]["all"]["n"] == head["gbt_rolling_controls"]["all"]["n"]
    assert head["gbt_once_controls"]["all"]["n"] <= N_ROWS - WINDOW


def test_cap_sensitivity_reproduces_the_old_prep_fence(tmp_path, capsys):
    _write_dumps(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "cap sensitivity of the mode margin" in out
    assert "the OLD prep fence" in out


def test_a_second_model_class_rides_through_when_present(tmp_path, capsys):
    _write_dumps(tmp_path, with_mlp=True)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "mlp_tuned_rolling_history_controls_hpool" in out


def test_figure_is_produced(tmp_path):
    _write_dumps(tmp_path)
    _run_reader(tmp_path)
    assert (tmp_path / "history_ceiling.pdf").exists()
