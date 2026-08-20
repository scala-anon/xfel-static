"""End-to-end smoke for the raw-target reader, against synthetic dumps.

The reader cannot be exercised on real data until the cluster job lands, and a reader that first
runs on the day the results arrive is a reader that eats the results. So this builds npz dumps with
the exact shape the probe writes -- same filenames, same keys, same units convention -- and drives
the whole path: load -> era split -> headline -> cap sensitivity -> sweeps -> bootstrap -> figure.

It asserts PLUMBING, not physics: that the mJ conversion is applied, that a cold-started arm is not
scored against another arm's coverage, and that the cap grid reproduces the old censoring. The
numbers themselves are meaningless here by construction.
"""

from __future__ import annotations

import runpy
import sys

import numpy as np
import pytest
from conftest import load_script, script_path

pytest.importorskip("matplotlib")

CELL_FILES = ("sase_SXR_SC", "xleap_SXR_SC")
DIVISOR = 0.8593  # stands in for the gamma scale-only p99 divisor; dumps are in SCALED units


def _write_dump(
    path, *, arm, cell, ts, y_scaled, p_scaled, window, refit, seed, section, divisor=DIVISOR
):
    np.savez_compressed(
        path / f"{arm}__{cell}.npz",
        ts_ns=ts,
        y_true=y_scaled,
        y_pred=p_scaled,
        arm=arm,
        cell=cell.replace("_SXR_SC", "|SXR|SC"),
        window=window,
        refit_every=refit,
        seed=seed,
        section=section,
        target_offset=0.0,
        target_divisor=divisor,
        clip_targets=False,
    )


def _synthetic_dir(tmp_path, n_era0=4000, n_post=4000, divisor=DIVISOR):
    """Two eras separated by a 5-month gap, mirroring the real holdout's shape."""
    rng = np.random.default_rng(0)
    day = 86_400_000_000_000
    era0 = np.arange(n_era0, dtype="int64") * (day // 2000) + np.datetime64(
        "2025-11-01", "ns"
    ).astype("int64")
    post = np.arange(n_post, dtype="int64") * (day // 2000) + np.datetime64(
        "2026-05-15", "ns"
    ).astype("int64")
    ts = np.concatenate([era0, post])

    # Post-restart runs brighter with a heavier tail -- so the cap grid has something to bite on.
    y = (
        np.concatenate(
            [
                np.abs(rng.normal(0.20, 0.08, n_era0)),
                np.abs(rng.normal(1.30, 1.60, n_post)),
            ]
        )
        / divisor
    )

    for cell in CELL_FILES:
        for arm, window, refit, seed, section in (
            ("gbt_once_s42", 500, 200, 42, "cadence_baseline"),
            ("mlp_once_s42", 500, 200, 42, "cadence_baseline"),
            ("gbt_w500_r200_s42", 500, 200, 42, "window"),
            ("mlp_w500_r200_s42", 500, 200, 42, "window"),
            ("gbt_w2000_r200_s42", 2000, 200, 42, "window"),
            ("mlp_w2000_r200_s42", 2000, 200, 42, "window"),
            ("gbt_w500_r50_s42", 500, 50, 42, "dose"),
            ("gbt_w500_r1000_s42", 500, 1000, 42, "dose"),
            ("mlp_w500_r200_s43", 500, 200, 43, "seed"),
            ("mlp_w500_r200_s44", 500, 200, 44, "seed"),
            ("mlp_tuned_w500_r200_s42", 500, 200, 42, "tuned"),
        ):
            p = y + rng.normal(0, 0.05, len(y))
            if "once" not in arm:
                p[:window] = np.nan  # the cold start the rolling refit really leaves
            _write_dump(
                tmp_path,
                arm=arm,
                cell=cell,
                ts=ts,
                y_scaled=y,
                p_scaled=p,
                window=window,
                refit=refit,
                seed=seed,
                section=section,
                divisor=divisor,
            )
    return ts, y


def _run_reader(tmp_path, *extra):
    argv = sys.argv
    sys.argv = ["plot_class_vs_cadence_raw.py", "--dir", str(tmp_path), *extra]
    try:
        runpy.run_path(str(script_path("plot_class_vs_cadence_raw")), run_name="__main__")
    finally:
        sys.argv = argv


def test_reader_runs_end_to_end_and_writes_its_artifacts(tmp_path, capsys):
    _synthetic_dir(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out

    assert (tmp_path / "raw_rerun_summary.json").exists()
    for section in (
        "headline",
        "cap sensitivity",
        "window sweep",
        "cadence dose",
        "seed spread",
        "significance",
        "PRE-STATED READINGS",
    ):
        assert section in out, f"missing section: {section}"
    # The corollary is not optional -- a write-up that buries it overclaims.
    assert "persistence" in out


def test_reader_reports_the_era_split_and_the_calendar_cross_check(tmp_path, capsys):
    _synthetic_dir(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "gap cut vs LCLS run calendar" in out
    assert "100.00% of rows agree" in out, "synthetic eras straddle the Run 25/26 boundary cleanly"
    # S1a: any per-era table must state what each era MEANS in calendar time on this cell.
    assert "[windows]" in out
    assert "era 0: 2025-11-01.." in out


def test_cap_grid_includes_the_old_fence_so_the_bug_is_reproducible(tmp_path, capsys):
    _synthetic_dir(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    out = capsys.readouterr().out
    assert "the OLD prep fence" in out, "the 0.859267 fence must be in the grid"
    assert "VERDICT: era-0 conclusion is" in out


def test_metrics_are_reported_in_mj_not_scaled_units(tmp_path):
    """The dumps are in SCALED units; the tables must apply ``target_divisor`` before reporting.

    Tested by scaling equivariance rather than against a hand-computed value: the same physical
    data written with two different divisors must produce the SAME mJ metrics. A reader that
    forgot the conversion would instead report the two as differing by the divisor ratio. This
    also avoids re-implementing the reader's own masking to build an expectation.
    """
    import json

    maes = []
    for i, divisor in enumerate((0.8593, 2.0)):
        d = tmp_path / f"run{i}"
        d.mkdir()
        _synthetic_dir(d, divisor=divisor)
        _run_reader(d, "--no-figure")
        summary = json.loads((d / "raw_rerun_summary.json").read_text())
        maes.append(summary["sase"]["headline"]["persistence"]["all"]["mae"])
    assert maes[0] == pytest.approx(maes[1], rel=1e-6), (
        f"mJ metrics moved with the scaling divisor ({maes}) -- the conversion is not applied"
    )
    assert maes[0] > 0


def test_arms_are_scored_on_shared_rows_only(tmp_path):
    """A w=2000 arm cold-starts later than a w=500 arm; the headline must not mix coverages."""
    import json

    _synthetic_dir(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    summary = json.loads((tmp_path / "raw_rerun_summary.json").read_text())
    head = summary["sase"]["headline"]
    counts = {name: head[name]["all"]["n"] for name in head}
    assert len(set(counts.values())) == 1, f"headline rows differ across arms: {counts}"


def _load_reader_module():
    return load_script("plot_class_vs_cadence_raw", module_name="_cvc_raw_reader")


def test_figure_is_produced(tmp_path):
    """Rendered separately so it writes into tmp_path, not the repo's graphics tree."""
    import json

    _synthetic_dir(tmp_path)
    _run_reader(tmp_path, "--no-figure")
    summary = json.loads((tmp_path / "raw_rerun_summary.json").read_text())

    module = _load_reader_module()
    out = tmp_path / "class_vs_cadence_raw.pdf"
    module.figure(summary, out)
    assert out.exists() and out.stat().st_size > 0
