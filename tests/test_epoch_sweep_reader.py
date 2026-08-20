"""The epoch-sweep reader, driven against synthetic dumps with KNOWN shapes.

WHY. A reader that first runs on the day the results land is a reader that gets debugged against
data nobody can re-create. This builds dumps with the exact layout ``xfel train --measure`` writes
-- via the real ``FileRunRecorder``, never a hand-built directory -- and drives the reader over
them, including the three shapes the sweep exists to distinguish:

    still improving   -> UNDERFIT, train longer
    flat              -> CONVERGED
    turns back up     -> OVERFITTING past the minimum

It also pins the thing most likely to be misread: whether the epoch curve scored VALIDATION or
TEST. Those carry different claims, and the reader must say which.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from conftest import load_script  # noqa: E402

from xfel.measure import FileRunRecorder, Measurements  # noqa: E402

rd = load_script("plot_epoch_sweep", module_name="_epoch_sweep_reader")

N_TEST = 1200
N_EPOCHS = 40


def _curve(shape: str, n: int = 12) -> tuple[list[int], list[float]]:
    """Eval epochs and RMSEs with a deliberately-shaped trajectory."""
    epochs = [int((i + 1) * N_EPOCHS / n) for i in range(n)]
    if shape == "improving":
        rmse = list(np.linspace(1.0, 0.40, n))
    elif shape == "flat":
        # Converged means the minimum is NOT at the end and the tail hovers within tolerance.
        # A tail that still descends -- however slightly -- is "still improving", and the reader
        # is right to say so; an earlier version of this fixture descended and read as UNDERFIT.
        rmse = [1.0, 0.70, 0.55, 0.500] + ([0.501, 0.502] * n)[: n - 4]
    else:  # "overfit"
        rmse = list(np.linspace(1.0, 0.40, n // 2)) + list(np.linspace(0.42, 0.75, n - n // 2))
    return epochs, [float(v) for v in rmse]


def _dump(
    tmp_path,
    *,
    shape: str = "overfit",
    eval_split: str = "validation",
    seed: int = 0,
    n_eval: int = 12,
    falling_loss: bool = False,
):
    """Write a real dump via the real recorder, so the reader is tested against the real layout."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    # An autocorrelated target with a level shift, so blocked_level is a genuine competitor and
    # the era splitter has two eras to find.
    y = np.abs(np.cumsum(rng.normal(0, 0.02, N_TEST)) + 1.0)
    y[N_TEST // 2 :] += 0.6
    pred = y + rng.normal(0, 0.05, N_TEST)

    ts = pd.date_range("2026-01-01", periods=N_TEST, freq="1min", tz="UTC")
    ts = ts.to_series().reset_index(drop=True)
    ts[N_TEST // 2 :] += pd.Timedelta(days=45)  # a >30d gap -> two eras
    index = pd.DatetimeIndex(ts, name="timestamp")

    epochs, rmse = _curve(shape, n_eval)
    # A converged run's train loss flattens too; `falling_loss` keeps it descending to the last
    # epoch, which is the short-run signature the second guard exists to catch.
    loss = (
        list(np.linspace(1.0, 0.05, N_EPOCHS))
        if falling_loss
        else list(np.linspace(1.0, 0.20, N_EPOCHS // 2)) + [0.20] * (N_EPOCHS - N_EPOCHS // 2)
    )
    series = {
        "train_loss": loss,
        "holdout_epoch": epochs,
        "holdout_rmse": rmse,
        "holdout_mae": [r * 0.8 for r in rmse],
        "holdout_r2": [1.0 - r for r in rmse],
    }
    residuals = pd.DataFrame({"y_true": y, "y_pred": pred, "residual": pred - y}, index=index)
    best = int(epochs[int(np.argmin(rmse))])
    m = Measurements(
        stage="train",
        scalars={
            "n_train": 4000,
            "n_test": N_TEST,
            "input_dim": 255,
            "epochs": N_EPOCHS,
            "train_elapsed_s": 123.4,
            "test_rmse": 0.42,
        },
        series=series,
        tables={"holdout_residuals": residuals},
        provenance={
            "cell": "sase|SXR|SC",
            "target_pv": "EM1K0:GMD:HPS:milliJoulesPerPulse",
            "units": "mJ",
            "n": N_TEST,
            "slice": "time-blocked holdout, per cell",
            "recipe_epochs": N_EPOCHS,
            "learning_rate": 1e-5,
            "batch_size": 512,
            "weight_decay": 1e-4,
            "trunk_dims": [512, 256, 128],
            "head_dims": [64, 16, 16],
            "dropout": 0.05,
            "distribution": "point",
            "test_fraction": 0.2,
            "val_fraction": 0.2 if eval_split == "validation" else 0.0,
            "split_embargo": "0s",
            "fit_selection_on_train": True,
            "fit_fences_on_train": True,
            "cell_safe_fit_block": True,
            "eval_split": eval_split,
            "n_val": 800 if eval_split == "validation" else 0,
            "best_epoch": best if eval_split == "validation" else None,
            "weights_reported": "best-validation" if eval_split == "validation" else "final-epoch",
            "impute_report": {"n_imputed": 5598},
            "seconds_per_epoch": 3.1,
            "git_describe": "test-stamp",
        },
        notes=(f"train_loss has one entry per epoch ({N_EPOCHS} of {N_EPOCHS}).",),
    )
    FileRunRecorder(tmp_path).record(m)
    return tmp_path


# --- it runs at all ---------------------------------------------------------------------------
def test_the_reader_runs_end_to_end(tmp_path, capsys):
    """The whole point: it works before the results land, not on the day."""
    root = _dump(tmp_path)
    assert rd.main(["--dir", str(root), "--no-figure"]) == 0
    out = capsys.readouterr().out
    for section in (
        "RUN IDENTITY",
        "SELECTION DISCIPLINE",
        "LEARNING CURVE",
        "BASELINES",
        "SIGNIFICANCE",
        "ERA SPLIT",
        "CAP SENSITIVITY",
    ):
        assert section in out, f"missing section: {section}"


def test_it_loads_whatever_format_the_recorder_used(tmp_path):
    """pyarrow is optional, so the dump may be Parquet or CSV. The manifest says which, and the
    reader must follow it rather than assuming."""
    root = _dump(tmp_path)
    dump = rd.load_dump(root)
    assert len(dump["series"]["train_loss"]) == N_EPOCHS
    assert len(dump["tables"]["holdout_residuals"]) == N_TEST


# --- the three shapes the sweep exists to tell apart ------------------------------------------
def test_a_still_descending_curve_reads_as_underfit(tmp_path, capsys):
    rd.main(["--dir", str(_dump(tmp_path, shape="improving")), "--no-figure"])
    assert "UNDERFIT" in capsys.readouterr().out


def test_a_reading_is_withheld_when_there_are_too_few_eval_points(tmp_path, capsys):
    """The 20-epoch probe (2026-08-18) had 4 eval points and got a confident "CONVERGED" -- the
    exact opposite of the truth. Below MIN_EVAL_POINTS the reader must decline to call it."""
    rd.main(["--dir", str(_dump(tmp_path, shape="flat", n_eval=4)), "--no-figure"])
    out = capsys.readouterr().out
    assert "WITHHELD" in out
    assert "CONVERGED" not in out


def test_a_still_falling_train_loss_blocks_a_converged_call(tmp_path, capsys):
    """The second guard. A flat-looking eval curve means nothing while the TRAIN loss is still
    descending -- that is a short run, not a converged one."""
    rd.main(["--dir", str(_dump(tmp_path, shape="flat", falling_loss=True)), "--no-figure"])
    out = capsys.readouterr().out
    assert "TRAIN LOSS IS STILL FALLING" in out
    assert "CONVERGED" not in out


def test_a_flat_curve_reads_as_converged(tmp_path, capsys):
    rd.main(["--dir", str(_dump(tmp_path, shape="flat")), "--no-figure"])
    assert "CONVERGED" in capsys.readouterr().out


def test_a_rising_tail_reads_as_overfitting(tmp_path, capsys):
    rd.main(["--dir", str(_dump(tmp_path, shape="overfit")), "--no-figure"])
    out = capsys.readouterr().out
    assert "OVERFITTING" in out
    assert "UNDERFIT" not in out and "CONVERGED" not in out


# --- the discipline the reader must not let a table imply -------------------------------------
def test_a_validation_curve_is_reported_as_selectable(tmp_path, capsys):
    rd.main(["--dir", str(_dump(tmp_path, eval_split="validation")), "--no-figure"])
    out = capsys.readouterr().out
    assert "epoch curve scored : VALIDATION" in out
    assert "reportable configuration" in out


def test_a_test_curve_is_flagged_as_diagnostic_only(tmp_path, capsys):
    """The failure this guards: a run without a validation block produces the same-looking table,
    and a reader who selects an epoch from it reports a biased number."""
    rd.main(["--dir", str(_dump(tmp_path, eval_split="test")), "--no-figure"])
    out = capsys.readouterr().out
    assert "epoch curve scored : TEST" in out
    assert "DIAGNOSTIC ONLY" in out
    assert "optimistically biased" in out


# --- the three rules, enforced in code --------------------------------------------------------
def test_baselines_are_scored_on_one_common_mask(tmp_path, capsys):
    """Arms cold-start at different rows; scoring each on its own coverage compares different
    populations. The printed n must be the intersection, strictly smaller than the full holdout."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("BASELINES"))
    n_common = int(line.split("n=")[1].split()[0].replace(",", ""))
    assert 0 < n_common < N_TEST


def test_the_matched_freshness_reference_is_the_yardstick(tmp_path, capsys):
    """blocked_level must be present and named as the reference; a fixed rolling mean is context
    only, because it is fresher or staler than any actual refit."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    assert "blocked_level" in out
    assert "Beating a staler baseline is not skill" in out
    assert "rolling_mean(w=" in out


def test_windows_are_reported_in_wall_clock_minutes(tmp_path, capsys):
    """A row count is not a time window -- the check that would have caught the dead claim."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    assert "a window is not a time" in out
    assert "min" in out.split("a window is not a time")[1]


def test_significance_requires_every_block_size(tmp_path, capsys):
    """A claim must clear zero at 200, 500 AND 1000 -- the rule is fixed here, not after the
    numbers are visible."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    for block in (200, 500, 1000):
        assert f"\n  {block:>7} " in out
    assert "VERDICT:" in out


def test_the_era_split_finds_both_eras(tmp_path, capsys):
    """Era 0 is the only uncensored slice, so it is never pooled away. The fixture plants a 45-day
    gap; the reader must report two eras."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    era_block = out.split("ERA SPLIT")[1]
    assert "era 0" in era_block and "era 1" in era_block


def test_cap_sensitivity_includes_the_historical_fence(tmp_path, capsys):
    """0.859267 mJ is the fence prep used to apply. Keeping it in the grid means the historical
    censoring stays reproducible from raw dumps."""
    rd.main(["--dir", str(_dump(tmp_path)), "--no-figure"])
    out = capsys.readouterr().out
    assert "0.859267" in out and "the old prep fence" in out


# --- the figure -------------------------------------------------------------------------------
def test_the_figure_renders(tmp_path):
    """Rendered into tmp_path, never the repo's graphics tree."""
    root = _dump(tmp_path)
    out = tmp_path / "fig" / "epoch_sweep.pdf"
    rd.main(["--dir", str(root), "--out", str(out)])
    assert out.is_file() and out.stat().st_size > 0


# --- a dump read somewhere other than where it was written ------------------------------------
def test_a_dump_moved_off_the_cluster_still_loads(tmp_path, capsys):
    """THE REGRESSION. A cluster run records ABSOLUTE cluster paths in its manifest. After an
    rsync to a laptop none of those paths exist, so every artifact takes the resolve-by-name
    fallback -- including the ``scalars`` entry, which has a path but NO ``name`` key. That raised
    ``KeyError: 'name'`` and made every off-cluster dump unreadable, which is every dump anyone
    reads without ssh. Reproduced against the real 10,000-epoch sase manifest shape.
    """
    root = _dump(tmp_path)
    manifest_path = root / "train" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    # Rewrite exactly as the cluster wrote it: absolute paths under a directory that is not here.
    for art in manifest["artifacts"]:
        art["path"] = f"/sdf/group/cds/nowhere/{Path(art['path']).name}"
    assert any("name" not in art for art in manifest["artifacts"]), (
        "fixture no longer reproduces the bug: every artifact has a name"
    )
    manifest_path.write_text(json.dumps(manifest))

    assert rd.main(["--dir", str(root), "--no-figure"]) == 0
    out = capsys.readouterr().out
    assert "BASELINES" in out and "LEARNING CURVE" in out


def test_the_nameless_scalars_artifact_is_skipped_not_read(tmp_path):
    """It carries no name and its content is already loaded from scalars.json, so it must never
    reach the series/table branches."""
    root = _dump(tmp_path)
    dump = rd.load_dump(root)
    assert "scalars" not in dump["series"]
    assert "scalars" not in dump["tables"]
    assert dump["series"]["train_loss"].size == N_EPOCHS
