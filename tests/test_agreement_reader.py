"""Agreement plots regenerated from a dump, driven against both dump shapes.

WHY. The arm-B driver's own plotting had two bugs on 2026-08-19 -- it stemmed both cells'
filenames on the shared ``all`` head so one figure overwrote the other, and it labelled scaled
values as mJ. Runs already on disk are not worth repeating for that, so the fix is a reader that
rebuilds the figures from the per-row residuals. That only works if the reader handles BOTH dump
shapes, which is what these tests pin.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from conftest import load_script  # noqa: E402

from xfel.measure import FileRunRecorder, Measurements  # noqa: E402

rd = load_script("plot_agreement", module_name="_agreement_reader")

N = 400


def _residuals(seed: int = 0, *, physical: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.abs(np.cumsum(rng.normal(0, 0.02, N)) + 1.0)
    p = y + rng.normal(0, 0.05, N)
    idx = pd.DatetimeIndex(
        pd.date_range("2026-02-01", periods=N, freq="1min", tz="UTC"), name="timestamp"
    )
    if physical:  # arm-B shape: BOTH unit systems present
        return pd.DataFrame(
            {
                "y_true_mJ": y,
                "y_pred_mJ": p,
                "residual_mJ": p - y,
                "y_true_scaled": y / 10.0,
                "y_pred_scaled": p / 10.0,
            },
            index=idx,
        )
    return pd.DataFrame({"y_true": y, "y_pred": p, "residual": p - y}, index=idx)


def _dump(tmp_path, *, arm_b: bool):
    tables = (
        {
            "residuals__sase__SXR__SC": _residuals(0, physical=True),
            "residuals__xleap__SXR__SC": _residuals(1, physical=True),
        }
        if arm_b
        else {"holdout_residuals": _residuals(0, physical=False)}
    )
    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            scalars={"n_test": N},
            tables=tables,
            provenance={"target_pv": "EM1K0:GMD:HPS:milliJoulesPerPulse", "units": "mJ"},
        )
    )
    return tmp_path


# --- both dump shapes -------------------------------------------------------------------------
def test_an_arm_b_dump_yields_one_pair_per_cell(tmp_path, capsys):
    """The regression the reader exists for: TWO cells, so FOUR files -- not one pair with the
    second cell silently overwriting the first."""
    rd.main(["--dir", str(_dump(tmp_path, arm_b=True))])
    written = sorted(p.name for p in (tmp_path / "agreement").glob("*.png"))
    assert written == [
        "sase__SXR__SC_agreement_parity.png",
        "sase__SXR__SC_agreement_timeseries.png",
        "xleap__SXR__SC_agreement_parity.png",
        "xleap__SXR__SC_agreement_timeseries.png",
    ]
    assert all(p.stat().st_size > 0 for p in (tmp_path / "agreement").glob("*.png"))


def test_a_single_cell_dump_also_renders(tmp_path):
    """The other shape: ``holdout_residuals`` with plain ``y_true``/``y_pred``."""
    rd.main(["--dir", str(_dump(tmp_path, arm_b=False))])
    written = sorted(p.name for p in (tmp_path / "agreement").glob("*.png"))
    assert len(written) == 2


# --- units ------------------------------------------------------------------------------------
def test_the_physical_columns_win_when_both_systems_are_present(tmp_path, capsys):
    """DERIVED, and it is the second bug. An arm-B table carries y_true_mJ AND y_true_scaled;
    plotting the scaled column under an mJ axis label is the unit mismatch CLAUDE.md names, and it
    is far harder to spot in a figure than in a table."""
    rd.main(["--dir", str(_dump(tmp_path, arm_b=True))])
    out = capsys.readouterr().out
    assert "[y_true_mJ / y_pred_mJ]" in out
    assert "y_true_scaled" not in out


def test_a_table_with_no_known_column_pair_raises(tmp_path):
    """A silent skip would produce an empty output directory that looks like a clean run."""
    FileRunRecorder(tmp_path).record(
        Measurements(
            stage="train",
            tables={"residuals__odd": pd.DataFrame({"a": [1.0], "b": [2.0]})},
            provenance={},
        )
    )
    with pytest.raises(KeyError, match="no known truth/prediction column pair"):
        rd.main(["--dir", str(tmp_path)])


def test_a_dump_with_no_residual_table_fails_loudly(tmp_path):
    """Exiting 0 with nothing rendered would read as 'no plots needed'."""
    FileRunRecorder(tmp_path).record(Measurements(stage="train", scalars={"n_test": 1}))
    with pytest.raises(SystemExit, match="no residual table"):
        rd.main(["--dir", str(tmp_path)])


# --- what it prints ---------------------------------------------------------------------------
def test_it_reports_n_span_and_metrics_per_cell(tmp_path, capsys):
    """Every figure needs its n and its slice beside it (invariant 8), not just a filename."""
    rd.main(["--dir", str(_dump(tmp_path, arm_b=True))])
    out = capsys.readouterr().out
    assert "sase|SXR|SC" in out and "xleap|SXR|SC" in out
    assert f"n={N:,}" in out
    assert "span" in out and "R2" in out and "RMSE" in out


def test_the_output_directory_is_overridable(tmp_path):
    """So a reader run cannot overwrite the training run's own plots dir by accident."""
    out = tmp_path / "elsewhere"
    rd.main(["--dir", str(_dump(tmp_path, arm_b=True)), "--out", str(out)])
    assert len(list(out.glob("*.png"))) == 4


# --- naming ------------------------------------------------------------------------------------
def test_a_single_cell_dump_is_named_from_provenance_not_the_table_name(tmp_path, capsys):
    """A single-cell dump's one table is ``holdout_residuals``, which encodes no cell. Titling the
    figure from that name produced ``holdout_residuals -- parity`` beside the training run's own
    ``sase|SXR|SC`` figure of the SAME rows, so the pair read as two different things."""
    root = _dump(tmp_path, arm_b=False)
    doc = json.loads((root / "train" / "scalars.json").read_text())
    doc["provenance"]["cell"] = "sase|SXR|SC"
    (root / "train" / "scalars.json").write_text(json.dumps(doc))

    rd.main(["--dir", str(root)])
    written = sorted(p.name for p in (root / "agreement").glob("*.png"))
    assert written == [
        "sase__SXR__SC_agreement_parity.png",
        "sase__SXR__SC_agreement_timeseries.png",
    ]
    assert "sase|SXR|SC" in capsys.readouterr().out


def test_it_falls_back_to_the_table_name_when_provenance_has_no_cell(tmp_path):
    """Never invent a cell. An unlabelled table stays unlabelled rather than borrowing one."""
    rd.main(["--dir", str(_dump(tmp_path, arm_b=False))])
    written = sorted(p.name for p in (tmp_path / "agreement").glob("*.png"))
    assert written == [
        "holdout_residuals_agreement_parity.png",
        "holdout_residuals_agreement_timeseries.png",
    ]


def test_an_arm_b_table_name_still_wins_over_provenance(tmp_path):
    """The per-cell tables encode their own cell; a single provenance.cell would flatten both
    onto one name and reintroduce the overwrite this reader exists to fix."""
    root = _dump(tmp_path, arm_b=True)
    doc = json.loads((root / "train" / "scalars.json").read_text())
    doc["provenance"]["cell"] = "wrong|CELL|X"
    (root / "train" / "scalars.json").write_text(json.dumps(doc))

    rd.main(["--dir", str(root)])
    written = sorted(p.name for p in (root / "agreement").glob("*.png"))
    assert len(written) == 4
    assert not any("wrong" in n for n in written)
