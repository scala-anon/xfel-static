"""The raw-target reader's significance verdict must not contradict its own parenthetical.

WHY THIS EXISTS. ``significance`` prints one line per slice, of the form

    VERDICT [era0]: does NOT clearly beat matched-freshness history (<why>)

and ``<why>`` used to be the FIXED string "CI excludes zero at every block size". So a negative
result printed as *"does NOT clearly beat ... (CI excludes zero at every block size)"* -- a verdict
and its justification saying opposite things, in a results printout, which is exactly the line a
reader skims and quotes. Nothing numeric was wrong; the sentence was. That is a class of defect a
numeric golden test cannot see, so it gets its own test.

The rule itself is the job spec's and is not up for adjudication after the fact: "clearly beats"
means the 95% CI excludes zero at EVERY block size in {200, 500, 1000}. These tests pin that the
verdict tracks the CIs, that the parenthetical tracks the verdict, and that a partial failure NAMES
the blocks that failed rather than hiding behind a generic phrase.

Synthetic arrays only -- no dumps, no corpus, no cluster.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from conftest import load_script

pytest.importorskip("matplotlib")

N_ROWS = 4000


def _load_reader() -> Any:
    return load_script("plot_class_vs_cadence_raw", module_name="_cvc_raw_verdict")


def _series(n: int = N_ROWS) -> np.ndarray:
    """A slowly drifting level plus shot noise -- enough structure that a level-hold is a real
    reference, enough noise that it is not a perfect one."""
    rng = np.random.default_rng(11)
    level = 0.3 + 0.15 * np.sin(np.arange(n) / 400.0)
    return np.abs(level + rng.normal(0.0, 0.05, n))


def _masks(n: int = N_ROWS, era0_rows: int = 2000) -> dict[str, np.ndarray]:
    era0 = np.zeros(n, bool)
    era0[:era0_rows] = True
    return {"all": np.ones(n, bool), "era0": era0, "post": ~era0}


def _arm_name(reader: Any) -> str:
    return f"gbt_w{reader.WINDOW}_r{reader.REFIT_EVERY}_s42"


def _run(reader: Any, pred: np.ndarray, y: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    return reader.significance("sase", y, {_arm_name(reader): pred}, masks)


# --- the two clean outcomes ---------------------------------------------------
def test_a_winning_arm_says_clearly_beats_and_justifies_it(capsys: pytest.CaptureFixture) -> None:
    reader = _load_reader()
    y = _series()
    rng = np.random.default_rng(3)
    out = _run(reader, y + rng.normal(0.0, 0.002, len(y)), y, _masks())
    text = capsys.readouterr().out

    assert out["verdict_all"] is True
    assert out["verdict_era0"] is True
    assert "CLEARLY BEATS matched-freshness history (CI excludes zero at every block size)" in text


def test_a_losing_arm_never_prints_the_winning_parenthetical(
    capsys: pytest.CaptureFixture,
) -> None:
    """The exact defect: a NEGATIVE verdict carrying "CI excludes zero at every block size"."""
    reader = _load_reader()
    y = _series()
    rng = np.random.default_rng(5)
    out = _run(reader, rng.permutation(y) + rng.normal(0.0, 0.3, len(y)), y, _masks())
    text = capsys.readouterr().out

    assert out["verdict_all"] is False
    assert out["verdict_era0"] is False
    assert "does NOT clearly beat" in text
    assert "CI excludes zero at every block size" not in text, (
        "a losing arm printed the winning justification -- the parenthetical is not tracking the "
        "verdict, which is a self-contradiction sitting in a results printout"
    )
    for slice_name in ("all", "era0"):
        assert f"VERDICT [{slice_name}]: does NOT clearly beat" in text


def test_a_losing_arm_names_the_blocks_that_failed(capsys: pytest.CaptureFixture) -> None:
    """ "It failed" is not actionable; WHICH block sizes failed is what a reader needs."""
    reader = _load_reader()
    y = _series()
    rng = np.random.default_rng(5)
    _run(reader, rng.permutation(y) + rng.normal(0.0, 0.3, len(y)), y, _masks())
    text = capsys.readouterr().out
    assert "CI includes zero at block 200, 500, 1000" in text


# --- the mixed outcome, which is where a fixed string does the most damage -----
def test_a_partial_pass_is_reported_as_a_failure_naming_only_the_failing_block(
    capsys: pytest.CaptureFixture,
) -> None:
    """An era short enough that block=1000 cannot be resampled must fail AT THAT BLOCK ONLY.

    This is the realistic mixed case on a sparse cell: era 0 has a few thousand rows, the arm cold
    starts through the first window, and the largest block runs out of data. The rule is 'every
    block size', so the verdict is still negative -- but the reason must point at the one block
    that could not be scored, not at all three.
    """
    reader = _load_reader()
    y = _series()
    rng = np.random.default_rng(3)
    # era 0 = 1,400 rows, of which the first 500 are the blocked level's cold start -> 900 scored.
    out = _run(reader, y + rng.normal(0.0, 0.002, len(y)), y, _masks(era0_rows=1400))
    text = capsys.readouterr().out

    assert out["era0_b1000"]["n"] == 900
    assert not np.isfinite(out["era0_b1000"]["lo"]), "block 1000 cannot be scored on 900 rows"
    assert out["verdict_era0"] is False
    assert out["verdict_all"] is True
    assert "VERDICT [era0]: does NOT clearly beat" in text
    assert "CI includes zero at block 1000" in text
    assert "CI includes zero at block 200" not in text


def test_the_verdict_is_the_conjunction_over_every_block_size() -> None:
    """No block may be dropped from the rule after the fact -- it was fixed before the run."""
    reader = _load_reader()
    y = _series()
    rng = np.random.default_rng(3)
    out = _run(reader, y + rng.normal(0.0, 0.002, len(y)), y, _masks(era0_rows=1400))
    for slice_name in ("all", "era0"):
        cis = [out[f"{slice_name}_b{b}"] for b in (200, 500, 1000)]
        expected = all(np.isfinite(c["lo"]) and c["lo"] > 0 for c in cis)
        assert out[f"verdict_{slice_name}"] is expected


def test_a_missing_arm_returns_nothing_rather_than_asserting_a_verdict() -> None:
    """The taper run dumps three arms; a reader pointed at a partial dump must stay silent."""
    reader = _load_reader()
    assert (
        reader.significance("sase", _series(), {"mlp_tuned_w500_r200_s42": _series()}, _masks())
        == {}
    )
