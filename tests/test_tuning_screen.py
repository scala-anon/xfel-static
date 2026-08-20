"""Unit tests for the D-7 tuning-screen reader.

WHY THESE EXIST. This reader's job is to RANK eight one-seed arms, and a screen that ranks wrongly
sends the one 20-cell confirm at the wrong knob -- a whole grid spent on a number that was never
there. Three things can make it rank wrongly, and each has a precedent in this project:

 1. **The pairing.** ``factor_effect`` differences a knob WITHIN (regime, start, cell). Acceptance
    and retrain counts both move strongly with stream start, so an unpaired average measures the
    start axis and reports it as a knob effect -- exactly the confound D-6b nearly shipped as a
    dose-response (pooled corr +0.31..+0.48, within-start -0.30/+0.04). The pairing test below is
    built so an unpaired implementation cannot pass it.
 2. **The integrity check.** The control arm (ws0, bo0) must reproduce the gated grid it was
    derived from; if the appended fourth ``mode-flag`` regime perturbed the registered three, every
    comparison in the screen is contaminated. This must be reported, never silently skipped.
 3. **Missing trace fields.** ``frozen`` never retrains, so it has no gate decisions at all. A
    reader that divides by zero or indexes a missing key dies on the arm that is always present.

Everything runs against synthetic ``gamma_grid_result.json`` files with the real schema; no run
outputs, no cluster.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("matplotlib")

from conftest import load_script  # noqa: E402

CELLS = ("sase|SXR|SC", "xleap|SXR|SC")
REGIMES = ("frozen", "mode-blind", "mode-aware", "mode-flag")


def _load_reader() -> Any:
    return load_script("plot_tuning_screen", module_name="_tuning_screen")


def _regime(
    sase: float,
    xleap: float,
    *,
    drift: int = 10,
    accepted: list[bool] | None = None,
) -> dict:
    return {
        "diagonal": {CELLS[0]: sase, CELLS[1]: xleap},
        "n_retrains": len(accepted or []),
        "trace": {
            "drift_windows": list(range(drift)),
            "selection_accepted": list(accepted or []),
        },
    }


def _write_cell(
    root: Path,
    name: str,
    regimes: dict[str, dict],
    *,
    filename: str = "gamma_grid_result.json",
) -> Path:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(json.dumps({"grid_cells": [{"seed": 0, "regimes": regimes}]}))
    return path


def _uniform_regimes(value: float) -> dict[str, dict]:
    return {regime: _regime(value, value + 0.1) for regime in REGIMES}


def _tune_dir(tmp_path: Path) -> Path:
    """A complete 2x2 x 2-start design with flat, distinguishable values."""
    root = tmp_path / "tune"
    for ws in (0, 20000):
        for bo in (0, 3):
            for start in ("0", "0.5"):
                _write_cell(root, f"ws{ws}_bo{bo}_f{start}", _uniform_regimes(0.3))
    return root


# --- load_arms ----------------------------------------------------------------
def test_load_arms_parses_the_directory_name(tmp_path: Path) -> None:
    """The knobs live in the PATH, not in the JSON -- the sbatch encodes them there and nowhere
    else, so a parse slip silently relabels every arm."""
    reader = _load_reader()
    arms = reader.load_arms(_tune_dir(tmp_path))
    assert len(arms) == 8
    assert {a.knobs for a in arms} == {(0, 0), (0, 3), (20000, 0), (20000, 3)}
    assert {a.start for a in arms} == {0.0, 0.5}


def test_arm_label_abbreviates_the_warm_start_quota(tmp_path: Path) -> None:
    reader = _load_reader()
    arms = {a.knobs: a for a in reader.load_arms(_tune_dir(tmp_path))}
    assert arms[(0, 0)].label == "ws0/bo0"
    assert arms[(20000, 3)].label == "ws20k/bo3"


def test_load_arms_skips_malformed_directory_names(tmp_path: Path) -> None:
    """Scratch and half-written task dirs share the tune root; they must be skipped, not parsed.

    Silently mis-parsing one would put an arm at the wrong point of the 2x2, which shows up as a
    knob effect rather than as an error.
    """
    reader = _load_reader()
    root = _tune_dir(tmp_path)
    for junk in ("wsX_bo0_f0", "ws0_bo_f0", "ws0_bo3_fLATE", "ws20000_bo0_f0_retry2"):
        _write_cell(root, junk, _uniform_regimes(9.9))
    arms = reader.load_arms(root)
    assert len(arms) == 8, [a.label for a in arms]
    assert all(a.regimes["frozen"]["diagonal"][CELLS[0]] == 0.3 for a in arms)


def test_load_arms_on_an_empty_directory_returns_nothing(tmp_path: Path) -> None:
    """main() turns this into a SystemExit with the directory name, which is the useful failure."""
    reader = _load_reader()
    empty = tmp_path / "nothing"
    empty.mkdir()
    assert reader.load_arms(empty) == []


# --- acceptance ---------------------------------------------------------------
def test_acceptance_of_an_empty_trace_is_nan_not_a_crash() -> None:
    """``frozen`` never retrains, so its gate trace is empty on EVERY arm in the screen.

    A mean over an empty list is a ZeroDivisionError / RuntimeWarning, and the table prints frozen
    first -- so getting this wrong takes out the whole readout, not one cell of it.
    """
    reader = _load_reader()
    for trace in ({"selection_accepted": []}, {"selection_accepted": None}, {}):
        n, rate = reader.acceptance({"trace": trace})
        assert n == 0
        assert rate != rate, "an absent gate must report NaN, not 0.0 -- 0% acceptance is a claim"


def test_acceptance_counts_decisions_and_averages_them() -> None:
    reader = _load_reader()
    n, rate = reader.acceptance({"trace": {"selection_accepted": [True, False, False, False]}})
    assert (n, rate) == (4, 0.25)


# --- factor_effect: the pairing is the point ----------------------------------
def _paired_tune_dir(tmp_path: Path, *, ws_effect: float, start_offset: float) -> Path:
    """A design where the KNOB effect and the START effect point in opposite directions.

    Levels are ``base(regime, cell) + start_offset*start + ws_effect*[ws on]``. The knob effect is
    identical everywhere by construction, so a correctly paired reader returns exactly
    ``ws_effect`` for every one of its deltas no matter how large the start term is.
    """
    root = tmp_path / "paired"
    base = {"frozen": 0.10, "mode-blind": 0.40, "mode-aware": 0.55, "mode-flag": 0.25}
    for ws in (0, 20000):
        for bo in (0, 3):
            for start in (0.0, 0.5):
                regimes = {}
                for regime, level in base.items():
                    value = level + start_offset * start + (ws_effect if ws else 0.0)
                    regimes[regime] = _regime(value, value + 0.07)
                _write_cell(root, f"ws{ws}_bo{bo}_f{start:g}", regimes)
    return root


def test_factor_effect_pairs_within_regime_start_and_cell(tmp_path: Path) -> None:
    """The knob must be differenced against its OWN (regime, start, cell), not against a pool.

    Here the stream-start term is 40x the knob term and has the opposite sign. Any implementation
    that averages across starts reports roughly +0.5 (the start axis) instead of the true -0.012;
    a correctly paired one returns -0.012 exactly, for all 24 deltas.
    """
    reader = _load_reader()
    arms = reader.load_arms(_paired_tune_dir(tmp_path, ws_effect=-0.012, start_offset=+1.0))
    effects = reader.factor_effect(arms, "warm_start_rows")

    pooled = [value for values in effects.values() for value in values]
    assert len(pooled) == 24, "2 starts x 2 cells x 2 backoff levels x 3 adaptive regimes"
    for value in pooled:
        assert value == pytest.approx(-0.012, abs=1e-12), (
            f"knob delta {value:+.4f} is contaminated by the stream-start axis -- the deltas are "
            "not paired within (regime, start, cell)"
        )


def test_factor_effect_holds_the_other_knob_fixed(tmp_path: Path) -> None:
    """The 2x2's other axis must be held, or the 'effect' is a mixture of both knobs.

    ``reject_backoff`` is given a large effect here; measuring ``warm_start_rows`` must be blind
    to it, which it can only be if each delta compares ws-on to ws-off at the SAME backoff.
    """
    reader = _load_reader()
    root = tmp_path / "bo"
    for ws in (0, 20000):
        for bo in (0, 3):
            for start in (0.0, 0.5):
                value = 0.30 + (0.5 if bo else 0.0) + (0.02 if ws else 0.0)
                _write_cell(
                    root,
                    f"ws{ws}_bo{bo}_f{start:g}",
                    {regime: _regime(value, value) for regime in REGIMES},
                )
    arms = reader.load_arms(root)
    ws_deltas = [v for vs in reader.factor_effect(arms, "warm_start_rows").values() for v in vs]
    bo_deltas = [v for vs in reader.factor_effect(arms, "reject_backoff").values() for v in vs]
    assert all(d == pytest.approx(0.02, abs=1e-12) for d in ws_deltas)
    assert all(d == pytest.approx(0.50, abs=1e-12) for d in bo_deltas)


def test_factor_effect_excludes_frozen(tmp_path: Path) -> None:
    """The gate can only touch regimes that retrain; a frozen 'knob effect' would be an artefact."""
    reader = _load_reader()
    effects = reader.factor_effect(reader.load_arms(_tune_dir(tmp_path)), "warm_start_rows")
    assert "frozen" not in effects
    assert set(effects) == set(reader.ADAPTIVE)


def test_factor_effect_drops_incomplete_pairs_rather_than_inventing_one(tmp_path: Path) -> None:
    """A preempted task leaves a hole in the 2x2. A hole must cost deltas, never fabricate them."""
    reader = _load_reader()
    root = _tune_dir(tmp_path)
    for path in (root / "ws20000_bo3_f0.5" / "gamma_grid_result.json",):
        path.unlink()
        path.parent.rmdir()
    arms = reader.load_arms(root)
    assert len(arms) == 7
    pooled = [v for vs in reader.factor_effect(arms, "warm_start_rows").values() for v in vs]
    assert len(pooled) == 18, "one missing task removes its 2 cells x 3 regimes worth of deltas"


def test_seed_spread_is_the_readability_floor() -> None:
    """A screen at one seed cannot resolve anything under the per-cell seed spread; pinned so the
    band on the figure and the verdict text cannot drift apart from the measured 0.03-0.05."""
    reader = _load_reader()
    assert reader.SEED_SPREAD == 0.05


# --- check_integrity ----------------------------------------------------------
def _select_dir(tmp_path: Path, values: dict[str, float]) -> Path:
    root = tmp_path / "select"
    for start in ("0", "0.5"):
        _write_cell(
            root,
            f"s0_f{start}",
            {regime: _regime(value, value + 0.1) for regime, value in values.items()},
        )
    return root


def test_check_integrity_passes_when_the_control_arm_reproduces_the_gated_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The appended fourth regime must not perturb the registered three -- byte-identical or bust."""
    reader = _load_reader()
    monkeypatch.setattr(
        reader,
        "SELECT",
        _select_dir(tmp_path, {"mode-blind": 0.3, "mode-aware": 0.3, "frozen": 0.3}),
    )
    lines = reader.check_integrity(reader.load_arms(_tune_dir(tmp_path)))
    assert len(lines) == 2, "one line per control-arm start"
    assert all("byte-identical" in line for line in lines)
    assert all("6 diagonals" in line for line in lines), "3 registered regimes x 2 cells"


def test_check_integrity_reports_a_difference_with_its_magnitude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A contaminated control arm invalidates every comparison in the screen, so it must SHOUT.

    'Approximately equal' is not the bar here: the two runs stream identical windows in identical
    order, so any nonzero difference means the appended regime changed the RNG or the batch order.
    """
    reader = _load_reader()
    monkeypatch.setattr(
        reader,
        "SELECT",
        _select_dir(tmp_path, {"mode-blind": 0.3, "mode-aware": 0.3, "frozen": 0.3 + 1e-9}),
    )
    lines = reader.check_integrity(reader.load_arms(_tune_dir(tmp_path)))
    assert all("DIFFERS by" in line for line in lines)
    assert all("byte-identical" not in line for line in lines)


def test_check_integrity_only_scores_the_control_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ws20k/bo3 is SUPPOSED to differ from the gated grid -- comparing it would be a false alarm."""
    reader = _load_reader()
    monkeypatch.setattr(
        reader,
        "SELECT",
        _select_dir(tmp_path, {"mode-blind": 0.3, "mode-aware": 0.3, "frozen": 0.3}),
    )
    root = _tune_dir(tmp_path)
    _write_cell(root, "ws20000_bo3_f0", _uniform_regimes(0.9))
    lines = reader.check_integrity(reader.load_arms(root))
    assert all("byte-identical" in line for line in lines)


def test_check_integrity_says_so_when_the_reference_cell_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing reference must read as SKIPPED, never as a pass -- silence here reads as green."""
    reader = _load_reader()
    monkeypatch.setattr(reader, "SELECT", tmp_path / "no-such-select")
    lines = reader.check_integrity(reader.load_arms(_tune_dir(tmp_path)))
    assert len(lines) == 2
    assert all("SKIPPED" in line for line in lines)


def test_check_integrity_tolerates_the_extra_regime_in_the_tune_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tune run has four regimes, the gated grid three. Iterate the REFERENCE, not the arm."""
    reader = _load_reader()
    monkeypatch.setattr(
        reader,
        "SELECT",
        _select_dir(tmp_path, {"mode-blind": 0.3, "mode-aware": 0.3, "frozen": 0.3}),
    )
    arms = reader.load_arms(_tune_dir(tmp_path))
    assert "mode-flag" in arms[0].regimes
    assert all("byte-identical" in line for line in reader.check_integrity(arms))
