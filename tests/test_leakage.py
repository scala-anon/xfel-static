"""Leakage invariants for the shared prep phase (audit §4.2).

The property under test: NOTHING FIT BEFORE THE SPLIT MAY SEE POST-SPLIT ROWS. Concretely, run
``prepare_cells`` twice -- once on a clean frame, once on the same frame with its holdout block
replaced by garbage -- and everything prep *fits* (the surviving feature set, the Tukey fences,
both scalers, hence every value a model trains on) must be identical. The target winsorization
that invalidated the whole-holdout numbers, and U1 (feature selection fit on train+holdout),
would both have failed this file on day one.

The frame is engineered so the failure is deterministic, not probabilistic: one feature carries
train-block outliers the Tukey clip genuinely bites (so fence movement is visible in the train
values), and the garbage block is extreme enough to move every combined-fit statistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.preprocess.features import TARGET, feature_list
from xfel.preprocess.prepare import prepare_cells

_FEATS = feature_list("HXR")[:6]
_SPIKY = feature_list("HXR")[6]  # carries train-block outliers so the Tukey clip bites
_CELL = Cell(mode="sase", line="HXR", machine="NC")
_TEST_FRACTION = 0.2


def _cfg(*extra_overrides: str):
    _meta, cfg = load_recipe(
        "sase_hxr",
        overrides=[
            f"data.test_fraction={_TEST_FRACTION}",
            "data.split_embargo=0s",
            *extra_overrides,
        ],
    )
    return cfg


def _leakage_frame(n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-07-01", periods=n, freq="1min", tz="US/Pacific")
    data = {pv: rng.normal(size=n) for pv in _FEATS}
    spiky = rng.normal(size=n)
    spiky[100:110] = 50.0  # far outside any Tukey fence -> these train rows get clipped
    data[_SPIKY] = spiky
    target = np.abs(rng.normal(loc=1.0, scale=0.3, size=n))
    target[200:205] = 30.0  # train-block target outliers: the target clip bites too
    data[TARGET] = target
    frame = pd.DataFrame(data, index=idx)
    frame["primary_class"] = "sase"
    frame["line"] = "HXR"
    frame["machine"] = "NC"
    return frame


def _garble_holdout(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace the holdout block (last ``test_fraction`` by time) with garbage values."""
    out = frame.copy()
    cut = int(round(len(out) * (1.0 - _TEST_FRACTION)))
    rng = np.random.default_rng(99)
    cols = [*_FEATS, _SPIKY, TARGET]
    garbage = rng.normal(loc=1e6, scale=1e6, size=(len(out) - cut, len(cols)))
    out.iloc[cut:, [out.columns.get_loc(c) for c in cols]] = garbage
    return out


def test_feature_selection_ignores_the_holdout_block():
    # U1, fixed: with fit_selection_on_train the surviving feature set cannot be informed by
    # holdout data. (With the default combined fit this test fails -- that historical behaviour
    # stays only because the golden pins it.)
    cfg = _cfg("data.fit_selection_on_train=true")
    prepared_clean = prepare_cells(_leakage_frame(), [_CELL], cfg)
    prepared_garbled = prepare_cells(_garble_holdout(_leakage_frame()), [_CELL], cfg)
    assert prepared_clean.input_cols == prepared_garbled.input_cols


def test_the_shipped_default_does_not_leak():
    """The DEFAULT config must satisfy CLAUDE.md invariant 2 -- not merely be able to.

    Until 2026-08-18 this test asserted the OPPOSITE: it documented that the shipped default
    was the historical combined fit, i.e. leaky, kept that way to preserve a continual-learning
    experiment's pinned numbers. That experiment no longer lives in this repo, the defaults were
    flipped to train-only, and this test was inverted to guard the invariant instead of excusing
    its absence. Verified free at the time of the flip: the golden ablation RMSEs were byte-
    identical either way.

    Garbling the holdout must not change which columns survive curation. If it does, the feature
    set was chosen using rows the model is not allowed to see.
    """
    cfg = _cfg()
    prepared_clean = prepare_cells(_leakage_frame(), [_CELL], cfg)
    prepared_garbled = prepare_cells(_garble_holdout(_leakage_frame()), [_CELL], cfg)
    assert prepared_clean.input_cols == prepared_garbled.input_cols
    assert prepared_clean.curation_report["selection_fit_on"] == "train"
    assert prepared_clean.curation_report["fences_fit_on"] == "train"


def test_fitted_prep_ignores_the_holdout_block():
    # U1 + U2, fixed: with both fit-on-train knobs on, nothing prep fits -- the feature set, the
    # Tukey fences, both scalers, hence every value the model trains on -- can see holdout rows.
    cfg = _cfg(
        "data.fit_selection_on_train=true",
        "data.fit_fences_on_train=true",
        "data.cell_safe_fit_block=true",
    )
    prepared_clean = prepare_cells(_leakage_frame(), [_CELL], cfg)
    prepared_garbled = prepare_cells(_garble_holdout(_leakage_frame()), [_CELL], cfg)

    assert prepared_clean.input_cols == prepared_garbled.input_cols
    # Every fitted scaler parameter is unchanged...
    for attr in ("offset", "scale"):
        np.testing.assert_array_equal(
            getattr(prepared_clean.target_scaler, attr),
            getattr(prepared_garbled.target_scaler, attr),
        )
    # ...and so is every value the model trains on (covers the input scaler and the fences).
    train_clean, _ = prepared_clean.per_cell_frames[_CELL]
    train_garbled, _ = prepared_garbled.per_cell_frames[_CELL]
    pd.testing.assert_frame_equal(train_clean, train_garbled)


# --- Multi-cell: the residual leak the single-cell tests above cannot see -------------------
# prepare_cells fits selection/fences/scalers on the earliest (1 - test_fraction) of the UNION
# frame, but splits PER CELL by each cell's own row count. Those boundaries differ whenever the
# cells deliver at different densities, so a sparse cell's holdout can sit INSIDE the union's fit
# block. On the real corpus this is not hypothetical: sase train + xleap train = 1,306,407 rows
# against a union cut at ~1,306,645, so the fit block runs to ~2025-12-04 while xleap's holdout
# starts ~2025-10-30 -- the whole of xleap era 0, the uncensored slice the surviving positive
# claim rests on, is inside the block prep fits on.
_SPARSE_CELL = Cell(mode="xleap", line="HXR", machine="NC")


def _two_cell_frame(n: int = 1000, n_sparse: int = 200) -> pd.DataFrame:
    """Union frame where the sparse cell delivers only EARLY -- the real cells' shape."""
    frame = _leakage_frame(n)
    modes = np.array(["sase"] * n, dtype=object)
    modes[:n_sparse] = "xleap"  # sparse cell occupies the earliest rows, as xleap does
    frame["primary_class"] = modes
    return frame


def _garble_cell_holdout(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Garble the last ``test_fraction`` of ONE cell's rows -- that cell's own holdout."""
    out = frame.copy()
    rows = np.flatnonzero((out["primary_class"] == mode).to_numpy())
    cut = int(round(len(rows) * (1.0 - _TEST_FRACTION)))
    victims = rows[cut:]
    rng = np.random.default_rng(101)
    cols = [*_FEATS, _SPIKY, TARGET]
    # Moderate, not annihilating: enough to move Tukey fences and scaler statistics, but not so
    # extreme that curation drops every column -- which would mask the precise failure behind a
    # generic "no features survived" error, a cruder demonstration of the same leak.
    garbage = rng.normal(loc=25.0, scale=5.0, size=(len(victims), len(cols)))
    out.iloc[victims, [out.columns.get_loc(c) for c in cols]] = garbage
    return out


def test_sparse_cell_holdout_stays_out_of_the_fit_block():
    """The invariant must hold for EVERY cell, not just the one that sets the union boundary."""
    cfg = _cfg(
        "data.fit_selection_on_train=true",
        "data.fit_fences_on_train=true",
        "data.cell_safe_fit_block=true",
    )
    cells = [_CELL, _SPARSE_CELL]
    clean = prepare_cells(_two_cell_frame(), cells, cfg)
    garbled = prepare_cells(_garble_cell_holdout(_two_cell_frame(), "xleap"), cells, cfg)

    assert clean.input_cols == garbled.input_cols
    for attr in ("offset", "scale"):
        np.testing.assert_array_equal(
            getattr(clean.target_scaler, attr), getattr(garbled.target_scaler, attr)
        )
    # The DENSE cell's training values must be untouched by garbage that lives only in the
    # SPARSE cell's holdout -- if they move, that holdout reached the shared fit.
    pd.testing.assert_frame_equal(
        clean.per_cell_frames[_CELL][0], garbled.per_cell_frames[_CELL][0]
    )
