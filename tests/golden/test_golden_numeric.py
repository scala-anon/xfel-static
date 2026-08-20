"""Golden numeric regression guard for the static pipeline.

The static results rest on an exact chain of RNG usage, single-scaler-on-earliest-block
fit, per-cell ``TimeBasedSplit``, and the joint trainer's epoch-seeded batch interleave.
Any refactor that reorders those silently moves the numbers. This test pins the exact
per-arm RMSEs the current code emits on the synthetic HXR fixture (CPU, deterministic --
verified stable across runs and thread counts) so a numeric drift fails loudly instead
of shipping.

If a value here changes, you changed numerics -- stop and investigate before
touching the golden. Do NOT relax the tolerance to make it pass.

Fixture + config mirror ``tests/test_ablation.py`` so the golden exercises the real
``run_ablation_multiseed`` path, not a reduced stand-in.

HISTORY: this file also pinned ``compare_regimes`` diagonal RMSEs (frozen / mode-blind /
mode-aware) until the 2026-08-18 static conversion removed the continual-learning subtree.
That test was deleted because the code under test no longer exists -- it was NOT rebaselined.
The ablation pins below are byte-identical to their pre-conversion values.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # skip where the [model] extra is absent

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import xfel.train.ablation.run as ar  # noqa: E402
from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402

_FEATS = feature_list("HXR")[:6]

# --- frozen golden values --------------------------------------------------------
# per-cell (arm A = per-cell heads, arm B = mode-as-feature) RMSE over seeds 42,43
_GOLDEN_ABLATION = {
    "sase|HXR|NC": {
        "arm_a": [0.30898143412817697, 0.36451487910348773],
        "arm_b": [0.7101960891913784, 1.1219690539742992],
    },
    "xleap|HXR|NC": {
        "arm_a": [4.6364268300103815, 3.887119759946468],
        "arm_b": [4.275966482572638, 1.7197152979795831],
    },
}


def _labeled_frame(n_block: int = 60, n_cycles: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows: list[list[float]] = []
    modes: list[str] = []
    idx: list[pd.Timestamp] = []
    t0 = pd.Timestamp("2024-07-01 00:00:00", tz="US/Pacific")
    minute = 0
    for _cycle in range(n_cycles):
        for mode, offset in (("sase", 0.0), ("xleap", 5.0)):
            for _ in range(n_block):
                feats = rng.normal(size=len(_FEATS))
                target = abs(rng.normal(loc=offset + 1.0, scale=0.3))
                rows.append([*feats, target])
                modes.append(mode)
                idx.append(t0 + pd.Timedelta(minutes=minute))
                minute += 1
    frame = pd.DataFrame(rows, columns=[*_FEATS, TARGET], index=pd.DatetimeIndex(idx))
    frame["primary_class"] = modes
    frame["line"] = "HXR"
    frame["machine"] = "NC"
    frame["delivered"] = True
    return frame


def _ablation_cfg():
    _meta, cfg = load_recipe(
        "sase_hxr",
        overrides=[
            "data.test_fraction=0.25",
            "data.split_embargo=0s",
            "training.batch_size=16",
            "training.learning_rate=0.01",
            "training.epochs=3",
            "model.trunk_dims=[8, 4]",
            "model.head_dims=[4]",
        ],
    )
    return cfg


def _ablation_prepared(cfg):
    from xfel.preprocess.datasets import select_cell_rows
    from xfel.preprocess.preprocessing import apply_scaler, fit_scaler, preprocess_pipeline
    from xfel.preprocess.split import TimeBasedSplit

    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    labeled = _labeled_frame()
    present = {c: select_cell_rows(labeled, c, "primary_class") for c in cells}
    combined = pd.concat(present.values()).sort_index()
    result = preprocess_pipeline(
        combined, candidate_inputs=feature_list("HXR"), output_cols=[TARGET], config=cfg.data
    )
    input_cols = list(result["input_cols"])
    clean = result["df"].sort_index()
    cut = int(round(len(clean) * (1.0 - cfg.data.test_fraction)))
    scaler = fit_scaler(clean.iloc[: max(cut, 1)], columns=input_cols, kind="standard")
    clean = apply_scaler(clean, scaler)
    splitter = TimeBasedSplit(test_fraction=cfg.data.test_fraction, embargo=cfg.data.split_embargo)
    keep = [*input_cols, TARGET]
    per_cell = {}
    for cell in cells:
        sub = select_cell_rows(clean, cell, "primary_class").sort_index()[keep]
        per_cell[cell] = splitter.split(sub, time_col=None)
    return ar.AblationData(
        per_cell_frames=per_cell,
        input_cols=tuple(input_cols),
        blind_cell=Cell("all", "HXR", "NC"),
        line="HXR",
        notes=(),
    )


def test_golden_ablation_rmse(monkeypatch):
    """run_ablation_multiseed per-cell arm RMSEs are unchanged bit-for-bit."""
    cfg = _ablation_cfg()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    prepared = _ablation_prepared(cfg)
    monkeypatch.setattr(
        ar, "_prepare_ablation_frames", lambda config, cells, calendar_csv, **_kw: prepared
    )

    result = ar.run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    for key, expected in _GOLDEN_ABLATION.items():
        r = result.per_cell[key]
        assert list(r.arm_a_rmse) == expected["arm_a"], (
            f"ablation {key} arm-A RMSE drifted: {list(r.arm_a_rmse)!r} != {expected['arm_a']!r}"
        )
        assert list(r.arm_b_rmse) == expected["arm_b"], (
            f"ablation {key} arm-B RMSE drifted: {list(r.arm_b_rmse)!r} != {expected['arm_b']!r}"
        )
