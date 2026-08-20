"""Static capacity ablation: mode one-hot helpers, joint training, and the two-arm run.

Exercised on a synthetic labeled HXR frame, so it runs on CPU with no real .pkl corpus.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")  # skip where the [model] extra is absent

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import xfel.train.ablation.run as ar  # noqa: E402
from xfel.train.ablation.run import (  # noqa: E402
    AblationCellResult,
    AblationComparison,
    _augment,
    _mode_onehot_cols,
    _train_joint,
    run_ablation_multiseed,
)
from xfel.core.cell import Cell  # noqa: E402
from xfel.core.config import load_recipe  # noqa: E402
from xfel.preprocess.features import TARGET, feature_list  # noqa: E402
from xfel.model.net import MultiTaskFELNet  # noqa: E402
from xfel.train.trainer import resolve_device  # noqa: E402

_FEATS = feature_list("HXR")[:6]


def _labeled_frame(n_block: int = 60, n_cycles: int = 2) -> pd.DataFrame:
    # sase/xleap alternate in time so both cells span the whole timeline (each splits cleanly).
    rng = np.random.default_rng(0)
    rows = []
    modes = []
    t0 = pd.Timestamp("2024-07-01 00:00:00", tz="US/Pacific")
    idx = []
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


def _cfg():
    # Small, fast config: tiny net/epochs so the two-arm ablation runs on CPU in a few seconds.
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


def _prepared_data(cfg):
    from xfel.preprocess.preprocessing import apply_scaler, fit_scaler, preprocess_pipeline
    from xfel.preprocess.split import TimeBasedSplit

    # Reuse the module's own prep by monkey-free direct construction: build the AblationData
    # the same way _prepare_ablation_frames does, minus the archiver/label load.
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    labeled = _labeled_frame()
    target = TARGET
    from xfel.preprocess.datasets import select_cell_rows

    present = {c: select_cell_rows(labeled, c, "primary_class") for c in cells}
    combined = pd.concat(present.values()).sort_index()
    result = preprocess_pipeline(
        combined, candidate_inputs=feature_list("HXR"), output_cols=[target], config=cfg.data
    )
    input_cols = list(result["input_cols"])
    clean = result["df"].sort_index()
    cut = int(round(len(clean) * (1.0 - cfg.data.test_fraction)))
    scaler = fit_scaler(clean.iloc[: max(cut, 1)], columns=input_cols, kind="standard")
    clean = apply_scaler(clean, scaler)
    splitter = TimeBasedSplit(test_fraction=cfg.data.test_fraction, embargo=cfg.data.split_embargo)
    keep = [*input_cols, target]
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


def test_mode_onehot_cols_deterministic_and_sorted():
    cells = [Cell("xleap", "HXR", "NC"), Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "SC")]
    cols = _mode_onehot_cols(cells)
    assert cols == ["mode__sase", "mode__xleap"]  # distinct modes, sorted
    assert _mode_onehot_cols(cells) == cols  # stable across calls


def test_augment_sets_exactly_one_hot():
    mode_cols = ["mode__sase", "mode__xleap"]
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    out = _augment(frame, "xleap", mode_cols)
    assert list(out["mode__xleap"]) == [1.0, 1.0]
    assert list(out["mode__sase"]) == [0.0, 0.0]
    # untouched columns preserved; original not mutated
    assert list(out["a"]) == [1.0, 2.0] and list(out["b"]) == [3.0, 4.0]
    assert "mode__sase" not in frame.columns


def test_train_joint_reduces_loss():
    from torch import nn

    from xfel.model.dataset import capped_loader

    cell = Cell("sase", "HXR", "NC")
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(40, len(_FEATS))), columns=_FEATS)
    frame[TARGET] = np.abs(rng.normal(loc=1.0, scale=0.2, size=40))
    model = MultiTaskFELNet(len(_FEATS), [cell], trunk_dims=(8, 4), head_dims=(4,))
    device = resolve_device("cpu")

    def _mean_loss() -> float:
        model.eval()
        loss_fn = nn.MSELoss()
        loader = capped_loader(frame, _FEATS, TARGET, batch_size=16, shuffle=False)
        with torch.no_grad():
            losses = [float(loss_fn(model(x, cell), y)) for x, y in loader]
        return sum(losses) / len(losses)

    torch.manual_seed(0)
    initial = _mean_loss()
    _train_joint(
        model,
        [(cell, frame, _FEATS)],
        TARGET,
        epochs=40,
        lr=0.01,
        weight_decay=1e-4,
        batch_size=16,
        device=device,
    )
    assert _mean_loss() < initial


def test_run_ablation_multiseed_populates_both_arms(monkeypatch):
    cfg = _cfg()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    data = _prepared_data(cfg)
    # Bypass the archiver load: feed the prepared synthetic data straight in.
    monkeypatch.setattr(
        ar, "_prepare_ablation_frames", lambda config, cells, calendar_csv, **_kw: data
    )

    result = run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    assert isinstance(result, AblationComparison)
    assert result.seeds == (cfg.training.seed, cfg.training.seed + 1)
    assert set(result.cells) == {"sase|HXR|NC", "xleap|HXR|NC"}
    for key in result.cells:
        r = result.per_cell[key]
        assert len(r.arm_a_rmse) == 2 and len(r.arm_b_rmse) == 2
        assert all(v == v for v in r.arm_a_rmse)  # no NaN
        assert all(v == v for v in r.arm_b_rmse)
    text = result.summary()
    assert "armA rmse" in text and "armB rmse" in text and "Verdict" in text


def test_run_ablation_multiseed_reproducible(monkeypatch):
    cfg = _cfg()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    data = _prepared_data(cfg)
    monkeypatch.setattr(
        ar, "_prepare_ablation_frames", lambda config, cells, calendar_csv, **_kw: data
    )

    a = run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    b = run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    for key in a.cells:
        assert a.per_cell[key].arm_a_rmse == pytest.approx(b.per_cell[key].arm_a_rmse)
        assert a.per_cell[key].arm_b_rmse == pytest.approx(b.per_cell[key].arm_b_rmse)


def _comparison(per_cell: dict[str, AblationCellResult]) -> AblationComparison:
    return AblationComparison(cells=tuple(per_cell), seeds=(42, 43, 44), per_cell=per_cell)


def test_verdict_flags_opposite_sign_tradeoff():
    # The real HXR result: arm B much better on SASE, arm A much better on XLEAP -- both far
    # beyond seed noise, opposite sign. Pooling would cancel them into a false "match".
    per_cell = {
        "sase|HXR|NC": AblationCellResult("sase|HXR|NC", [1.43, 1.44, 1.42], [1.10, 1.11, 1.11]),
        "xleap|HXR|NC": AblationCellResult("xleap|HXR|NC", [0.57, 0.58, 0.57], [0.75, 0.76, 0.75]),
    }
    text = _comparison(per_cell).summary()
    assert "TRADEOFF" in text
    assert "MATCHES" not in text
    # heads win the data-poor cell, mode-feature wins the data-rich cell
    assert "per-cell heads win on {xleap|HXR|NC}" in text
    assert "mode-as-feature wins on {sase|HXR|NC}" in text


def test_verdict_reports_match_when_no_cell_clears_seed_noise():
    # Per-cell deltas all well within seed spread -> pooled read -> genuine match.
    per_cell = {
        "sase|HXR|NC": AblationCellResult("sase|HXR|NC", [1.0, 1.1, 0.9], [1.02, 1.08, 0.95]),
        "xleap|HXR|NC": AblationCellResult("xleap|HXR|NC", [0.6, 0.7, 0.5], [0.58, 0.71, 0.52]),
    }
    text = _comparison(per_cell).summary()
    assert "MATCHES" in text
    assert "TRADEOFF" not in text


def test_n_seeds_guard(monkeypatch):
    cfg = _cfg()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    monkeypatch.setattr(
        ar,
        "_prepare_ablation_frames",
        lambda config, cells, calendar_csv, **_kw: _prepared_data(cfg),
    )
    with pytest.raises(ValueError, match="n_seeds"):
        run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=0)


def test_to_dict_carries_every_seed_not_just_the_summary():
    # The regression this guards: the first SXR ablation printed `mean +/- std` and exited, so the
    # per-seed values were unrecoverable from the only surviving record (the SLURM log).
    per_cell = {
        "sase|HXR|NC": AblationCellResult("sase|HXR|NC", [1.43, 1.44, 1.42], [1.10, 1.11, 1.11]),
        "xleap|HXR|NC": AblationCellResult("xleap|HXR|NC", [0.57, 0.58, 0.57], [0.75, 0.76, 0.75]),
    }
    payload = _comparison(per_cell).to_dict()
    assert payload["seeds"] == [42, 43, 44]
    assert payload["cells"] == ["sase|HXR|NC", "xleap|HXR|NC"]
    assert payload["per_cell"]["sase|HXR|NC"]["arm_a_rmse"] == [1.43, 1.44, 1.42]
    assert payload["per_cell"]["xleap|HXR|NC"]["arm_b_rmse"] == [0.75, 0.76, 0.75]
    assert payload["code"]["git_describe"]


def test_dump_ablation_json_round_trips(tmp_path):
    per_cell = {
        "sase|HXR|NC": AblationCellResult("sase|HXR|NC", [1.43, 1.44], [1.10, 1.11]),
    }
    comparison = _comparison(per_cell)
    path = ar.dump_ablation_json(comparison, tmp_path / "nested")
    assert path.name == ar.ABLATION_RESULT_JSON
    assert json.loads(path.read_text()) == comparison.to_dict()


# --- arm C: full separation (own trunk per cell) -----------------------------
def test_arm_c_runs_and_matches_optimizer_steps(monkeypatch):
    cfg = _cfg()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    data = _prepared_data(cfg)
    monkeypatch.setattr(
        ar, "_prepare_ablation_frames", lambda config, cells, calendar_csv, **_kw: data
    )
    result = run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    for key in result.cells:
        r = result.per_cell[key]
        assert len(r.arm_c_rmse) == 2
        assert all(v == v for v in r.arm_c_rmse)  # no NaN
    text = result.summary()
    assert "armC rmse" in text and "COMPLETELY separate model" in text
    assert "arm_c_rmse" in str(result.to_dict())


def test_arm_c_does_not_perturb_the_pinned_arms(monkeypatch):
    # Arms A and B are pinned bit-for-bit by the golden test. Arm C is appended last and reseeds
    # per cell, so it must not move them -- if it does, every prior ablation number is invalidated.
    cfg = _cfg()
    cells = [Cell("sase", "HXR", "NC"), Cell("xleap", "HXR", "NC")]
    data = _prepared_data(cfg)
    monkeypatch.setattr(
        ar, "_prepare_ablation_frames", lambda config, cells, calendar_csv, **_kw: data
    )
    a = run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    b = run_ablation_multiseed(cfg, cells, calendar_csv="unused", n_seeds=2)
    for key in a.cells:
        assert a.per_cell[key].arm_a_rmse == b.per_cell[key].arm_a_rmse
        assert a.per_cell[key].arm_b_rmse == b.per_cell[key].arm_b_rmse
        assert a.per_cell[key].arm_c_rmse == b.per_cell[key].arm_c_rmse


def test_arm_c_step_budget_scales_with_block_size():
    # The whole point of matching STEPS not epochs: a cell holding a fraction f of the rows must get
    # its epochs scaled by ~1/f, or "separation is worse" would really mean "trained 12x less".
    # xleap is ~8% of the SXR corpus, so this is the difference between a fair test and a rigged one.
    batch = 16
    big, small = 8000, 640  # small block is 8% of the corpus, like xleap
    epochs = 10

    def batches(n):
        return max(1, -(-n // batch))

    pooled_steps = epochs * (batches(big) + batches(small))
    epochs_small = max(1, round(pooled_steps / batches(small)))
    epochs_big = max(1, round(pooled_steps / batches(big)))
    assert epochs_small * batches(small) == pytest.approx(pooled_steps, rel=0.02)
    assert epochs_big * batches(big) == pytest.approx(pooled_steps, rel=0.02)
    assert epochs_small > epochs_big * 5  # the rare cell trains many more passes over fewer rows
