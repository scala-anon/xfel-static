"""FELDataset tensor wrapping + the non-finite boundary guard."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # skip cleanly where the [model] extra is absent

import numpy as np  # noqa: E402 -- after importorskip guard
import pandas as pd  # noqa: E402

from xfel.model.dataset import FELDataset  # noqa: E402


def _frame(n: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "y": rng.random(n)})


def test_wraps_float32_tensors_in_frame_order():
    ds = FELDataset(_frame(), ["a", "b"], ["y"])
    assert len(ds) == 5
    x, y = ds[0]
    assert x.dtype == torch.float32 and x.shape == (2,)
    assert y.dtype == torch.float32 and y.shape == (1,)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_feature_raises_and_names_column(bad):
    frame = _frame()
    frame.loc[frame.index[2], "b"] = bad
    with pytest.raises(ValueError, match=r"non-finite.*'b'"):
        FELDataset(frame, ["a", "b"], ["y"])


def test_non_finite_target_raises():
    frame = _frame()
    frame.loc[frame.index[0], "y"] = np.nan
    with pytest.raises(ValueError, match=r"output.*non-finite"):
        FELDataset(frame, ["a", "b"], ["y"])
