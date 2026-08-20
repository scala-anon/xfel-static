"""GBT yardstick: the causal rolling quantile baseline + its LOUD-skip contract."""

from __future__ import annotations

import numpy as np
import pytest

from xfel.evaluate.gbt_baseline import GBT_UNAVAILABLE_MSG, gbt_available, rolling_gbt_quantiles


def test_gbt_available_is_bool_and_consistent() -> None:
    avail = gbt_available()
    assert isinstance(avail, bool)
    try:
        import sklearn  # noqa: F401

        assert avail is True
    except Exception:
        assert avail is False


def test_rolling_gbt_quantiles_causal_shapes_and_monotone() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    n = 120
    x = rng.normal(size=(n, 3))
    y = np.abs(x[:, 0] + 0.2 * rng.normal(size=n)) + 0.1
    taus = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    q = rolling_gbt_quantiles(x, y, taus, window=40, refit_every=20, max_iter=30)
    assert q.shape == (n, taus.size)
    # cold start (< window) is NaN; the rest is finite
    assert np.isnan(q[:40]).all()
    assert np.isfinite(q[40:]).all()
    # per-row monotone across levels (independent per-level fits are sorted)
    assert np.all(np.diff(q[40:], axis=1) >= -1e-9)


def test_rolling_gbt_quantiles_requires_sklearn_or_skips() -> None:
    if gbt_available():
        pytest.skip("sklearn present -- covered by the numeric test")
    with pytest.raises(Exception):
        rolling_gbt_quantiles(
            np.zeros((10, 2)), np.zeros(10), np.array([0.5]), window=4, refit_every=2
        )


# --- LOUD-skip contract via gamma_cell_metrics -------------------------------
def _gamma_env():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from xfel.core.cell import Cell
    from xfel.model.net import MultiTaskFELNet

    cell = Cell("sase", "SXR", "SC")
    torch.manual_seed(0)
    net = MultiTaskFELNet(4, [cell], trunk_dims=(8, 4), head_dims=(4,), distribution="gamma")
    net.eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(60, 4, generator=g)
    y = (0.5 + 0.3 * x[:, :1] + 0.05 * torch.randn(60, 1, generator=g)).clamp(min=0.05)
    return net, cell, DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)


def test_gamma_metrics_gbt_key_always_present_null_loud_when_absent() -> None:
    pytest.importorskip("torch")
    from xfel.evaluate.metrics import gamma_cell_metrics

    net, cell, loader = _gamma_env()
    m = gamma_cell_metrics(net, loader, cell, clim_window=10, gbt=True)
    # the key is NEVER silently missing -- that is the LOUD-skip contract
    assert "gbt_crps_skill" in m and "gbt_note" in m
    # a note is present exactly when the extra is unavailable
    assert (m["gbt_note"] is not None) == (not gbt_available())
    if not gbt_available():
        assert m["gbt_crps_skill"] is None
        assert m["gbt_note"] == GBT_UNAVAILABLE_MSG


def test_gamma_metrics_no_gbt_when_flag_off() -> None:
    pytest.importorskip("torch")
    from xfel.evaluate.metrics import gamma_cell_metrics

    net, cell, loader = _gamma_env()
    m = gamma_cell_metrics(net, loader, cell, clim_window=10)  # gbt defaults False
    assert m["gbt_crps_skill"] is None and m["gbt_note"] is None
