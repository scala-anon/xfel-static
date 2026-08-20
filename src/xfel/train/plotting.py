"""Figures a training driver emits on request. Graphs, never the canonical output.

``matplotlib`` is imported inside the function: a training run with no ``--plots`` must not pay
for the ``[viz]`` extra, and the cluster nodes may not have it.

Split out of ``retrain.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from xfel.core.cell import Cell
from xfel.evaluate.metrics import predict_arrays
from xfel.preprocess.features import target_for
from xfel.train.common import _log, _slug

__all__ = ["_save_holdout_plots"]


def _save_holdout_plots(net: Any, loader: Any, cell: Cell, index: Any, outdir: Path) -> None:
    """Write the holdout time-series + parity PNGs for one trained cell."""
    from xfel.evaluate.plots import plot_parity, plot_timeseries

    y_true, y_pred = predict_arrays(net, loader, cell)
    stem = _slug(cell)
    ylabel = f"{target_for(cell.line)} (mJ)"
    plot_timeseries(
        index,
        y_true,
        y_pred,
        path=outdir / f"{stem}_holdout_timeseries.png",
        title=cell.key,
        ylabel=ylabel,
    )
    plot_parity(y_true, y_pred, path=outdir / f"{stem}_holdout_parity.png", title=cell.key)
    _log(f"  wrote holdout plots to {outdir}")
