"""Inject a re-pulled archiver frame onto the feature timeline before labelling.

The training corpus carries the undulator K/gap PVs but NOT the MPS device limit switches
that determine seeding/SASE/phase configuration (verified 2026-07-21). Those slow device
PVs are re-pulled separately (``scripts/data/repull_mode_pvs.py``) and merged onto each feature
row here, so :func:`xfel.preprocess.label.mode_pv.add_mode_pv_flags` can reconstruct the
delivered mode from device truth.

Pure transform, no I/O -- the caller loads the re-pulled frame and passes it in. Alignment
mirrors :func:`xfel.ingest.archiver._merge_archive`: ``merge_asof`` with
``direction="backward"`` (a slow limit switch holds its last value until it flips), bounded
by ``tolerance`` so a stale state is never carried across an acquisition gap. This runs
BEFORE cleaning; the injected device PVs are label inputs, never model features, so they must
be excluded from the feature candidate set (else the low-variance filter drops these
near-constant switches and the outlier clip mangles their flips).

Import directly -- not re-exported from ``xfel.preprocess.label``, which stays stdlib-only.
"""

from __future__ import annotations

import pandas as pd

__all__ = ["inject_archiver_pvs"]

_KEY = "__inject_t__"


def _align_tz(idx: pd.DatetimeIndex, base: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Put ``idx`` on the same tz as ``base`` (assume naive re-pulls are UTC)."""
    if base.tz is None:
        return idx.tz_localize(None) if idx.tz is not None else idx
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert(base.tz)


def inject_archiver_pvs(
    df: pd.DataFrame,
    extra: pd.DataFrame | None,
    *,
    tolerance: str = "15min",
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Backward-fill ``extra``'s columns onto ``df``'s timeline via ``merge_asof``.

    ``df`` and ``extra`` are both tz-aware ``DatetimeIndex`` frames. Each ``df`` row gets the
    most recent ``extra`` sample at or before its timestamp, within ``tolerance``; rows with
    no prior sample in range get NaN (unknown state). ``columns`` selects which of ``extra``'s
    columns to inject (default: those not already on ``df``). A ``None``/empty ``extra`` or an
    empty column selection is a no-op, so callers can run unconditionally.
    """
    out = df.copy()
    if extra is None or len(extra) == 0:
        return out
    if columns is None:
        columns = [c for c in extra.columns if c not in out.columns]
    columns = [c for c in columns if c in extra.columns]
    if not columns:
        return out

    right = extra.loc[:, columns].copy()
    right.index = _align_tz(pd.DatetimeIndex(right.index), pd.DatetimeIndex(out.index))

    left = out.rename_axis(_KEY).reset_index().sort_values(_KEY)
    right = right.rename_axis(_KEY).reset_index().sort_values(_KEY)
    merged = pd.merge_asof(
        left, right, on=_KEY, direction="backward", tolerance=pd.Timedelta(tolerance)
    )
    merged = merged.set_index(_KEY)
    merged.index = merged.index.rename(out.index.name)
    return merged.reindex(out.index)  # restore the base frame's original row order
