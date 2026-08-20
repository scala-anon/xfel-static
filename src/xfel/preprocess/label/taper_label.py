"""Delivered-mode XLEAP tagging: run the taper detector on wide archiver rows.

Archiver-frame counterpart to :mod:`xfel.preprocess.label.taper.service` -- slices the undulator-K
matrix straight out of the training frame, so no separate snapshot pull is needed.
"""

from __future__ import annotations

import pandas as pd

from xfel.core.beamlines import HXR, SXR, Beamline
from xfel.preprocess.label.taper.detect import DetectionParams, lasing_mask
from xfel.preprocess.label.taper.physics import kact_from_gap_mm

__all__ = ["XLEAP_DETECTED", "N_LASING_UND", "beamline_for", "kmatrix_from_frame", "add_taper_flag"]

XLEAP_DETECTED = "xleap_detected"
N_LASING_UND = "n_lasing_und"

_LINES: dict[str, Beamline] = {"HXR": HXR, "SXR": SXR}


def beamline_for(line: str) -> Beamline:
    """Return the :class:`Beamline` for ``"HXR"``/``"SXR"`` (case-insensitive)."""
    try:
        return _LINES[line.upper()]
    except KeyError:
        raise KeyError(f"unknown line {line!r}; expected one of {sorted(_LINES)}") from None


def kmatrix_from_frame(df: pd.DataFrame, line: str) -> pd.DataFrame:
    """Slice the ``time x undulator`` K matrix out of a wide archiver frame."""
    # HXR archives gap (mm) -> convert to K so the K-based detector stays valid; SXR is native K.
    beam = beamline_for(line)
    pattern = beam.kact_pattern
    matched: list[tuple[int, str]] = []
    for col in df.columns:
        m = pattern.fullmatch(str(col))
        if m is not None:
            matched.append((int(m.group(1)), col))
    if not matched:
        raise ValueError(
            f"no {line} undulator columns ({pattern.pattern}) in archiver frame "
            f"({len(df.columns)} cols) -- cannot run the taper detector"
        )
    matched.sort()  # ascending segment number = upstream -> downstream
    cols = [col for _seg, col in matched]
    kvals = df.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    kvals.columns = [str(seg) for seg, _col in matched]

    if beam.seg_attr == "GapAct":
        kvals = pd.DataFrame(
            kact_from_gap_mm(kvals.to_numpy()), index=kvals.index, columns=kvals.columns
        )
    return kvals


def add_taper_flag(
    df: pd.DataFrame, *, line: str, params: DetectionParams = DetectionParams()
) -> pd.DataFrame:
    """Add ``xleap_detected`` (bool) and ``n_lasing_und`` (int) columns to ``df``."""
    kvals = kmatrix_from_frame(df, line)
    mask = lasing_mask(kvals, params)
    out = df.copy()
    out[N_LASING_UND] = mask.sum(axis=1).astype(int).reindex(df.index, fill_value=0)
    out[XLEAP_DETECTED] = out[N_LASING_UND] > 0
    return out
