"""Assemble the XLEAP timeline: per nominal time, whether XLEAP is on and the taper
of the first lasing group. Wires the wide K matrix and gamma series per time point.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .constants import DEFAULT_LINE, Beamline
from .detect import DetectionParams, first_group, lasing_kvals
from .physics import gamma_from_momentum_gev, kact_from_gap_mm, taper_mev_per_fs
from .store import SnapshotStore

__all__ = [
    "XleapPoint",
    "xleap_timeline",
    "timeline_frame",
    "DEFAULT_ENERGY_SPREAD_MAX",
    "DEFAULT_MOMENTUM_GEV_RANGE",
]

# Max fractional intra-bin energy spread before a bin is not-steady (gamma/taper
# uncomputable). PROVISIONAL: normal jitter <<1%, standardization excursions ~170%.
DEFAULT_ENERGY_SPREAD_MAX: float = 0.02

# Physical dump-momentum band (GeV/c); outside it a bin is ``energy_implausible`` --
# a steady but off-nominal energy (e.g. 10 GeV hard, not the ~530 eV soft band) whose
# gamma/taper are meaningless. Complements the steadiness gate, which can't catch this.
# PROVISIONAL band around the ~4 GeV SXR median; tune with controls (David Cesar).
DEFAULT_MOMENTUM_GEV_RANGE: tuple[float, float] = (2.5, 5.5)


@dataclass(frozen=True)
class XleapPoint:
    """One nominal time's XLEAP verdict.

    Three quality flags force-clear a point (no taper/XLEAP) while keeping it visible:
    ``moving`` (undulator slewing), ``energy_unsteady`` (readback not steady across the
    bin), ``energy_implausible`` (steady but off-nominal momentum). All three leave
    gamma -- and thus taper -- untrustworthy.
    """

    datetime: datetime
    xleap_on: bool
    k_lasing: dict[str, float]
    n_und: int
    taper: float
    moving: bool = False
    energy_unsteady: bool = False
    energy_implausible: bool = False

    def as_dict(self) -> dict[str, Any]:
        """The notebook's documented data object."""
        # ``K_lasing`` capitalization kept for notebook compatibility.
        return {
            "datetime": self.datetime,
            "xleap_on": self.xleap_on,
            "K_lasing": self.k_lasing,
            "n_und": self.n_und,
            "taper": self.taper,
            "moving": self.moving,
            "energy_unsteady": self.energy_unsteady,
            "energy_implausible": self.energy_implausible,
        }


def _group_taper(group: pd.Series, gamma: float) -> float:
    """Median-dK taper of one lasing group at beam energy ``gamma``."""
    if len(group) < 2 or not np.isfinite(gamma):
        return float("nan")
    dK = group.diff().dropna().median()
    K = float(group.iloc[0])
    if not np.isfinite(dK):
        return float("nan")
    return float(taper_mev_per_fs(dK, K, gamma))


def xleap_timeline(
    store: SnapshotStore,
    *,
    line: Beamline = DEFAULT_LINE,
    params: DetectionParams = DetectionParams(),
    start: datetime | None = None,
    end: datetime | None = None,
    energy_spread_max: float = DEFAULT_ENERGY_SPREAD_MAX,
    momentum_gev_range: tuple[float, float] = DEFAULT_MOMENTUM_GEV_RANGE,
) -> list[XleapPoint]:
    """XLEAP verdict per nominal time in ``store`` (optionally clipped to a window).

    ``energy_spread_max`` gates energy-unsteady bins (skipped when spread is NaN);
    ``momentum_gev_range`` gates energy-implausible bins outside the physical band.
    """
    kvals = store.wide_values(line.kact_pattern)
    if line.seg_attr == "GapAct":
        # HXR archives gap (mm), not K -> convert so the K-based detector stays valid.
        kvals = pd.DataFrame(
            kact_from_gap_mm(kvals.to_numpy()),
            index=kvals.index,
            columns=kvals.columns,
        )
    if start is not None:
        kvals = kvals.loc[kvals.index >= pd.Timestamp(start)]
    if end is not None:
        kvals = kvals.loc[kvals.index <= pd.Timestamp(end)]

    momentum = store.series(line.momentum_pv).reindex(kvals.index)
    gamma = pd.Series(gamma_from_momentum_gev(momentum.to_numpy()), index=kvals.index)
    energy_spread = store.spread_series(line.momentum_pv).reindex(kvals.index)

    masked = lasing_kvals(kvals, params)
    moved = store.wide_moved(line.kact_pattern)
    moving_any = moved.any(axis=1).reindex(kvals.index, fill_value=False)

    def _cleared(
        time,
        *,
        moving: bool = False,
        energy_unsteady: bool = False,
        energy_implausible: bool = False,
    ) -> XleapPoint:
        """A force-cleared point: uncomputable taper, kept visible and flagged."""
        return XleapPoint(
            datetime=time.to_pydatetime(),
            xleap_on=False,
            k_lasing={},
            n_und=0,
            taper=float("nan"),
            moving=moving,
            energy_unsteady=energy_unsteady,
            energy_implausible=energy_implausible,
        )

    lo, hi = momentum_gev_range
    points: list[XleapPoint] = []
    for time, row in masked.iterrows():
        if bool(moving_any.loc[time]):
            # Undulators moving -> taper untrustworthy (Aaron). Flag, don't drop.
            points.append(_cleared(time, moving=True))
            continue
        spread = energy_spread.loc[time]
        if np.isfinite(spread) and spread > energy_spread_max:
            points.append(_cleared(time, energy_unsteady=True))
            continue
        mom = momentum.loc[time]
        if not (lo <= mom <= hi):
            points.append(_cleared(time, energy_implausible=True))
            continue
        lasing = row.dropna()
        k_lasing = {str(und): float(k) for und, k in lasing.items()}
        taper = _group_taper(first_group(row), float(gamma.loc[time]))
        points.append(
            XleapPoint(
                datetime=time.to_pydatetime(),
                xleap_on=bool(k_lasing),
                k_lasing=k_lasing,
                n_und=len(k_lasing),
                taper=taper,
                moving=False,
                energy_unsteady=False,
            )
        )
    return points


def timeline_frame(points: list[XleapPoint]) -> pd.DataFrame:
    """Tabulate a timeline for plotting: index = datetime, sorted ascending."""
    frame = pd.DataFrame(
        {
            "xleap_on": [p.xleap_on for p in points],
            "n_und": [p.n_und for p in points],
            "taper": [p.taper for p in points],
            "moving": [p.moving for p in points],
            "energy_unsteady": [p.energy_unsteady for p in points],
            "energy_implausible": [p.energy_implausible for p in points],
        },
        index=pd.DatetimeIndex([p.datetime for p in points], name="datetime"),
    )
    return frame.sort_index()
