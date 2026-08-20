"""Physics constants and I/O contract for the XLEAP taper analysis.

The HXR/SXR line switch lives in top-level :mod:`beamlines` (the one knob shared with
the fetch side) and is re-exported here for back-compat imports.
"""

from __future__ import annotations

import re
from typing import Final

from ....core.beamlines import DEFAULT_LINE, HXR, SXR, Beamline  # noqa: F401 -- re-exported

# --- Physics -----------------------------------------------------------------
SPEED_OF_LIGHT_M_PER_S: Final[float] = 299_792_458.0  # c
ELECTRON_REST_ENERGY_MEV: Final[float] = 0.510_998_950_0  # m_e c^2
UNDULATOR_LENGTH_M: Final[float] = 3.4  # L_u, one undulator segment (HXR & SXR)

# Track the active line so these match the same line the fetch/analysis uses.
KACT_PV_PATTERN: Final[re.Pattern[str]] = DEFAULT_LINE.kact_pattern
BEAM_MOMENTUM_PV: Final[str] = DEFAULT_LINE.momentum_pv

# --- I/O ---------------------------------------------------------------------
DEFAULT_SNAPSHOT_CSV: Final[str] = "snapshots.csv"
SNAPSHOT_COLUMNS: Final[tuple[str, ...]] = ("nominal_time", "pv", "timestamp", "value")
