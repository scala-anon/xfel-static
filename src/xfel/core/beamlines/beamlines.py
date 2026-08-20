"""The HXR/SXR line switch: one ``DEFAULT_LINE`` that both the fetch and the analysis
sides read, so the PV list and the code parsing it can't drift out of sync.

Stdlib-only by design -- the lightweight ``snapshots`` fetcher imports this without
dragging in numpy/pandas/scipy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

# Anchor the PV-list CSVs to this module's directory, not the CWD, so the path is
# stable whether the caller runs from the repo root, xleap_parser/, or a script.
_CONFIG_DIR: Final[Path] = Path(__file__).resolve().parent / "config"


@dataclass(frozen=True)
class Beamline:
    """Line-specific PV naming (HXR vs SXR).

    The subtlety is ``seg_attr``: the hard line doesn't archive K, only undulator
    *gap* (mm), so its pattern matches ``GapAct`` and the pipeline converts gap -> K
    downstream (``physics.kact_from_gap_mm``); SXR archives ``KAct`` natively and
    skips that. ``kact_pattern``'s first group is the undulator number; ``momentum_pv``
    is the dump-magnet momentum (GeV/c) that gives gamma.
    """

    name: str
    kact_pattern: re.Pattern[str]
    momentum_pv: str
    seg_attr: str = "KAct"
    # This line's regression-target PV: HXR = FEE1 gas-detector pulse energy; SXR = the GMD
    # (soft line has no gas detector). The single source of truth for the target -- both
    # ``preprocess.features.TARGETS`` and the ``core.config`` ingest default read it here.
    target_pv: str = ""

    @property
    def pvs_csv(self) -> str:
        """This line's PV-list path (``config/pvs_<line>.csv``), CWD-independent."""
        return str(_CONFIG_DIR / f"pvs_{self.name.lower()}.csv")

    def kact_pv(self, undulator: object) -> str:
        """Concrete PV for one undulator -- inverse of ``kact_pattern``: 2150 ->
        ``USEG:UNDS:2150:KAct`` (SXR), 1450 -> ``USEG:UNDH:1450:GapAct`` (HXR)."""
        return self.kact_pattern.pattern.replace(r"(\d+)", str(undulator))


HXR: Final[Beamline] = Beamline(
    name="HXR",
    # Hard line archives gap, not K -- match GapAct, convert downstream.
    kact_pattern=re.compile(r"USEG:UNDH:(\d+):GapAct"),
    momentum_pv="BEND:DMPH:400:BACT",
    seg_attr="GapAct",
    target_pv="GDET:FEE1:241:ENRC",
)
SXR: Final[Beamline] = Beamline(
    name="SXR",
    kact_pattern=re.compile(r"USEG:UNDS:(\d+):KAct"),
    momentum_pv="BEND:DMPS:400:BACT",
    seg_attr="KAct",
    target_pv="EM1K0:GMD:HPS:milliJoulesPerPulse",
)

# The one switch -- set to HXR or SXR, then re-fetch and re-run.
DEFAULT_LINE: Final[Beamline] = SXR

# Ordered line names -- the single source of truth for "which lines exist" (HXR, SXR).
# Downstream tuples/dicts (census MODES/LINES, feature/target maps) derive from this
# rather than re-listing the two literals.
LINES: Final[tuple[str, ...]] = (HXR.name, SXR.name)
