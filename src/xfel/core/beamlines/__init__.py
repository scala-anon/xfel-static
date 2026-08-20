"""The undulator-line switch (HXR <-> SXR) -- the single knob both fetch and
analysis read, so their PV naming can never disagree.

Re-exports the flat module so ``from xfel.core.beamlines import DEFAULT_LINE, HXR, SXR,
Beamline`` works. Stdlib-only; the line's PV-list CSVs live in ``config/`` next to
:mod:`xfel.core.beamlines.beamlines`, anchored to ``__file__``.
"""

from __future__ import annotations

from .beamlines import DEFAULT_LINE, HXR, LINES, SXR, Beamline

__all__ = ["Beamline", "HXR", "SXR", "DEFAULT_LINE", "LINES"]
