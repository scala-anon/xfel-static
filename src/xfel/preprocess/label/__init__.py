"""Stage 2 tagging: calendar weak-labels + taper-based XLEAP detection.

Importing ``classify`` stays stdlib-only; the numpy/pandas/scipy taper stack lives
under ``label.taper`` and is not pulled in here.
"""

from __future__ import annotations

from .calendar import Label, classify, classify_row

__all__ = ["Label", "classify", "classify_row"]
