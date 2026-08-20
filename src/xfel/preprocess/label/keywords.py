"""Keyword weak-label rules -- the single source of truth for calendar labeling.

RECONSTRUCTED from the ground-truth CSVs; regression-tested against the clean HXR
export in tests/test_calendar_classifier.py -- do not edit without re-running it.
"""

from __future__ import annotations

import re
from typing import Final, NamedTuple, Pattern

from xfel.core import modes
from xfel.core.modes import PHYSICS_MODES

__all__ = ["Rule", "RULES", "PRIMARY_PRIORITY", "TEXT_FIELDS", "PHYSICS_MODES"]


class Rule(NamedTuple):
    """One weak-label rule: a ``flag`` fires if any ``pattern`` matches the text."""

    flag: str
    patterns: tuple[Pattern[str], ...]


def _c(*patterns: str) -> tuple[Pattern[str], ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


# Excludes ``calendar``: its routine hutch/line tag (e.g. ``NC-MD-FEEH``) would false-fire
# machine_dev on plain SASE shifts. NC/SC is parsed from it separately (census.machine_of).
TEXT_FIELDS: Final[tuple[str, ...]] = (
    "program_name",
    "description",
    "energy_note",
    "config",
    "tags",
)

RULES: Final[tuple[Rule, ...]] = (
    Rule(modes.XLEAP, _c(r"xleap")),
    Rule(modes.SELF_SEED, _c(r"self[\s-]?seed", r"seed(ed|ing)", r"\b[hs]xrss\b")),
    Rule(modes.PHASE_SHIFT, _c(r"phase[\s-]?shift(er)?")),
    # Require "two"/"2" -- a bare "color" false-fires on "one color, min bandwidth".
    Rule(modes.TWO_COLOR, _c(r"two[\s-]?colou?r", r"2[\s-]?colou?r", r"twocolou?r")),
    Rule(modes.TWO_BUNCH, _c(r"two[\s-]?bunch", r"2[\s-]?bunch", r"twobunch")),
    Rule(modes.FRESH_SLICE, _c(r"fresh[\s-]?slice")),
    Rule(modes.HARMONIC, _c(r"harmonic")),
    Rule(modes.MACHINE_DEV, _c(r"\bMD\b", r"machine\s*dev")),
    Rule(
        modes.NOT_DELIVERING,
        _c(
            r"beam\s*off",
            r"no\s*beam",
            r"\bpamm\b",
            r"shutdown",
            r"maintenance",
            r"\baccess\b",
        ),
    ),
    Rule(modes.SETUP_TUNE, _c(r"\bset[\s-]?up", r"\btun(e|es|ing)\b")),
    # Not a mode -- collapses to sase; kept as a literal flag name.
    Rule("sase_explicit", _c(r"\bsase\b")),
)

# ``PHYSICS_MODES`` (>=2 overlapping -> ``ambiguous``) is the canonical set in
# :mod:`xfel.core.modes`, re-exported here for the labeler's callers.

# Collapse priority (highest first) -- the observed precedence when a shift wears several
# flags. ``sase_explicit`` is intentionally absent: it collapses to sase.
PRIMARY_PRIORITY: Final[tuple[str, ...]] = (
    modes.NOT_DELIVERING,
    modes.SELF_SEED,
    modes.XLEAP,
    modes.PHASE_SHIFT,
    modes.TWO_COLOR,
    modes.TWO_BUNCH,
    modes.FRESH_SLICE,
    modes.HARMONIC,
    modes.MACHINE_DEV,
    modes.SETUP_TUNE,
)
