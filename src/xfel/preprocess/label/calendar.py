"""Calendar weak-label classifier: scheduled operating mode from event text.

Rules and priority live in :mod:`xfel.preprocess.label.keywords` (the single source of truth).
"""

from __future__ import annotations

from typing import Mapping, NamedTuple

from .keywords import PHYSICS_MODES, PRIMARY_PRIORITY, RULES, TEXT_FIELDS

__all__ = ["Label", "classify", "classify_row"]


class Label(NamedTuple):
    """Classification verdict for one event: mutually-exclusive class + overlapping flags."""

    primary_class: str
    all_flags: str
    flags: frozenset[str]

    @property
    def ambiguous(self) -> bool:
        """True when two or more physics modes overlap on one shift (e.g. self-seeded two-bunch)."""
        return len(self.flags & PHYSICS_MODES) >= 2


def classify(text: str) -> Label:
    """Weak-label one event's combined text into a :class:`Label`."""
    haystack = text or ""
    present = [rule.flag for rule in RULES if any(p.search(haystack) for p in rule.patterns)]
    flags = frozenset(present)
    primary = next((flag for flag in PRIMARY_PRIORITY if flag in flags), "sase")
    return Label(primary_class=primary, all_flags=";".join(present), flags=flags)


def classify_row(row: Mapping[str, str]) -> Label:
    """Classify a calendar row by concatenating its :data:`TEXT_FIELDS`."""
    return classify(" ".join((row.get(field) or "") for field in TEXT_FIELDS))
