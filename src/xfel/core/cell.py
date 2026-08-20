"""The ``Cell`` domain key -- one ``(mode, line, machine)`` unit.

The census unit and the model's per-cell heads share this identity type. It lives in
``core`` (not ``evaluate``) so the model and preprocess pillars don't have to reach
sideways into ``evaluate`` for a basic domain primitive.

Stdlib-only by design -- imported on the light path (census.common), so it must never
pull in the scientific stack.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Cell"]


@dataclass(frozen=True, order=True)
class Cell:
    """One ``(mode, line, machine)`` cell -- unit of the census and the model's heads.

    Frozen + ordered so cells are hashable dict keys and sort deterministically.
    """

    mode: str
    line: str
    machine: str = "NC"

    @property
    def key(self) -> str:
        """Stable ``mode|line|machine`` identifier (e.g. a ModuleDict head name)."""
        return f"{self.mode}|{self.line}|{self.machine}"

    @classmethod
    def from_key(cls, key: str) -> "Cell":
        """Inverse of :attr:`key`: parse ``"mode|line|machine"`` back to a Cell."""
        mode, line, machine = key.split("|")
        return cls(mode=mode, line=line, machine=machine)
