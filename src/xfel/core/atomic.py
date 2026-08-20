"""Atomic file writes -- write to a temp sibling, then ``os.replace`` onto the target.

The one helper the pickle cache (:mod:`xfel.ingest.archiver`), checkpoint save
(:mod:`xfel.train.trainer`), and JSON fold cache (:mod:`xfel.train.retrain`) share, so a
preemption mid-write can never leave a half-written live file. Stdlib-only.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

__all__ = ["atomic_write"]


def atomic_write(path: Path, write: Callable[[Path], None], *, mkdir: bool = False) -> None:
    """Write ``path`` atomically: ``write`` fills a temp sibling, then it is renamed into place.

    ``write`` receives the temp path and must materialise the full payload there. The rename
    is atomic on POSIX, so a kill mid-write leaves the prior file intact, never a partial one.
    Set ``mkdir=True`` to create the parent directory first.
    """
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    os.replace(tmp, path)
