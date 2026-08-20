"""Data-root resolution and the well-known sub-paths under it -- the single source of truth
for the on-disk layout.

``data_samples/`` is supplied at runtime, not packaged. Resolve deterministically:
``$XFEL_DATA_ROOT``, else upward search from CWD for ``data_samples/``, else
``CWD/data_samples``. A CLI ``--data-dir`` flag always overrides.

The ``*_under(root)`` helpers own each sub-path's suffix so the layout is written once here;
``core.config.PathsConfig`` layers user/recipe overrides on top by calling them with the
(possibly overridden) root, rather than re-spelling the suffixes.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "data_root",
    "calendar_dir_under",
    "raw_calendar_dir_under",
    "census_out_under",
    "calendar_dir",
    "raw_calendar_dir",
    "census_out",
    "census_dataset_dir",
]

# S3DF location of Zihan's archiver corpus (Tier B census default); see CLAUDE.md 3.5.
_DEFAULT_CENSUS_DATASET = "/sdf/data/ad/ard/u/zihanzhu/ml/lcls_fel_tuning/dataset_updated"


def data_root() -> Path:
    """Best-effort location of the ``data_samples/`` tree (see module docstring)."""
    env = os.environ.get("XFEL_DATA_ROOT")
    if env:
        return Path(env)
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        candidate = base / "data_samples"
        if candidate.is_dir():
            return candidate
    return cwd / "data_samples"


def calendar_dir_under(root: Path) -> Path:
    """Classified-calendar-CSV directory under an explicit ``root``."""
    return root / "program_calendar_data" / "cleaned"


def raw_calendar_dir_under(root: Path) -> Path:
    """Raw program-calendar-pull directory under an explicit ``root``."""
    return root / "program_calendar_data" / "raw"


def census_out_under(root: Path) -> Path:
    """Census-products output directory under an explicit ``root``."""
    return root / "census"


def calendar_dir() -> Path:
    """Directory of classified calendar CSVs (``*_classified_all.csv``)."""
    return calendar_dir_under(data_root())


def raw_calendar_dir() -> Path:
    """Directory of raw program-calendar pulls (``hxr.json`` / ``sxr.json``)."""
    return raw_calendar_dir_under(data_root())


def census_out() -> Path:
    """Default output directory for census products."""
    return census_out_under(data_root())


def census_dataset_dir() -> Path:
    """S3DF archiver corpus for the Tier B census; ``$XFEL_CENSUS_DATASET`` overrides."""
    return Path(os.environ.get("XFEL_CENSUS_DATASET") or _DEFAULT_CENSUS_DATASET)
