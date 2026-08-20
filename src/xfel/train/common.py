"""Helpers shared by the training drivers: logging, slugs, atomic JSON, schema + PV injection.

``run_training`` (:mod:`xfel.train.retrain`) and ``kfold_report`` (:mod:`xfel.train.kfold`) run
the same front half -- load, schema-check, inject mode PVs, label -- so those steps live here and
are written once. Nothing in this module trains or evaluates.

Split out of ``retrain.py`` on 2026-08-18 as a pure symbol move; re-exported from there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from xfel.core.atomic import atomic_write
from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.preprocess.features import feature_list, target_for

__all__ = ["_log", "_slug", "_atomic_write_json", "_check_schema", "_inject_mode_pvs"]


def _log(msg: str) -> None:
    """Progress line to stderr, flushed -- a long real-data run isn't a black box."""
    print(f"[xfel] {msg}", file=sys.stderr, flush=True)


def _slug(cell: Cell) -> str:
    return cell.key.replace("|", "__")


def _atomic_write_json(path: Path, obj: Any) -> None:
    # a preemption mid-write leaves the prior file intact, never a partial.
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(obj)))


def _check_schema(df: Any, line: str) -> None:
    """Fail loudly if the real data lacks the target or the line's features."""
    target = target_for(line)
    if target not in df.columns:
        raise ValueError(f"target column {target!r} not in archiver data ({len(df.columns)} cols)")
    missing = [c for c in feature_list(line) if c not in df.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} {line} feature columns missing from archiver data; "
            f"e.g. {missing[:5]} -- check the dataset schema vs curate.features"
        )


def _inject_mode_pvs(df: Any, config: FullConfig) -> Any:
    """Merge the re-pulled MPS device PVs onto the feature frame before labelling.

    No-op unless ``data.mode_pv_pickle`` is set, so both the train and continual paths can
    call it unconditionally. The device PVs are label inputs only -- the feature whitelist
    (``feature_list``) drops them again during curation, so they never reach the model.
    """
    if not config.data.mode_pv_pickle:
        return df
    import pandas as pd  # noqa: PLC0415  (lazy: heavy dep, off the light path)

    from xfel.preprocess.label.inject import inject_archiver_pvs

    extra = pd.read_pickle(config.data.mode_pv_pickle)
    before = len(df.columns)
    df = inject_archiver_pvs(df, extra, tolerance=config.data.mode_pv_tolerance)
    _log(f"  injected {len(df.columns) - before} mode PVs from {config.data.mode_pv_pickle}")
    return df
