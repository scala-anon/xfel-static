"""Shared load -> validate -> label prelude for the continual and ablation drivers.

Both drivers load the archiver corpus, assert the target column exists, and calendar +
delivery-gate label it identically; they diverge only in the per-cell curation that follows
(``build_continual_data`` vs ``prepare_cells``). That common prelude lives here so the two
can't drift. Behind the data extras (pandas); heavy collaborators are the archiver-backed
defaults, injectable for tests.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig
from xfel.preprocess.features import target_for
from xfel.ingest.collector import ArchiverDataSource
from xfel.preprocess.label.labeler import CalendarFrameLabeler

if TYPE_CHECKING:
    from xfel.core.contracts import DataSource, FrameLabeler

__all__ = ["load_and_label"]


def load_and_label(
    config: FullConfig,
    cells: Sequence[Cell],
    calendar_csv: str | Path,
    *,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
) -> pd.DataFrame:
    """Load the archiver corpus, assert the target column, and calendar + delivery label it.

    The seed-free prelude shared by :func:`xfel.train.retrain.run_training` and
    :func:`xfel.train.ablation.run`. ``cells`` must share one line (the callers enforce it via
    the downstream curation). The data source and labeler are injectable (default:
    archiver-backed collaborators).
    """
    source = data_source or ArchiverDataSource()
    frame_labeler = labeler or CalendarFrameLabeler()

    line = cells[0].line
    # Corpus-fixed machine tag (A4): with pin_machine the calendar supplies mode only and can't
    # veto rows via its (unreliable) machine prefix. The cells must then share one machine, since
    # the whole labeled frame is tagged with it.
    machine: str | None = None
    if config.data.pin_machine:
        machines = {c.machine for c in cells}
        if len(machines) != 1:
            raise ValueError(f"pin_machine needs cells sharing one machine; got {sorted(machines)}")
        machine = cells[0].machine
    target = target_for(line)
    df = source.get_data(config.data)
    if target not in df.columns:
        raise ValueError(f"target {target!r} not in archiver data ({len(df.columns)} cols)")
    return frame_labeler.label(
        df,
        calendar_csv,
        line=line,
        floor=config.data.delivery_floor,
        machine=machine,
        use_taper=config.data.use_taper,
        # Honor the mode-PV knob consistently with retrain.py. A safe no-op on the current
        # corpus (default False, and the mbbi/device PVs aren't present until a re-pull).
        use_mode_pv=config.data.use_mode_pv,
    )
