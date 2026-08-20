"""Concrete :class:`~xfel.core.contracts.FrameLabeler` -- the calendar/delivery fuse."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["CalendarFrameLabeler"]


class CalendarFrameLabeler:
    """Fuses calendar mode + delivery gate (+ optional taper) onto ``primary_class``.

    An injectable seam over :func:`xfel.preprocess.label.fuse.label_archiver`; the drivers receive the
    labeler instead of importing the fuse directly. Keyword semantics mirror ``label_archiver``
    exactly so behaviour is unchanged. ``pandas`` loads inside :meth:`label`.
    """

    def label(
        self,
        df: "pd.DataFrame",
        calendar_csv: Any,
        *,
        line: str,
        floor: float,
        machine: str | None = None,
        use_taper: bool,
        use_mode_pv: bool = False,
    ) -> "pd.DataFrame":
        """Return ``df`` with ``primary_class`` fused for ``line`` (delivery floor, taper, mode-PV).

        ``machine`` fixes the machine tag to the corpus identity (calendar supplies mode only);
        ``None`` keeps the legacy calendar-derived tag. See :func:`label_by_calendar`.
        """
        from xfel.preprocess.label.fuse import label_archiver

        return label_archiver(
            df,
            calendar_csv,
            line=line,
            floor=floor,
            machine=machine,
            use_taper=use_taper,
            use_mode_pv=use_mode_pv,
        )
