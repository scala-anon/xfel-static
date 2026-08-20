"""Cross-tabulate SCHEDULED (calendar) vs DELIVERED (beam) operating mode.

The "why single-source tags fail" analysis. The two axes are deliberately independent: the
scheduled axis is the calendar weak-label; the beam axis is derived from delivery + taper ONLY
(never the calendar), so a disagreement is a genuine schedule-vs-reality gap -- booked-XLEAP
shifts that never delivered (tuning), booked-SASE shifts running real XLEAP taper. Pure pandas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from xfel.core import modes

if TYPE_CHECKING:
    from xfel.core.config.schema import FullConfig
    from xfel.core.contracts import DataSource, FrameLabeler

__all__ = ["beam_mode", "fusion_crosstab", "taper_by_year", "FusionReport", "run_fusion"]

_SCHEDULED = "scheduled_mode"
_DELIVERED = "delivered"
_TAPER = "xleap_detected"
_SEEDING = "seeding_inserted"  # from xfel.preprocess.label.mode_pv (present only when the mode PV was pulled)


def beam_mode(
    labeled_df: pd.DataFrame,
    *,
    delivered_col: str = _DELIVERED,
    taper_col: str = _TAPER,
    seeding_col: str = _SEEDING,
) -> pd.Series:
    """Beam-truth mode per row from delivery + taper + mode PV only (calendar-independent).

    ``not_delivering`` (below the lasing floor) < ``xleap`` (delivered + taper detected) <
    ``self_seed`` (delivered + mode-PV grating/crystal inserted) < ``delivering`` (delivered,
    none of the above). The mode PV is device-reported truth, so it outranks the taper
    heuristic. Absent taper/seeding columns => that signal reads all-False (no XLEAP/no seed).
    """
    if delivered_col not in labeled_df.columns:
        raise KeyError(f"beam_mode needs the {delivered_col!r} column (run label_archiver first)")
    delivered = labeled_df[delivered_col].to_numpy(dtype=bool)
    if taper_col in labeled_df.columns:
        taper = labeled_df[taper_col].to_numpy(dtype=bool)
    else:
        taper = np.zeros(len(labeled_df), dtype=bool)
    if seeding_col in labeled_df.columns:
        seeding = labeled_df[seeding_col].to_numpy(dtype=bool)
    else:
        seeding = np.zeros(len(labeled_df), dtype=bool)
    mode = np.where(
        ~delivered,
        modes.NOT_DELIVERING,
        np.where(seeding, modes.SELF_SEED, np.where(taper, modes.XLEAP, "delivering")),
    )
    return pd.Series(mode, index=labeled_df.index, name="beam_mode")


def fusion_crosstab(
    labeled_df: pd.DataFrame, *, scheduled_col: str = _SCHEDULED, normalize: bool = False
) -> pd.DataFrame:
    """Row counts per ``(scheduled_mode, beam_mode)``; ``normalize`` => per-scheduled-mode fractions."""
    if scheduled_col not in labeled_df.columns:
        raise KeyError(
            f"fusion crosstab needs the {scheduled_col!r} column (run label_archiver first)"
        )
    return pd.crosstab(
        labeled_df[scheduled_col],
        beam_mode(labeled_df),
        normalize=("index" if normalize else False),
    )


def taper_by_year(labeled_df: pd.DataFrame, *, scheduled_col: str = _SCHEDULED) -> pd.DataFrame:
    """Per calendar year: total rows, scheduled-XLEAP rows, beam-detected-XLEAP rows.

    Discriminates "calendar & beam genuinely disagree" from a detector/era artifact: shows
    whether scheduled-XLEAP windows overlap the corpus at all and when taper actually fires.
    """
    if scheduled_col not in labeled_df.columns:
        raise KeyError(f"taper_by_year needs the {scheduled_col!r} column")
    bm = beam_mode(labeled_df)
    per_row = pd.DataFrame(
        {
            "rows": 1,
            "sched_xleap": (labeled_df[scheduled_col] == "xleap").astype(int),
            "beam_xleap": (bm == "xleap").astype(int),
        },
        index=labeled_df.index,
    )
    out = per_row.groupby(labeled_df.index.year).sum()
    out.index.name = "year"
    return out


@dataclass
class FusionReport:
    """Scheduled-vs-delivered cross-tab for one line + the headline disagreements."""

    counts: pd.DataFrame  # scheduled_mode (rows) x beam_mode (cols)
    line: str
    n_rows: int
    by_year: pd.DataFrame = field(default_factory=pd.DataFrame)  # rows/sched_xleap/beam_xleap

    def summary(self) -> str:
        """Counts + per-scheduled-mode breakdown + per-year taper, flagging the disagreements."""
        cols = list(self.counts.columns)
        lines = [
            f"[xfel fusion] line={self.line}  rows={self.n_rows:,}  "
            "(scheduled calendar mode vs beam-delivered mode)",
            "",
            "  counts (rows=scheduled, cols=beam):",
        ]
        lines.extend(_render_counts(self.counts, indent="    "))
        lines.append("")
        lines.append("  per scheduled mode -- where the beam actually went (row %):")
        for sched, crow in self.counts.iterrows():
            total = float(crow.sum())
            breakdown = "  ".join(
                f"{c}={100 * crow[c] / total:.0f}%" for c in cols if total and crow[c] > 0
            )
            # A scheduled mode whose delivered mode isn't "itself" is the failure story.
            off = _disagreement_note(str(sched), crow)
            lines.append(f"    {str(sched):<16} {breakdown}{off}")
        if not self.by_year.empty:
            lines.append("")
            lines.append("  per year -- rows / scheduled-XLEAP / beam-detected-XLEAP:")
            for year, r in self.by_year.iterrows():
                lines.append(
                    f"    {int(year)}   rows={int(r['rows']):>10,}   "
                    f"sched_xleap={int(r['sched_xleap']):>7,}   "
                    f"beam_xleap={int(r['beam_xleap']):>7,}"
                )
        return "\n".join(lines)


def _render_counts(counts: pd.DataFrame, *, indent: str) -> list[str]:
    """Fixed-width count table with a header row of beam-mode column names."""
    cols = [str(c) for c in counts.columns]
    header = f"{indent}{'scheduled':<16} " + " ".join(f"{c:>15}" for c in cols)
    out = [header, f"{indent}{'-' * (16 + 16 * len(cols))}"]
    for sched, row in counts.iterrows():
        out.append(f"{indent}{str(sched):<16} " + " ".join(f"{int(row[c]):>15,}" for c in cols))
    return out


def _disagreement_note(scheduled: str, counts_row: pd.Series) -> str:
    """Flag scheduled modes that mostly delivered something other than themselves.

    Reports the raw count too -- for a rare mode a 0% can be 3/6528, which round-to-0 hides.
    """
    total = int(counts_row.sum())
    if total == 0:
        return ""
    n = int(counts_row.get(modes.XLEAP, 0))
    frac = n / total
    # xleap booked but mostly not_delivering/plain = the canonical single-source-tag failure.
    if scheduled == modes.XLEAP and frac < 0.5:
        return f"   <-- only {n:,} of {total:,} rows ({100 * frac:.1f}%) actually tapered"
    if scheduled == modes.SASE and frac > 0.05:
        return f"   <-- {n:,} rows ({100 * frac:.0f}%) ran XLEAP taper off-schedule"
    return ""


def run_fusion(
    config: FullConfig,
    line: str,
    *,
    calendar_csv: str | Path,
    plots_dir: str | Path | None = None,
    data_source: "DataSource | None" = None,
    labeler: "FrameLabeler | None" = None,
) -> FusionReport:
    """Load -> label (with taper) -> cross-tab scheduled vs delivered mode for one line.

    The data source and labeler are injectable (default: archiver-backed collaborators), matching
    the train/ablation drivers. ``plots_dir`` writes an annotated heatmap of the
    row-normalized cross-tab.
    """
    from xfel.ingest.collector import ArchiverDataSource
    from xfel.preprocess.label.labeler import CalendarFrameLabeler

    source = data_source or ArchiverDataSource()
    frame_labeler = labeler or CalendarFrameLabeler()

    df = source.get_data(config.data)
    labeled = frame_labeler.label(
        df,
        calendar_csv,
        line=line,
        floor=config.data.delivery_floor,
        use_taper=True,  # the beam axis needs xleap_detected
        use_mode_pv=True,  # adds the self-seed/SASE axis; safe no-op if the mode PV wasn't pulled
    )
    counts = fusion_crosstab(labeled)
    report = FusionReport(
        counts=counts, line=line, n_rows=len(labeled), by_year=taper_by_year(labeled)
    )

    if plots_dir is not None:
        from xfel.evaluate.plots import plot_fusion_heatmap

        outdir = Path(plots_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        plot_fusion_heatmap(
            counts,
            path=outdir / f"fusion_{line.lower()}.png",
            title=f"{line}: scheduled (calendar) vs delivered (beam) mode",
        )
    return report
