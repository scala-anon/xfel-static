"""Fuse scheduled (calendar) and delivered (beam) operating-mode tags onto archiver rows.

Delivered reality wins over the schedule: shifts booked for a mode often don't deliver it.
Import directly -- not re-exported from ``xfel.preprocess.label``, which stays stdlib-only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from xfel.core import modes
from xfel.core.defaults import DEFAULT_DELIVERY_FLOOR
from xfel.evaluate.census.common import Event, load_events
from xfel.preprocess.features import target_for

__all__ = ["label_by_calendar", "add_delivery_flag", "label_archiver", "SASE", "SPECIAL_MODES"]

_TARGET = target_for("HXR")
UNSCHEDULED = "unscheduled"
SASE = modes.SASE
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")

# The SASE-complement's ``special`` set: modes a positive/physics detector legitimately
# claims. SASE is defined as the LEFTOVER -- a delivered (lasing) row not claimed by any of
# these -- so the complement rewrites everything delivered-and-unclaimed to ``sase`` rather
# than dumping it as ``unscheduled`` (which downstream cell-selection silently drops). This
# is what un-degenerates the CL stream on the March pull: without it the calendar gate keeps
# only the ~829 rows a shift literally called "sase" and dumps ~150k delivered rows.
#   - xleap/self_seed/phase_shift: positive delivered-mode detectors (taper / mode-PV).
#   - two_color/two_bunch/fresh_slice/harmonic: calendar physics special modes.
#   - not_delivering: ~lasing; also excluded by the ``delivered`` gate, listed for clarity.
# NOTE: the north-star formula is ``sase = lasing AND steady AND ~special``. We gate on
# ``delivered`` (lasing) only; a per-row ``steady`` gate is a documented future refinement
# (no steadiness signal is plumbed into this frame today) and would only *remove* rows, not
# help populate modes -- off the critical path for un-degenerating the stream.
SPECIAL_MODES: frozenset[str] = frozenset(
    {
        modes.XLEAP,
        modes.SELF_SEED,
        modes.PHASE_SHIFT,
        modes.TWO_COLOR,
        modes.TWO_BUNCH,
        modes.FRESH_SLICE,
        modes.HARMONIC,
        modes.NOT_DELIVERING,
    }
)


def _index_epochs(index: pd.DatetimeIndex) -> np.ndarray:
    """tz-aware index -> UTC POSIX seconds."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"expected a DatetimeIndex, got {type(index).__name__}")
    if index.tz is None:
        raise ValueError("archiver index must be tz-aware")
    # astype("int64")/1e9 assumes ns resolution -> 1000x off on a us/s index.
    return ((index.tz_convert("UTC") - _EPOCH) / pd.Timedelta(seconds=1)).to_numpy()


def label_by_calendar(
    df: pd.DataFrame,
    events: list[Event],
    *,
    line: str,
    mode_col: str = "primary_class",
    machine: str | None = None,
) -> pd.DataFrame:
    """Tag each row with the mode/machine/line scheduled at its timestamp (``unscheduled`` if none).

    ``machine`` fixes the machine tag to the corpus identity (e.g. ``"SC"``) so the calendar
    supplies the MODE only and can never veto a row via a mis-tagged/absent machine. This is
    the single-line-corpus contract (A4): a soft-Xray pull is SC by construction, but the
    calendar's ``NC-``/``SC-`` prefix is unreliable (2026 SXR shifts are 100% NC-tagged though
    the line is physically SC) and calendar GAPS leave rows ``unknown`` -- either way
    :func:`select_cell_rows`' ``machine==`` filter silently drops otherwise-valid rows. When
    ``machine`` is ``None`` the legacy calendar-derived tag is kept (the committed v1 path).
    """
    epochs = _index_epochs(df.index)
    n = len(epochs)
    modes = np.full(n, UNSCHEDULED, dtype=object)
    machines = np.full(n, "unknown", dtype=object)

    if events:
        starts = np.fromiter((e.start for e in events), dtype=np.float64, count=len(events))
        ends = np.fromiter((e.end for e in events), dtype=np.float64, count=len(events))
        ev_modes = np.array([e.mode for e in events], dtype=object)
        ev_machines = np.array([e.machine for e in events], dtype=object)

        # Vectorized interval join; assumes non-overlapping shifts (true for the calendar).
        candidate = np.searchsorted(starts, epochs, side="right") - 1
        covered = (candidate >= 0) & (epochs < ends[candidate.clip(min=0)])
        modes[covered] = ev_modes[candidate[covered]]
        machines[covered] = ev_machines[candidate[covered]]

    out = df.copy()
    out[mode_col] = modes
    out["machine"] = machine if machine is not None else machines
    out["line"] = line
    return out


def add_delivery_flag(
    df: pd.DataFrame, *, target: str = _TARGET, floor: float = DEFAULT_DELIVERY_FLOOR
) -> pd.DataFrame:
    """Add boolean ``delivered``: FEE target above ``floor`` mJ."""
    if target not in df.columns:
        raise KeyError(f"delivery gate needs target column {target!r}")
    out = df.copy()
    # floor is PROVISIONAL -- confirm the real FEE noise floor with David Cesar / Zihan.
    out["delivered"] = pd.to_numeric(out[target], errors="coerce").fillna(0.0) > floor
    return out


def label_archiver(
    df: pd.DataFrame,
    calendar_csv: str | Path,
    *,
    line: str,
    floor: float = DEFAULT_DELIVERY_FLOOR,
    machine: str | None = None,
    gate_not_delivering: bool = True,
    use_taper: bool = False,
    use_mode_pv: bool = False,
    sase_complement: bool = True,
) -> pd.DataFrame:
    """Fuse calendar mode, delivery gate, and (optional) beam-truth detectors into ``primary_class``.

    Keeps the raw calendar tag in ``scheduled_mode``. ``use_taper`` adds
    ``xleap_detected`` / ``n_lasing_und`` and labels ``xleap`` iff the shift was scheduled
    xleap (desired) AND the taper math confirms the lasing K-taper (delivered) -- scheduled
    xleap without a taper demotes to sase; ``use_mode_pv`` adds the undulator mode-state
    columns (``mode_pv_state`` / ``mode_pv_class`` / ``seeding_inserted`` /
    ``sase_confirmed``) and, where the PV is present, promotes self-seeding and
    positively-confirmed SASE. ``use_mode_pv`` is a safe no-op on the pre-re-pull corpus,
    where the mode PV column is absent.

    ``sase_complement`` (default on) runs LAST: every delivered row not claimed by a special
    detector (``~primary_class in`` :data:`SPECIAL_MODES`) is tagged ``sase``. Without it the
    SASE cell holds only rows a calendar shift literally called "sase", and ~150k delivered
    rows fall out as ``unscheduled`` (dropped downstream), collapsing the CL stream to ~1
    populated mode. See :data:`SPECIAL_MODES`.
    """
    events = load_events(calendar_csv, line)
    out = label_by_calendar(df, events, line=line, machine=machine)
    out["scheduled_mode"] = out["primary_class"]
    # SXR delivery gates on the GMD, not the HXR gas detector.
    out = add_delivery_flag(out, target=target_for(line), floor=floor)

    # Precedence: beam truth overrides schedule -- demote non-lasing, then promote real tapers.
    if gate_not_delivering:
        out.loc[~out["delivered"], "primary_class"] = modes.NOT_DELIVERING
    if use_taper:
        from xfel.preprocess.label.taper_label import XLEAP_DETECTED, add_taper_flag

        out = add_taper_flag(out, line=line)
        # XLEAP is operator-driven: label it iff it was DESIRED (the calendar scheduled xleap)
        # AND DELIVERED (the taper math sees the lasing K-taper). Firing on taper alone would
        # promote ordinary SASE K-tapers; the schedule gate enforces "unscheduled => didn't
        # happen". A scheduled-xleap shift whose taper never materialises isn't delivering
        # xleap -> demote it to sase so the complement keeps the (still-lasing) rows as sase.
        desired = out["scheduled_mode"] == modes.XLEAP
        confirmed = out[XLEAP_DETECTED] & out["delivered"]
        out.loc[desired & confirmed, "primary_class"] = modes.XLEAP
        out.loc[desired & ~confirmed & out["delivered"], "primary_class"] = SASE
    if use_mode_pv:
        # Device-reported mode: the authoritative delivered-mode signal (Ernest Williams).
        # Seeded state overrides schedule/taper for the seeding question; a bare SASE
        # confirmation upgrades only rows no positive detector already claimed (xleap/seed).
        from xfel.preprocess.label.mode_pv import (
            PHASE_SHIFT_CONFIRMED,
            POSITIVE_MODES,
            SASE_CONFIRMED,
            SEEDING_INSERTED,
            add_mode_pv_flags,
        )

        out = add_mode_pv_flags(out, line=line)
        out.loc[out[SEEDING_INSERTED] & out["delivered"], "primary_class"] = modes.SELF_SEED
        # Phase-shifter is a positive device mode (crystal OUT & chicane ON); only the device
        # path can see it, so on the mbbi-only path this column is all-False and does nothing.
        out.loc[out[PHASE_SHIFT_CONFIRMED] & out["delivered"], "primary_class"] = modes.PHASE_SHIFT
        confirmed_sase = (
            out[SASE_CONFIRMED] & out["delivered"] & ~out["primary_class"].isin(POSITIVE_MODES)
        )
        out.loc[confirmed_sase, "primary_class"] = SASE

    # SASE-complement (last): SASE is the leftover -- any delivered row not positively claimed
    # as a special mode is SASE. This carries the ~150k delivered-but-unscheduled rows into a
    # populated ``sase`` cell instead of dropping them as ``unscheduled``.
    if sase_complement:
        leftover = out["delivered"] & ~out["primary_class"].isin(SPECIAL_MODES)
        out.loc[leftover, "primary_class"] = SASE
    return out
