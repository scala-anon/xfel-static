"""Causal recent-energy history features -- the inputs of the MONITORING configuration.

⚠⚠ WHAT A MODEL BUILT ON THESE FEATURES IS, AND IS NOT. Every feature here is a function of
*recently measured pulse energy*. A model that consumes them is a **monitor**: it answers "what is
the machine delivering right now / next shot, given what it just delivered". It CANNOT answer the
control question -- "what happens to the intensity if I set X to this other value" -- because the
setting has not been tried and no recent measurement of it exists. So anything fitted on these
features establishes a CEILING and a REFERENCE POINT for the controls-only work in this project; it
does not replace it and must never be written up as if it did.

WHY THE CEILING IS WORTH MEASURING. Every arm in this project predicts intensity from machine
CONTROL SETTINGS at the same instant as the target, and trivial references that consume recent
measured energy (a 200-row rolling mean, plain persistence) beat all of them on both cells. The
configuration the field actually deploys -- including the LUME continual-learning setup this repo
forked from -- fits *to energy*, i.e. it has the readback. Measuring what that configuration
achieves here turns "they have an easier problem" from an assertion into a number.

STRICT CAUSALITY IS THE WHOLE CORRECTNESS ARGUMENT. Every feature at row *t* is built only from
rows STRICTLY EARLIER IN TIME than *t*. Leakage of even a single simultaneous sample would produce
a spectacular and completely meaningless R^2, and it would look like success. Three guards:

  1. :func:`build_history_features` REQUIRES a strictly increasing timestamp vector and raises
     otherwise -- a tie means two rows claim the same instant, and a positional lag across a tie is
     not a lag in time.
  2. Every column is a backward shift or a trailing (``rolling_mean``) reduction; nothing is
     centred, and no column reads index ``t``.
  3. :func:`build_split_history` additionally guarantees no HOLDOUT label ever reaches a TRAINING
     row's features. That is not implied by (1)+(2): the per-cell time split cuts each cell at its
     own row-count boundary, so on SXR the xleap holdout starts ~5 weeks before the sase holdout
     and a sase training row is genuinely later in time than many xleap holdout rows. Building one
     history vector over the union would put held-out labels into training inputs while remaining
     perfectly "causal". Train rows therefore get history built from the TRAIN subsequence alone.

⚠ A ROW WINDOW IS NOT A TIME WINDOW. ``windows=(10, 100)`` means 10 and 100 *delivered rows*, which
is ~1 and ~9 minutes on SASE but far longer on sparsely-delivered XLEAP. Report every window in
wall-clock minutes with :func:`xfel.evaluate.freshness.window_span_minutes` next to its row count --
mislabelling a row window as a time window is precisely what killed claim D on 2026-08-09.

Pure numpy, no corpus, no fitting: like :mod:`xfel.evaluate.freshness` this is a function of
``(ts_ns, y)`` alone, so it is cheap to test exhaustively and cheap to re-derive.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from xfel.evaluate.freshness import rolling_mean

__all__ = [
    "ARM_BLOCKS",
    "BLOCK_NAMES",
    "CORROBORATING_PAIR",
    "PRIMARY_PAIR",
    "HistorySpec",
    "assemble_features",
    "build_history_features",
    "build_split_history",
    "history_feature_names",
    "history_warmup_rows",
    "mode_onehot",
]

NS_PER_MINUTE = 6.0e10


@dataclass(frozen=True)
class HistorySpec:
    """Which recent-energy features to build. Deliberately small and each one justified.

    ``lags``      the previous delivered readings themselves. Lag 1 IS persistence, the reference
                  that already beats every model in this project, so the feature set contains the
                  strongest known baseline as an input rather than pretending to be unaware of it.
    ``windows``   trailing means. A short one (level now) and a long one (level over the last few
                  minutes) -- the smoother the model can lean on when a single shot is noisy.
    ``include_dt``minutes since the previous delivered row. This is the STALENESS of every other
                  column, and without it the model cannot tell a 1-second-old reading from a
                  5-day-old one -- which on XLEAP is a real distinction inside a single refit
                  cycle (500 rows = median ~2 h, p90 ~5 d there). It is built from timestamps only,
                  and the timestamp of the row being predicted is known at prediction time, so it
                  carries no label information.
    """

    lags: tuple[int, ...] = (1, 2)
    windows: tuple[int, ...] = (10, 100)
    include_dt: bool = True

    def __post_init__(self) -> None:
        for name, values in (("lags", self.lags), ("windows", self.windows)):
            for v in values:
                if int(v) != v or v <= 0:
                    raise ValueError(f"{name} must be positive integers; got {values!r}")
        if len(set(self.lags)) != len(self.lags) or len(set(self.windows)) != len(self.windows):
            raise ValueError(f"lags/windows must be unique; got {self.lags!r} / {self.windows!r}")
        if not (self.lags or self.windows or self.include_dt):
            raise ValueError("a HistorySpec with no columns is not a history feature set")


def history_feature_names(spec: HistorySpec) -> tuple[str, ...]:
    """Column names, in the exact order :func:`build_history_features` emits them."""
    names = [f"y_lag{k}" for k in spec.lags]
    names += [f"y_rollmean{w}" for w in spec.windows]
    if spec.include_dt:
        names.append("dt_prev_min")
    return tuple(names)


def history_warmup_rows(spec: HistorySpec) -> int:
    """Rows at the head of a sequence that cannot have every column finite.

    Callers must drop these from a TRAINING matrix (an MLP cannot consume NaN; a
    HistGradientBoosting can, but silently training on a half-empty feature block is not something
    to do by accident) and must confirm they do not reach a scored holdout row.
    """
    return int(max((*spec.lags, *spec.windows), default=0))


def _columns(ts: np.ndarray, y: np.ndarray, spec: HistorySpec) -> np.ndarray:
    """The feature block for ONE already-time-ordered sequence. Every column looks backwards."""
    n = len(y)
    cols: list[np.ndarray] = []
    for k in spec.lags:
        col = np.full(n, np.nan)
        if n > k:
            col[k:] = y[:-k]  # row t reads row t-k; row t itself is never read
        cols.append(col)
    for w in spec.windows:
        cols.append(rolling_mean(y, w))  # trailing mean over [t-w, t), excludes t
    if spec.include_dt:
        col = np.full(n, np.nan)
        if n > 1:
            col[1:] = np.diff(ts.astype(np.float64)) / NS_PER_MINUTE
        cols.append(col)
    return np.column_stack(cols) if cols else np.empty((n, 0), dtype=float)


def build_history_features(
    ts_ns: np.ndarray,
    y: np.ndarray,
    *,
    spec: HistorySpec | None = None,
    group: np.ndarray | None = None,
) -> np.ndarray:
    """``[N, n_features]`` causal history block for a time-ordered stream.

    ``group`` selects the SCOPE of "recent energy", and the choice is not cosmetic:

      ``None``    POOLED -- the beamline's own measurement stream, whatever mode was being
                  delivered. This is what a monitor physically has: the last EM1K0 reading.
      an array    PER-CELL -- each cell's history is built from that cell's rows only. Stronger on
                  a rare mode (a pooled lag at an XLEAP row is usually a SASE pulse, since XLEAP is
                  ~8% of delivery), but it encodes mode identity into the features by construction,
                  which is exactly what a mode-conditioning comparison is trying to measure. Run
                  both; never quote a mode margin from one scope alone.

    Raises if ``ts_ns`` is not strictly increasing. Ties are rejected rather than tolerated: a
    positional lag across two rows sharing a timestamp reads a SIMULTANEOUS measurement, which is
    leakage wearing the costume of a lag.
    """
    spec = spec or HistorySpec()
    ts = np.asarray(ts_ns, dtype="int64")
    y = np.asarray(y, dtype=float)
    if ts.shape != y.shape:
        raise ValueError(f"ts and y must be the same length; got {ts.shape} vs {y.shape}")
    if ts.size > 1:
        gaps = np.diff(ts)
        if np.any(gaps <= 0):
            bad = int(np.sum(gaps <= 0))
            raise ValueError(
                f"timestamps must be strictly increasing; {bad} of {ts.size - 1} steps are not. "
                "Sort the stream first, and treat duplicate timestamps as a labeling contradiction "
                "-- a positional lag across a tie reads a simultaneous row."
            )
    if group is None:
        return _columns(ts, y, spec)

    grp = np.asarray(group)
    if grp.shape != y.shape:
        raise ValueError(f"group must match y; got {grp.shape} vs {y.shape}")
    out = np.full((len(y), len(history_feature_names(spec))), np.nan)
    for g in np.unique(grp):
        sel = grp == g
        out[sel] = _columns(ts[sel], y[sel], spec)  # a subsequence of an increasing ts still is
    return out


def build_split_history(
    ts_ns: np.ndarray,
    y: np.ndarray,
    *,
    is_train: np.ndarray,
    spec: HistorySpec | None = None,
    group: np.ndarray | None = None,
) -> np.ndarray:
    """History for a mixed train/holdout stream with NO holdout label in a training row's features.

    Holdout rows get history from the FULL stream (reaching back into the training block is both
    causal and what a deployed monitor would have). Training rows get history from the TRAINING
    subsequence alone.

    ⚠ Why the second build is not paranoia. The per-cell split cuts each cell at its own row-count
    boundary, so cells cross into holdout at different dates -- on SXR the xleap holdout opens ~5
    weeks before the sase one. A single union-wide build would hand sase *training* rows a lagged
    xleap *holdout* label: strictly earlier in time, and still test-set contamination.

    ⚠ Cost, stated rather than hidden: training-row ``dt_prev_min`` is measured on a stream with the
    interleaved holdout rows removed, so it runs slightly long over the overlap period. That is a
    small distribution shift between the training and scoring feature blocks, and it is the price of
    the guarantee above.
    """
    spec = spec or HistorySpec()
    tr = np.asarray(is_train, dtype=bool)
    if tr.shape != np.asarray(y).shape:
        raise ValueError(f"is_train must match y; got {tr.shape} vs {np.asarray(y).shape}")
    out = build_history_features(ts_ns, y, spec=spec, group=group)
    if tr.any():
        ts = np.asarray(ts_ns, dtype="int64")
        out[tr] = build_history_features(
            ts[tr],
            np.asarray(y, dtype=float)[tr],
            spec=spec,
            group=None if group is None else np.asarray(group)[tr],
        )
    return out


def mode_onehot(modes: Sequence[str], all_modes: Sequence[str]) -> np.ndarray:
    """``[N, n_modes]`` one-hot over the sorted distinct modes.

    Same construction as the ablation's mode flag and ``probe_gbt_surrogate.mode_onehot``, so a
    "does the mode help" margin measured here sits on the same conditioning delivery that D-4/D-9
    (NN) and D-10 (GBT, where the flag came out byte-inert) measured.
    """
    order = {m: i for i, m in enumerate(sorted(set(all_modes)))}
    out = np.zeros((len(modes), len(order)), dtype=np.float64)
    for i, m in enumerate(modes):
        if m not in order:
            raise ValueError(f"mode {m!r} is not in all_modes {sorted(order)}")
        out[i, order[m]] = 1.0
    return out


# --- the arm set --------------------------------------------------------------
BLOCK_NAMES = ("history", "controls", "mode")

# The five arms the experiment is FOR, plus one integrity arm. Order inside each tuple is the
# column order of the assembled matrix and is fixed so two arms that share a block share its
# column positions.
#
# The mode question is answered by a DIFFERENCE, never by a level -- this project has already been
# burned once by quoting a number with no control (the "GBT reframe", where a per-cell GBT's +0.151
# was read as evidence for mode-awareness when it was evidence for model class). So the arms come
# in pairs that differ in exactly one block:
#
#   history_controls_mode - history_controls   <- PRIMARY: does mode help once you have history?
#   history_mode          - history            <- corroborating: same question, controls removed
#   controls_mode         - controls           <- integrity: reproduces D-10's inert mode flag
ARM_BLOCKS: dict[str, tuple[str, ...]] = {
    "controls": ("controls",),
    "history": ("history",),
    "history_controls": ("history", "controls"),
    "history_controls_mode": ("history", "controls", "mode"),
    "history_mode": ("history", "mode"),
    "controls_mode": ("controls", "mode"),
}

PRIMARY_PAIR = ("history_controls_mode", "history_controls")
CORROBORATING_PAIR = ("history_mode", "history")


def assemble_features(blocks: dict[str, np.ndarray], arm: str) -> np.ndarray:
    """Horizontally stack the blocks an arm is defined to see, in ``ARM_BLOCKS`` order."""
    if arm not in ARM_BLOCKS:
        raise ValueError(f"unknown arm {arm!r}; known: {sorted(ARM_BLOCKS)}")
    wanted = ARM_BLOCKS[arm]
    missing = [b for b in wanted if b not in blocks]
    if missing:
        raise ValueError(f"arm {arm!r} needs blocks {missing} that were not supplied")
    parts = [np.atleast_2d(np.asarray(blocks[b], dtype=float)) for b in wanted]
    rows = {p.shape[0] for p in parts}
    if len(rows) != 1:
        raise ValueError(f"arm {arm!r}: blocks disagree on row count: {sorted(rows)}")
    return np.hstack(parts)
