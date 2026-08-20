"""Fixture C -- one small readable frame per behavior, so a failure names one rule.

Every frame here is small enough to reason about by hand, with one hard size floor:
``clip_outliers_iqr`` has ``min_samples=100`` and silently SKIPS a column with fewer finite values
than that -- no fence, no report entry, nothing clipped.

⚠ The 100 rows are counted in the **fit block**, not in the frame. With the shipped
``fit_fences_on_train=True`` the fit frame is ``train_fit_block``, so at ``test_fraction=0.25`` a
frame needs at least 134 rows before any fence exists at all. Measured here on 2026-08-18: a
120-row frame produces an EMPTY ``outlier_report``. :func:`base_frame` therefore defaults to 160
rows (fit block 120), and a 20-row "outlier" fixture would have tested precisely nothing.

The last one, :func:`holdout_only_outlier`, is the teeth of CLAUDE.md invariant 2: an extreme value
present ONLY in the held-out block must not move the fitted fences. With the leaky
``fit_fences_on_train=False`` it moves them; with the shipped default it does not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xfel.preprocess.features import feature_list, target_for

__all__ = [
    "LINE",
    "MODE_COL",
    "TARGET",
    "FEATS",
    "base_frame",
    "constant_column",
    "near_constant_column",
    "target_above_cap",
    "target_below_floor",
    "duplicate_timestamp",
    "duplicate_at_split_boundary",
    "value_beyond_fence",
    "cell_with_one_row",
    "holdout_only_outlier",
]

LINE = "HXR"
MODE_COL = "primary_class"
TARGET = target_for(LINE)
#: Four real PV names, so the frames go through the real candidate list rather than made-up columns.
FEATS = tuple(feature_list(LINE)[:4])


def base_frame(
    n_rows: int = 160,
    *,
    seed: int = 0,
    mode: str = "sase",
    start: str = "2026-02-01 00:00:00",
    tz: str = "US/Pacific",
) -> pd.DataFrame:
    """A clean, well-behaved single-cell frame. Every other fixture perturbs exactly one thing.

    ``N(0, 1)`` features and an ``abs(N(1.0, 0.2))`` target, 1-minute cadence. 160 rows by default
    so the TRAIN BLOCK (120 at ``test_fraction=0.25``) clears ``min_samples=100`` and the Tukey
    fences actually fit -- see the module docstring.
    """
    rng = np.random.default_rng(seed)
    data = {pv: rng.normal(0.0, 1.0, size=n_rows) for pv in FEATS}
    data[TARGET] = np.abs(rng.normal(1.0, 0.2, size=n_rows))
    frame = pd.DataFrame(data, index=pd.date_range(start, periods=n_rows, freq="1min", tz=tz))
    frame[MODE_COL] = mode
    frame["line"] = LINE
    frame["machine"] = "NC"
    frame["delivered"] = True
    return frame


def constant_column(column: str = FEATS[0], value: float = 3.5) -> pd.DataFrame:
    """``column`` is exactly constant -> the absolute-range rule flags it ``"constant"``."""
    frame = base_frame()
    frame[column] = value
    return frame


def near_constant_column(column: str = FEATS[0], *, high_fraction: float = 0.08) -> pd.DataFrame:
    """``column`` is two-level machine state: WIDE range, ~zero IQR inside the dominant level.

    This is the ``relative_iqr`` rule, and it means something different from ``constant``: the
    column carries plenty of information (which configuration the machine is in), it just does not
    vary within one. That distinction is why ``detect_low_variability_pvs`` reports ``kinds``.

    ⚠ The levels must be IMBALANCED. Measured 2026-08-18: a 50/50 split puts P25 and P75 on
    opposite levels, so ``IQR/range`` is 1.0 and the rule does NOT fire -- a balanced fixture
    tests nothing. ``high_fraction=0.08`` mirrors the real case the rule was written for: a PV that
    only moves during XLEAP, ~8% of rows. Then P25=P75=low, P99=high, and the ratio is ~1e-5.

    The high block is placed FIRST so it lands inside the train block; with
    ``fit_selection_on_train=True`` a high block in the tail would be invisible to selection and
    the column would drop as ``"constant"`` instead -- the right answer to a different question.
    """
    frame = base_frame()
    n = len(frame)
    n_high = max(int(round(n * high_fraction)), 2)
    level = np.where(np.arange(n) < n_high, 100.0, 0.0)
    frame[column] = level + np.random.default_rng(7).normal(0.0, 1e-3, size=n)
    return frame


def target_above_cap(cap: float = 1.5, n_over: int = 10) -> tuple[pd.DataFrame, float, int]:
    """``n_over`` target rows pushed above ``cap``. Returns ``(frame, cap, n_over)``.

    The expected behavior is **capped, not dropped** -- the row survives with a clipped value and
    the count appears in ``validity_cap_report``.
    """
    frame = base_frame()
    frame.iloc[:n_over, frame.columns.get_loc(TARGET)] = cap + 2.0
    return frame, cap, n_over


def target_below_floor(floor: float = 0.05, n_under: int = 10) -> tuple[pd.DataFrame, float, int]:
    """``n_under`` target rows pushed below the delivery floor. Returns ``(frame, floor, n_under)``.

    The expected behavior is **dropped, not capped** -- and the drop happens in LABELING, not in
    preprocessing: ``add_delivery_flag`` sets ``delivered=False``, the gate relabels those rows
    ``not_delivering``, and ``select_cell_rows`` then leaves them out of the cell. Preprocessing
    never sees them. The fixture marks them so a test can assert the mechanism, not just the count.
    """
    frame = base_frame()
    idx = frame.index[:n_under]
    frame.loc[idx, TARGET] = floor / 10.0
    return frame, floor, n_under


def duplicate_timestamp(n_dupes: int = 3) -> pd.DataFrame:
    """``n_dupes`` timestamps appear twice, so the index is no longer unique.

    A duplicated 1 Hz snapshot is a pull artifact, and it matters because the time split cuts by
    ROW POSITION: two rows at the same instant can land on opposite sides of the boundary, which
    makes ``train.index.max() < test.index.min()`` false without any random splitting involved.
    """
    frame = base_frame()
    dupes = frame.iloc[:n_dupes].copy()
    return pd.concat([frame, dupes]).sort_index()


def duplicate_at_split_boundary(*, test_fraction: float = 0.25) -> pd.DataFrame:
    """A frame whose duplicated timestamp sits exactly ON the train/test boundary.

    The sharper version of :func:`duplicate_timestamp`. ``TimeBasedSplit`` cuts by row POSITION,
    so the two copies land on opposite sides and ``train.index.max() == test.index.min()`` --
    the chronological guarantee fails while every row is still in time order. Nothing in the
    pipeline rejects this; the fixture exists so that fact is pinned rather than assumed.
    """
    frame = base_frame()
    n = len(frame)
    boundary_pos = n - int(round(n * test_fraction))
    dupe = frame.iloc[[boundary_pos]].copy()
    return pd.concat([frame, dupe]).sort_index()


def value_beyond_fence(column: str = FEATS[0], magnitude: float = 50.0) -> pd.DataFrame:
    """One value on ``column`` sits far outside its Tukey fence.

    Expected: **clipped and counted, row retained.** ``clip_outliers_iqr`` caps the value into the
    fence and records ``n_outliers`` -- it does not drop the row, because dropping would tear a
    hole in the DatetimeIndex the leakage-safe split depends on.
    """
    frame = base_frame()
    frame.iloc[0, frame.columns.get_loc(column)] = magnitude
    return frame


def cell_with_one_row() -> pd.DataFrame:
    """Two cells where the second has a single row -- below the 2-row floor ``prepare_cells`` needs.

    Expected: the sparse cell is **skipped with a note**, and the run continues. A crash here would
    mean one thin mode could take down a whole comparison.
    """
    frame = base_frame(mode="sase")
    lone = base_frame(n_rows=1, seed=99, mode="xleap", start="2026-02-01 04:00:00")
    return pd.concat([frame, lone]).sort_index()


def holdout_only_outlier(
    column: str = FEATS[0],
    magnitude: float = 500.0,
    *,
    test_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(clean, poisoned)`` -- identical except for one extreme value in the HOLDOUT block.

    This is the fixture that would have caught the leak. The poisoned value sits at the LAST row,
    which is inside the final ``test_fraction`` of the frame by time, so:

    - fitting the fences on the whole frame (``fit_fences_on_train=False``) lets it move them;
    - fitting on the train block (the shipped default) cannot see it at all.

    Both frames are returned so a test compares two runs rather than asserting a bound literal --
    the property is "the holdout had no influence", not "the bound is 4.27".
    """
    clean = base_frame()
    poisoned = clean.copy()
    cut = int(round(len(poisoned) * (1.0 - test_fraction)))
    assert cut < len(poisoned), "fixture must have a holdout block to poison"
    poisoned.iloc[-1, poisoned.columns.get_loc(column)] = magnitude
    return clean, poisoned
