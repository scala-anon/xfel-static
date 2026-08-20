"""Fixture B -- synthetic VALUES on the real SXR schema.

Schema-realism and data-realism are separable, and that is what makes a real-data fixture
unnecessary here. This frame carries all 280 real PV names from ``feature_list("SXR")``, the real
target ``EM1K0:GMD:HPS:milliJoulesPerPulse``, the real 1 Hz cadence and the real tag columns --
and not one real measurement. No ``XFEL_DATA_ROOT``, no S3DF, nothing to commit but this file.

Its job is the realistic-WIDTH case: curation over 280 candidates rather than 6, so ``input_dim``
and the drop rules are exercised at the shape the pipeline actually runs at.

The generator is deliberate about which columns move:

- most PVs are ``N(mu, sigma)`` with per-column mu/sigma, so they survive curation
- ``CONSTANT_PVS`` are exactly constant -> dropped by the absolute-range rule
- ``PIECEWISE_PVS`` are two-level machine state (wide range, tiny within-level IQR) -> dropped by
  the relative-IQR rule, which is the class the retention knobs exist to rescue. ⚠ The levels are
  IMBALANCED on purpose: a 50/50 split puts P25 and P75 on opposite levels, ``IQR/range`` comes out
  1.0, and the rule does not fire at all (measured 2026-08-18). ``_PIECEWISE_HIGH_FRACTION`` mirrors
  the real case -- a PV that only moves during XLEAP, ~8% of rows
- the target is ``abs(N(mu, sigma))`` per mode, so sase and xleap sit at different levels

Everything is drawn from one ``default_rng(seed)`` in a fixed order. Change the order and every
downstream pin moves -- treat the generator as append-only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from xfel.preprocess.features import feature_list, target_for

__all__ = [
    "LINE",
    "MODE_COL",
    "CONSTANT_PVS",
    "PIECEWISE_PVS",
    "schema_real_frame",
]

LINE = "SXR"
MODE_COL = "primary_class"

#: Made exactly constant, so the ``constant`` rule fires. Chosen by POSITION in the feature list
#: rather than by name, so the fixture does not silently stop exercising the rule if a PV is
#: renamed -- and so this file states no opinion about which real PVs are dull.
_CONSTANT_POSITIONS = (3, 17, 41)
#: Made two-level piecewise-constant, so the ``relative_iqr`` rule fires. This is the class the
#: configuration-retention experiment is about: WIDE range, ~zero IQR inside each level.
_PIECEWISE_POSITIONS = (5, 23)
#: Share of rows at the HIGH level. Small, and at the FRONT of the frame so it sits inside the
#: train block -- a high block in the tail is invisible to selection under
#: ``fit_selection_on_train=True`` and the column would drop as ``"constant"`` instead.
_PIECEWISE_HIGH_FRACTION = 0.08

_ALL_PVS = feature_list(LINE)
CONSTANT_PVS = tuple(_ALL_PVS[i] for i in _CONSTANT_POSITIONS)
PIECEWISE_PVS = tuple(_ALL_PVS[i] for i in _PIECEWISE_POSITIONS)


def schema_real_frame(
    n_rows: int = 600,
    *,
    seed: int = 0,
    xleap_fraction: float = 0.25,
    start: str = "2026-01-05 00:00:00",
    tz: str = "US/Pacific",
) -> pd.DataFrame:
    """A time-indexed frame with the real SXR schema and synthetic values.

    ``n_rows`` rows at 1 Hz from ``start``. The first ``(1 - xleap_fraction)`` share of each
    contiguous half is sase and the rest xleap, interleaved in two blocks so the per-cell time
    split has something to cut. Defaults give 600 rows -- above ``clip_outliers_iqr``'s
    ``min_samples=100``, so the Tukey fences actually fit.
    """
    if not 0.0 < xleap_fraction < 1.0:
        raise ValueError(f"xleap_fraction must be in (0, 1), got {xleap_fraction}")

    rng = np.random.default_rng(seed)
    target = target_for(LINE)

    # Two interleaved blocks so each cell's rows are non-contiguous in time -- the geometry that
    # makes cell_safe_fit_block differ from the union cut.
    per_block = n_rows // 2
    n_xleap = int(round(per_block * xleap_fraction))
    modes: list[str] = []
    for _block in range(2):
        modes.extend(["sase"] * (per_block - n_xleap))
        modes.extend(["xleap"] * n_xleap)
    modes.extend(["sase"] * (n_rows - len(modes)))
    mode_arr = np.array(modes)

    columns: dict[str, np.ndarray] = {}
    for pv in _ALL_PVS:
        if pv in CONSTANT_PVS:
            columns[pv] = np.full(n_rows, float(rng.uniform(-5.0, 5.0)))
        elif pv in PIECEWISE_PVS:
            # Two widely-separated levels with negligible jitter, the high one a small minority at
            # the front: range is O(100) while P75 - P25 is O(1e-3), so IQR/range lands far below
            # the 0.01 threshold. See _PIECEWISE_HIGH_FRACTION for why it must be a minority.
            n_high = max(int(round(n_rows * _PIECEWISE_HIGH_FRACTION)), 2)
            level = np.where(np.arange(n_rows) < n_high, 100.0, 0.0)
            columns[pv] = level + rng.normal(0.0, 1e-3, size=n_rows)
        else:
            mu = float(rng.uniform(-10.0, 10.0))
            sigma = float(rng.uniform(0.5, 3.0))
            columns[pv] = rng.normal(mu, sigma, size=n_rows)

    # Target: mode-dependent level, non-negative like the real GMD reading.
    offset = np.where(mode_arr == "xleap", 4.0, 1.0)
    columns[target] = np.abs(rng.normal(offset, 0.3, size=n_rows))

    index = pd.date_range(start, periods=n_rows, freq="1s", tz=tz)
    frame = pd.DataFrame(columns, index=index)
    frame[MODE_COL] = mode_arr
    frame["line"] = LINE
    frame["machine"] = "SC"
    frame["delivered"] = True
    return frame
