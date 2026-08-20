"""Fixture A -- the golden's own 240-row frame, LOADED not copied.

The design called for copying ``_labeled_frame()`` out of
``tests/golden/test_golden_numeric.py`` verbatim. This module loads it instead, which is strictly
stronger: a verbatim copy is still a second definition, and a second definition is exactly what
caused the 2026-08-18 false alarm. There is one generator in the repo and this module points at it.

Shape (read the generator, do not take this on trust): 240 rows = 2 cycles x 2 modes x 60, a
1-minute DatetimeIndex from 2024-07-01 00:00 US/Pacific, 6 noise features drawn ``N(0, 1)`` from
``feature_list("HXR")[:6]``, target ``abs(N(offset + 1.0, 0.3))`` with offset 0.0 for sase and 5.0
for xleap, ``default_rng(0)``, plus ``primary_class`` / ``line=HXR`` / ``machine=NC`` /
``delivered=True``.

Human-legible on purpose: you can read the generator and know sase ~ 1.0 mJ and xleap ~ 6.0 mJ.

⚠ Loading this module imports the golden module, which runs ``pytest.importorskip("torch")``.
That is intentional -- it is the same skip the golden itself takes -- but it means a torch-less
environment skips anything that depends on this fixture. Tests that need only pandas should use
:mod:`contracts.fixtures.schema_real` or :mod:`contracts.fixtures.edge_cases` instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from contracts.conftest import _load_golden_module

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["labeled_frame", "ablation_cfg", "CELLS", "MODE_COL", "LINE"]

MODE_COL = "primary_class"
LINE = "HXR"
#: The two cells the fixture carries, in the order the golden builds them.
CELLS = (("sase", "HXR", "NC"), ("xleap", "HXR", "NC"))


def labeled_frame(n_block: int = 60, n_cycles: int = 2) -> "pd.DataFrame":
    """The golden's labeled frame. Arguments are passed straight through to the generator."""
    return _load_golden_module()._labeled_frame(n_block=n_block, n_cycles=n_cycles)


def ablation_cfg():
    """The golden's ``sase_hxr`` config: test_fraction=0.25, embargo=0s, 3 epochs, tiny net."""
    return _load_golden_module()._ablation_cfg()
