"""The stdlib-only core must import without the scientific stack.

Runs in a fresh subprocess: this process already has torch/pandas loaded by other
tests, so an in-process sys.modules check would be meaningless. A failure means a
core module grew a top-level import numpy/pandas/torch.
"""

from __future__ import annotations

import subprocess
import sys

_CORE_MODULES = [
    "xfel",
    "xfel.core.beamlines",
    "xfel.core.config",
    "xfel.core.paths",
    "xfel.core.contracts",
    "xfel.evaluate.census.common",
    "xfel.evaluate.census.calendar_census",
    "xfel.preprocess.label.calendar",
    "xfel.preprocess.label.keywords",
    "xfel.cli",
]

_HEAVY = ("numpy", "pandas", "scipy", "torch", "sklearn", "river")


def test_core_imports_pull_no_heavy_stack():
    imports = "; ".join(f"import {m}" for m in _CORE_MODULES)
    heavy = ", ".join(f"'{h}'" for h in _HEAVY)
    code = (
        f"import sys; {imports}; "
        f"loaded=[m for m in ({heavy},) if m in sys.modules]; "
        "sys.exit(0 if not loaded else ('LOADED: ' + ','.join(loaded)))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, f"core import pulled heavy deps: {result.stderr}{result.stdout}"
