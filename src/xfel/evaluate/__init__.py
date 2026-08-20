"""Evaluation pillar -- per-mode metrics, plots, MLflow tracking, fusion, and the data census.

The package ``__init__`` is intentionally import-light: metrics/plots/tracking pull torch or
matplotlib, so import them from their submodules (``evaluate.metrics`` etc.) rather than the
package root. This keeps the stdlib-light ``census`` subpackage -- and therefore the ``xfel
census`` command -- importable without the science stack.
"""

from __future__ import annotations
