"""Decision pins for the static pipeline.

This file exists for one mechanical reason. ``tests/`` and ``tests/contracts/`` each carry a
``conftest.py``, and under pytest's default ``prepend`` import mode a conftest in a directory with
no ``__init__.py`` is imported under the bare module name ``conftest`` -- so the second one to load
would shadow the first, and ``from conftest import load_script`` in a top-level test would resolve
to this package's conftest instead. Making ``contracts`` a package names this one
``contracts.conftest``, and the collision goes away.
"""

from __future__ import annotations
