"""Repo-wide test helpers.

Right now this holds one thing: **the single place that knows where a script lives.**

``scripts/`` was reorganized by kind on 2026-08-18 (``jobs`` / ``probes`` / ``readers`` / ``data``),
and before that reorganization eight test modules each carried their own hand-rolled
``spec_from_file_location`` block with the path spelled out inline. Moving one script meant finding
and editing all of them. :func:`script_path` resolves a script by NAME across the subdirectories,
so the next move is a change here and nowhere else.

Import these from a test module directly -- ``tests/`` is on ``sys.path`` during collection::

    from conftest import load_script, script_path

    reader = load_script("plot_walkforward_nn")
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"

#: Ordered so a name is looked for where it is most likely to be. Names are unique across all
#: four, and :func:`script_path` fails loudly if that ever stops being true.
SCRIPT_DIRS = ("probes", "readers", "postrun", "data", "jobs")

__all__ = ["REPO_ROOT", "SCRIPTS_ROOT", "SCRIPT_DIRS", "script_path", "load_script"]


def script_path(name: str) -> Path:
    """Absolute path to ``scripts/**/<name>``, searching the by-kind subdirectories.

    ``name`` may carry its extension (``plot_x.py``) or not (``plot_x``, which implies ``.py``).
    Raises ``FileNotFoundError`` naming where it looked -- a test that silently skipped a missing
    script would pass while testing nothing.
    """
    filename = name if "." in Path(name).name else f"{name}.py"
    hits = [p for d in SCRIPT_DIRS if (p := SCRIPTS_ROOT / d / filename).is_file()]
    if not hits:
        looked = ", ".join(f"scripts/{d}/" for d in SCRIPT_DIRS)
        raise FileNotFoundError(f"no script named {filename!r}; looked in {looked}")
    if len(hits) > 1:
        found = ", ".join(str(p.relative_to(REPO_ROOT)) for p in hits)
        raise RuntimeError(f"{filename!r} is ambiguous across script kinds: {found}")
    return hits[0]


def load_script(name: str, *, module_name: str | None = None) -> ModuleType:
    """Import ``scripts/**/<name>`` as a module and return it.

    ⚠ The module is registered in ``sys.modules`` BEFORE ``exec_module``, and that ordering is
    load-bearing: these scripts use ``from __future__ import annotations``, which leaves a
    ``@dataclass``'s field types as strings, and ``dataclasses`` resolves them through
    ``sys.modules[cls.__module__]`` -- ``None`` for a module that was never registered.

    ``module_name`` defaults to ``_<name>_undertest`` so a loaded script cannot collide with a
    real import of the same name.
    """
    path = script_path(name)
    mod_name = module_name or f"_{path.stem}_undertest"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:  # pragma: no cover -- path was just stat'ed
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module
