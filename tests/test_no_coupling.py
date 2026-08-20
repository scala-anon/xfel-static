"""Import contract: stdlib-only stages don't pull the science stack.

Core stages must import with zero numpy/pandas/scipy/torch/meme so a lightweight
command (`xfel census`) never drags in another stage's heavy deps. Runs in a
subprocess whose meta_path blocks forbidden imports.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_STDLIB_ONLY_MODULES = [
    "xfel.core.beamlines",
    "xfel.core.config",
    "xfel.preprocess.label",
    "xfel.preprocess.label.calendar",
    "xfel.preprocess.label.keywords",
    "xfel.evaluate.census.common",
    "xfel.evaluate.census.calendar_census",
    "xfel.core.paths",
]

_FORBIDDEN = ["numpy", "pandas", "scipy", "torch", "meme", "sklearn"]


def test_stdlib_stages_import_without_science_stack():
    script = textwrap.dedent(f"""
        import sys, importlib.abc, importlib.machinery

        FORBIDDEN = {_FORBIDDEN!r}

        class _Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                top = name.split(".")[0]
                if top in FORBIDDEN:
                    raise ImportError(f"BLOCKED heavy import: {{name}}")
                return None

        sys.meta_path.insert(0, _Blocker())

        for mod in {_STDLIB_ONLY_MODULES!r}:
            importlib.import_module(mod)

        # sanity: the blocker really works
        try:
            import numpy  # noqa: F401
        except ImportError:
            pass
        else:
            raise SystemExit("blocker inactive: numpy imported")

        print("OK")
    """)
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, f"stdlib-only import contract violated:\n{result.stderr}"
    assert "OK" in result.stdout
