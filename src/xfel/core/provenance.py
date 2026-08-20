"""Code identity for persisted result artifacts. Stdlib only -- no science deps.

Single-sourced here because every stage that writes a result file needs to stamp *which tree*
produced it: the continual grid asserts code identity before combining cells, and the ablation
dump carries it so a later rerun can be told apart from the run that reached a write-up.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

__all__ = ["git_describe"]


def git_describe() -> str:
    """``git describe --tags --always --dirty`` in a git checkout.

    Falls back to the ``XFEL_CODE_VERSION`` env var or a ``.code_version`` stamp at ``$XFEL_HOME``
    / the repo root: S3DF runs from an rsync'd tree with no ``.git`` (xsync excludes it), so the
    stamp -- written from the local git tree at sync time -- keeps the aggregator's code-identity
    assertion meaningful instead of a vacuous ``"unknown"``.
    """
    try:
        out = subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    env = os.environ.get("XFEL_CODE_VERSION", "").strip()
    if env:
        return env
    home = os.environ.get("XFEL_HOME")
    roots = ([Path(home)] if home else []) + [Path(__file__).resolve().parents[3]]
    for root in roots:
        try:
            text = (root / ".code_version").read_text().strip()
            if text:
                return text
        except OSError:
            pass
    return "unknown"
