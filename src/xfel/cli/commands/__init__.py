"""One module per ``xfel`` subcommand.

⚠ Nothing here may be imported at package-import time. ``xfel.cli._dispatch`` imports each
command module INSIDE its own if-branch, so ``import xfel.cli`` stays free of pandas/torch/meme
(pinned by ``tests/test_contract.py`` and ``tests/test_no_coupling.py``). A registry populated at
import time -- the obvious refactor -- would break that contract, which is why the if-chain stays.

Split out of ``cli.py`` on 2026-08-18 as a pure symbol move.
"""

from __future__ import annotations
