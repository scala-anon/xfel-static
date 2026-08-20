"""``xfel`` command-line entry point.

The help text lives in :mod:`xfel.cli.usage`, the shared flag wiring in :mod:`xfel.cli.args`, and
one subcommand per module under :mod:`xfel.cli.commands`. This module holds only the dispatch.

⚠ The if-chain in :func:`_dispatch` is deliberate and must stay. Each branch imports its command
module at CALL time, so ``import xfel.cli`` pulls no pandas/torch/meme -- the contract pinned by
``tests/test_contract.py`` and ``tests/test_no_coupling.py``. Replacing the chain with a
``{name: handler}`` registry would import every command at module load and break it.

Split out of the single-file ``cli.py`` on 2026-08-18 as a pure symbol move; ``main`` is
re-exported here so ``xfel = "xfel.cli:main"`` in ``pyproject.toml`` still resolves and
``from xfel import cli; cli.main([...])`` is unchanged.
"""

from __future__ import annotations

import sys

from xfel.cli.usage import USAGE

__all__ = ["main"]

_USAGE = USAGE


# Loaders are thunks so importing this module never imports pandas/torch/meme.
def _dispatch(cmd: str):
    if cmd == "config":
        from xfel.cli.commands.config_cmd import _config_cmd

        return _config_cmd
    if cmd == "doctor":
        from xfel.cli.commands.doctor_cmd import _doctor_cmd

        return _doctor_cmd
    if cmd == "cache":
        from xfel.cli.commands.cache_cmd import _cache_cmd

        return _cache_cmd
    if cmd == "census":
        from xfel.evaluate.census.calendar_census import main

        return main
    if cmd == "census-archiver":
        from xfel.evaluate.census.archiver_census import main

        return main
    if cmd == "label":
        from xfel.preprocess.label.export_calendar import main

        return main
    if cmd == "collect":
        from xfel.ingest.snapshots.__main__ import main

        return main
    if cmd == "train":
        from xfel.cli.commands.train_cmd import _train_cmd

        return _train_cmd
    if cmd == "run":
        from xfel.cli.commands.run_cmd import _run_cmd

        return _run_cmd
    if cmd == "ablation":
        from xfel.cli.commands.ablation_cmd import _ablation_cmd

        return _ablation_cmd
    if cmd == "fusion":
        from xfel.cli.commands.fusion_cmd import _fusion_cmd

        return _fusion_cmd
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    handler = _dispatch(cmd)
    if handler is None:
        print(f"unknown subcommand: {cmd!r}\n{_USAGE}", file=sys.stderr)
        return 2
    return handler(rest)
