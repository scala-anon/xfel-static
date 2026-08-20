"""Shared access to the canonical fixtures for the ``tests/contracts`` decision pins.

``tests/golden/`` pins NUMBERS; ``tests/contracts/`` pins DECISIONS -- which columns survive
curation, where the split boundary falls, where the fitting statistics were computed. A pure
refactor moves neither.

The golden fixture is loaded **by path and never retyped**. A hand-rebuilt copy of
``_labeled_frame()`` (wrong RNG draw order, sigma=1.0 instead of 0.3) caused a full false-alarm
investigation on 2026-08-18; see ``.claude/docs/static-golden-suite-design-2026-08-18.md`` §1.
``tests/golden/`` is hook-protected, so this module reaches into it rather than the reverse.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_NUMERIC = REPO_ROOT / "tests" / "golden" / "test_golden_numeric.py"


def _load_golden_module() -> ModuleType:
    """Import ``tests/golden/test_golden_numeric.py`` as a module, by path.

    ``tests/golden`` has no ``__init__.py`` and the file is not importable by name. Loading it
    executes its module-level ``pytest.importorskip("torch")``, so a torch-less environment
    surfaces as a skip at fixture time rather than a collection error.
    """
    cached = sys.modules.get("_xfel_golden_numeric")
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location("_xfel_golden_numeric", GOLDEN_NUMERIC)
    if spec is None or spec.loader is None:  # pragma: no cover -- path is committed
        raise RuntimeError(f"cannot load the golden fixture module from {GOLDEN_NUMERIC}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_xfel_golden_numeric"] = module
    spec.loader.exec_module(module)
    return module


# --- determinism ----------------------------------------------------------------------------
# Pinned HERE rather than in CI, because a green run on a differently-configured box is worth
# nothing. Three knobs, and the third is the one that actually bites: `device="auto"` resolves to
# CUDA on a GPU node (`trainer.resolve_device`), so a GPU box would run a DIFFERENT computation and
# still report green. `require_cpu_device` asserts the resolution instead of assuming it.
#
# No global seed. Seeding in a conftest hides which test depends on which seed; the code seeds at
# the call site and the tests do the same.
#
# Recorded for diagnosability after a torch upgrade: these pins were established against
# torch 2.12.1+cpu.


@pytest.fixture(scope="session", autouse=True)
def _deterministic_torch():
    """Single-threaded, deterministic-algorithm torch for the whole contracts session.

    Skipped silently where torch is absent -- most tests here are pure pandas. State is restored
    afterwards so this cannot leak into the rest of the suite.
    """
    torch = pytest.importorskip("torch", reason="torch absent; contracts tests run without it")
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic)


@pytest.fixture
def require_cpu_device():
    """The resolved torch device, asserted to be CPU.

    Any test that trains must take this fixture. Without the assertion a GPU box silently runs a
    different computation and the test still passes -- the exact failure mode this suite exists to
    make impossible.
    """
    pytest.importorskip("torch")
    from xfel.train.trainer import resolve_device

    device = resolve_device("cpu")
    assert device.type == "cpu", (
        f"device resolved to {device!r}, not cpu -- pins are not comparable"
    )
    return device


@pytest.fixture(scope="session")
def golden_module() -> ModuleType:
    """The golden numeric module, so its fixture and config are used rather than reproduced."""
    return _load_golden_module()


@pytest.fixture(scope="session")
def labeled_frame(golden_module: ModuleType):
    """The canonical 240-row synthetic frame: 2 modes interleaved, 6 noise features, seed 0."""
    return golden_module._labeled_frame()


@pytest.fixture(scope="session")
def ablation_cfg(golden_module: ModuleType):
    """The golden's ``sase_hxr`` config: test_fraction=0.25, embargo=0s, 3 epochs, tiny net."""
    return golden_module._ablation_cfg()
