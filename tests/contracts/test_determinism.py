"""The environment these pins were measured in, asserted rather than assumed.

Every number in ``tests/golden/`` and ``tests/contracts/`` is only meaningful if the machine
running it computes what the machine that measured it computed. Three things were true then and
are guaranteed by ``conftest.py`` now: one thread, deterministic algorithms, CPU.

The third is the one that actually bites. ``device="auto"`` resolves to CUDA on a GPU node
(``trainer.resolve_device``), so a GPU box would run a **different computation** and still report
green -- a silent divergence, not a failure. Asserting the resolution is what closes that.

Measured against torch 2.12.1+cpu. Recorded so a post-upgrade failure is diagnosable rather than
mysterious.
"""

from __future__ import annotations

import numpy as np
import pytest
from contracts.fixtures import edge_cases as ec

torch = pytest.importorskip("torch")


def test_the_device_resolves_to_cpu(require_cpu_device):
    """The fixture does the asserting; this test exists so it actually runs.

    An unused fixture guarantees nothing. If a contracts test ever trains, it must take
    ``require_cpu_device`` too.
    """
    assert require_cpu_device.type == "cpu"


def test_torch_runs_single_threaded():
    """Thread count changes reduction order, which changes the last bits of a float sum.

    The golden happened to pass at ``OMP_NUM_THREADS=1`` and ``=8`` when it was measured, but that
    was luck plus a small fixture -- it was guaranteed by nothing. Now it is.
    """
    assert torch.get_num_threads() == 1


def test_deterministic_algorithms_are_enabled():
    """Non-deterministic kernels are a legitimate way for a pinned value to move between runs on
    the same machine. Turning them off makes a moved value mean a code change."""
    assert torch.are_deterministic_algorithms_enabled()


def test_the_synthetic_fixture_is_reproducible():
    """The fixture is the substrate for every pin, so its own reproducibility is prerequisite.

    Exact equality, not a tolerance: ``default_rng(0)`` is a specified bit-stream, and a tolerance
    here would hide a changed draw order -- the exact defect that caused the 2026-08-18 false alarm.
    """
    a = ec.base_frame()
    b = ec.base_frame()
    for col in [*ec.FEATS, ec.TARGET]:
        assert np.array_equal(a[col].to_numpy(), b[col].to_numpy()), f"{col} is not reproducible"


def test_a_different_seed_gives_a_different_fixture():
    """The control for the test above: if every seed gave the same frame, reproducibility would be
    trivially true and would prove nothing about the generator."""
    a = ec.base_frame(seed=0)
    b = ec.base_frame(seed=1)
    assert not np.array_equal(a[ec.TARGET].to_numpy(), b[ec.TARGET].to_numpy())
