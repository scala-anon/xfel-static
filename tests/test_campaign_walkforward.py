"""Unit tests for the campaign walk-forward probe's partitioning and plumbing.

WHY THESE EXIST. This probe decides, on the cluster and only there, WHICH ROWS constitute a
campaign. Everything downstream -- every pair, every transfer number -- is a function of that cut,
and the cut runs exactly once per job. A partition bug is therefore not a wrong number, it is a
whole run of wrong numbers that look plausible, which is the failure mode this project has already
paid for twice.

Three specific hazards are pinned here:

 1. **The gap rule must be DELEGATED, not re-implemented.** ``campaigns`` calls ``era_labels`` so
    that campaigns and eras are the same construct at the same threshold. A second, local gap rule
    would be a second unpinned definition of "contiguous" that drifts from the one the readers use.
 2. **A tz-aware index.** Job 34607522 died on ``TypeError: Invalid comparison between
    dtype=datetime64[ns, US/Pacific] and Timestamp`` after loading the whole corpus, because the
    archiver pull carries local wall-clock while the fixtures were all naive. ``describe`` is the
    date-formatting path in this probe, so it is tested against the corpus's own timezone.
 3. **One definition of the fitting code.** ``_load_sibling`` imports ``fit_once``/``fit_rolling``
    from the sibling probe rather than copying them; two copies is how two runs silently stop being
    comparable. The registration-before-``exec_module`` detail is load-bearing (dataclasses resolve
    annotations through ``sys.modules[cls.__module__]``), so it is pinned too.

No corpus, no S3DF, no SLURM: everything below runs on synthetic row-index/timestamp arrays.
"""

from __future__ import annotations

import dataclasses
import sys
from typing import Any

import numpy as np
import pytest
from conftest import load_script

pd = pytest.importorskip("pandas")

DAY_NS = 86_400 * 10**9


def _load_probe() -> Any:
    return load_script("probe_campaign_walkforward", module_name="_cwf_probe")


def _blocks_ts(sizes: tuple[int, ...], gap_days: float = 40.0) -> np.ndarray:
    """Timestamps for consecutive delivery blocks of ``sizes`` rows, separated by ``gap_days``.

    Within a block rows land every ~43 s, which is the order of the subsampled corpus; between
    blocks the machine is down. Returned as int64 ns, the form every dump carries.
    """
    step = DAY_NS // 2000
    out: list[np.ndarray] = []
    cursor = np.datetime64("2025-01-01", "ns").astype("int64")
    for size in sizes:
        out.append(cursor + np.arange(size, dtype="int64") * step)
        cursor = int(out[-1][-1]) + int(gap_days * DAY_NS)
    return np.concatenate(out)


# --- campaigns(): the cut -----------------------------------------------------
def test_campaigns_delegates_the_gap_rule_to_era_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cut must come from ``era_labels``, not from a second gap rule living in this script.

    Proven by substitution: a stub whose labels contradict any plausible gap rule (the timestamps
    below are perfectly uniform, so a real gap rule would return ONE block) must nonetheless drive
    the output. A re-implementation would ignore the stub and return one block.
    """
    import xfel.evaluate.freshness as freshness

    probe = _load_probe()
    ts = _blocks_ts((6000,))  # uniform: no gap anywhere
    seen: dict[str, Any] = {}

    def fake_era_labels(ts_ns: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        seen["n"] = len(ts_ns)
        return np.array([0] * 2500 + [1] * 3500)

    monkeypatch.setattr(freshness, "era_labels", fake_era_labels)
    blocks = probe.campaigns(ts, min_rows=100)

    assert seen["n"] == len(ts), "era_labels was not consulted with the full timestamp vector"
    assert [len(b) for b in blocks] == [2500, 3500]


def test_campaigns_cuts_where_delivery_stops() -> None:
    """A >30 d down cuts a campaign; a 10 d down does not -- the same threshold eras use."""
    probe = _load_probe()
    assert [len(b) for b in probe.campaigns(_blocks_ts((3000, 4000), gap_days=40.0))] == [
        3000,
        4000,
    ]
    assert [len(b) for b in probe.campaigns(_blocks_ts((3000, 4000), gap_days=10.0))] == [7000]


def test_campaigns_drops_blocks_below_the_minimum() -> None:
    """A few-hundred-row thin month cannot train or score anything; it must not become a pair."""
    probe = _load_probe()
    ts = _blocks_ts((5000, 300, 4000))
    kept = probe.campaigns(ts)
    assert [len(b) for b in kept] == [5000, 4000], "the 300-row campaign was not dropped"


def test_campaigns_threshold_is_inclusive_at_the_boundary() -> None:
    """``>= min_rows`` -- pinned so a refactor cannot quietly shed the boundary campaign."""
    probe = _load_probe()
    ts = _blocks_ts((5000, 2000, 1999))
    assert [len(b) for b in probe.campaigns(ts, min_rows=2000)] == [5000, 2000]


def test_campaigns_default_minimum_is_four_rolling_windows() -> None:
    """A retained campaign must be able to host refits, or ``rolling`` is a cold-start NaN vector."""
    probe = _load_probe()
    assert probe.MIN_CAMPAIGN_ROWS == 2000
    assert probe.MIN_CAMPAIGN_ROWS >= 4 * probe.WINDOW


def test_campaigns_on_a_single_campaign_returns_one_block() -> None:
    """The degenerate corpus: main() must be able to say 'no walk-forward step possible'."""
    probe = _load_probe()
    blocks = probe.campaigns(_blocks_ts((6000,)))
    assert len(blocks) == 1
    assert len(blocks[0]) == 6000


def test_campaigns_on_empty_input_returns_no_blocks() -> None:
    """An empty cell must return [] rather than raising -- main() branches on ``len(blocks) < 2``."""
    probe = _load_probe()
    assert probe.campaigns(np.array([], dtype="int64")) == []


def test_campaigns_returns_row_indices_into_the_original_order() -> None:
    """Blocks index the ROW ORDER, not the timestamps -- main() slices x/y/ts with them."""
    probe = _load_probe()
    ts = _blocks_ts((3000, 3000))
    blocks = probe.campaigns(ts)
    assert blocks[0][0] == 0
    assert blocks[0][-1] == 2999
    assert blocks[1][0] == 3000
    for block in blocks:
        assert np.array_equal(block, np.sort(block)), "a block must stay in chronological order"
    assert np.array_equal(np.concatenate(blocks), np.arange(len(ts)))


# --- describe(): the date labels ---------------------------------------------
def test_describe_handles_a_tz_aware_index() -> None:
    """The corpus index is ``datetime64[ns, US/Pacific]``; this is the shape that killed a job."""
    probe = _load_probe()
    idx = pd.date_range("2025-12-04", periods=100, freq="h", tz="US/Pacific")
    ts = np.asarray(idx.values, dtype="datetime64[ns]").astype("int64")
    assert probe.describe(ts, np.arange(len(ts))) == ("2025-12-04", "2025-12-08")


def test_describe_accepts_the_three_shapes_a_caller_can_plausibly_pass() -> None:
    """int64 ns (what main() builds), raw datetime64, and a tz-aware index all agree.

    main() converts before calling, but a reader reaching for this helper will not, and a helper
    that only works on one of the three is a crash waiting for the next probe.
    """
    probe = _load_probe()
    idx = pd.date_range("2025-12-04", periods=100, freq="h", tz="US/Pacific")
    naive = np.asarray(idx.values, dtype="datetime64[ns]")
    block = np.arange(len(idx))
    expected = ("2025-12-04", "2025-12-08")
    assert probe.describe(naive.astype("int64"), block) == expected
    assert probe.describe(naive, block) == expected
    assert probe.describe(idx, block) == expected


def test_describe_reports_pacific_dates_not_utc_dates() -> None:
    """``ts_ns`` is UTC; the machine's day is Pacific, so a late-evening shot must not roll over.

    2026-01-01T04:00Z is 2025-12-31 20:00 in Pacific -- still the December campaign. Reporting the
    UTC date would silently move a campaign boundary by a day in every log line.
    """
    probe = _load_probe()
    ts = np.array([np.datetime64("2026-01-01T04:00", "ns")]).astype("int64")
    assert probe.describe(ts, np.array([0])) == ("2025-12-31", "2025-12-31")


def test_describe_uses_the_block_not_the_whole_vector() -> None:
    probe = _load_probe()
    ts = _blocks_ts((3000, 3000))
    blocks = probe.campaigns(ts)
    first, second = probe.describe(ts, blocks[0]), probe.describe(ts, blocks[1])
    assert first[1] < second[0], f"campaign windows overlap: {first} vs {second}"


# --- Pair: the dump record ----------------------------------------------------
def _pair(probe: Any, **kwargs: Any) -> Any:
    fields = {
        "index": 2,
        "train_rows": 12345,
        "test_rows": 6789,
        "train_end": "2025-12-15",
        "test_start": "2026-05-20",
        "gap_days": 156.789,
    }
    fields.update(kwargs)
    return probe.Pair(**fields)


def test_pair_is_frozen() -> None:
    """Pairs are written into the summary JSON; a mutable record is a record that can drift."""
    probe = _load_probe()
    pair = _pair(probe)
    assert dataclasses.is_dataclass(pair)
    with pytest.raises(dataclasses.FrozenInstanceError):
        pair.index = 7


def test_pair_as_dict_shape_and_rounding() -> None:
    """The JSON key set is pinned: readers index it, and a renamed key is a silent KeyError."""
    probe = _load_probe()
    assert _pair(probe).as_dict() == {
        "index": 2,
        "train_rows": 12345,
        "test_rows": 6789,
        "train_end": "2025-12-15",
        "test_start": "2026-05-20",
        "gap_days": 156.79,
    }


def test_pair_rounds_the_gap_without_losing_a_short_boundary() -> None:
    """Two decimals keeps a sub-day gap readable; a bare int() would print an SC->Cu gap as 0."""
    probe = _load_probe()
    assert _pair(probe, gap_days=0.004).as_dict()["gap_days"] == 0.0
    assert _pair(probe, gap_days=0.126).as_dict()["gap_days"] == 0.13


# --- _load_sibling(): one definition of the fitting code ----------------------
def test_load_sibling_imports_the_fitting_helpers() -> None:
    """The symbols main() reaches for. A rename upstream must fail here, not on the cluster."""
    probe = _load_probe()
    sibling = probe._load_sibling("probe_class_vs_cadence")
    try:
        for symbol in ("fit_once", "fit_rolling", "metrics", "FACTORIES", "label_sanity"):
            assert hasattr(sibling, symbol), f"sibling probe lost {symbol}"
        assert set(sibling.FACTORIES) >= {"gbt", "mlp_tuned"}
    finally:
        sys.modules.pop("probe_class_vs_cadence", None)


def test_load_sibling_registers_the_module_before_executing_it() -> None:
    """Registration is not cosmetic: a @dataclass in the sibling cannot resolve its annotations
    through ``sys.modules[cls.__module__]`` if the module was never registered, so dropping the
    line turns into a TypeError at import time -- on the cluster, after the corpus load.
    """
    probe = _load_probe()
    sys.modules.pop("probe_class_vs_cadence", None)
    sibling = probe._load_sibling("probe_class_vs_cadence")
    try:
        assert sys.modules["probe_class_vs_cadence"] is sibling
        arm = sibling.Arm("gbt", "rolling", 500, 200, 42, "window")
        assert dataclasses.is_dataclass(arm)
        assert arm.name == "gbt_w500_r200_s42"
    finally:
        sys.modules.pop("probe_class_vs_cadence", None)


def test_load_sibling_raises_on_a_missing_module() -> None:
    probe = _load_probe()
    with pytest.raises((ImportError, FileNotFoundError)):
        probe._load_sibling("probe_that_does_not_exist")


def test_the_probe_does_not_carry_its_own_copy_of_the_fitting_code() -> None:
    """The whole point of ``_load_sibling``: two definitions is how two runs stop being comparable."""
    probe = _load_probe()
    for symbol in ("fit_once", "fit_rolling", "_block", "FACTORIES"):
        assert not hasattr(probe, symbol), (
            f"{symbol} is defined locally as well as in the sibling probe -- one of the two "
            "copies will drift, and the runs will stop being comparable without failing"
        )


def test_the_probe_uses_the_registered_cadence_constants() -> None:
    """w=500 / r=200 is the GBT's registered schedule; a local edit would break comparability."""
    probe = _load_probe()
    sibling = probe._load_sibling("probe_class_vs_cadence")
    try:
        assert (probe.WINDOW, probe.REFIT_EVERY) == (sibling.WINDOW, sibling.REFIT_EVERY)
    finally:
        sys.modules.pop("probe_class_vs_cadence", None)
