"""Regression tests for the probe's free label-sanity logs.

WHY THESE EXIST. Job 34607522 died at the first of these log lines after loading the whole corpus:
the archiver index is tz-aware (``datetime64[ns, US/Pacific]``, because the pull carries the local
wall-clock the program calendar is written in) and the restart boundary was a naive ``Timestamp``,
which pandas refuses to compare rather than silently guessing. The reader's synthetic dumps all used
naive timestamps, so nothing caught it -- and the failure cost a full corpus load to discover.

These run ``label_sanity`` on a small TZ-AWARE frame shaped like the labeled corpus, so the same
class of defect fails in milliseconds on a laptop instead of on a 32-core node.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import load_script

pd = pytest.importorskip("pandas")


def _load_probe():
    return load_script("probe_class_vs_cadence", module_name="_cvc_probe")


def _labeled_frame(tz: str | None = "US/Pacific"):
    """A miniature labeled frame straddling the restart, in the corpus's own column vocabulary."""
    from xfel.preprocess.features import target_for

    probe = _load_probe()
    # Dated to mirror the real holdout: era 0 in early December (Run 25), the restart block in
    # May (Run 26). December also avoids the US/Pacific DST fall-back, which makes 2025-11-02
    # 01:00 genuinely ambiguous -- a fixture hazard, not a corpus one (the pull localizes once).
    idx = pd.DatetimeIndex(
        list(pd.date_range("2025-12-04", periods=60, freq="h"))
        + list(pd.date_range("2026-05-20", periods=60, freq="h"))
    )
    if tz is not None:
        idx = idx.tz_localize(tz)
    n = len(idx)
    rng = np.random.default_rng(0)
    # Final-linac momentum: superconducting values before the shutdown, copper values after --
    # the machine-swap signature this log line exists to detect.
    momentum = np.concatenate([rng.normal(3.8, 0.05, 60), rng.normal(9.0, 0.6, 60)])
    scheduled = np.array(["sase"] * 40 + ["xleap"] * 20 + ["sase"] * 40 + ["xleap"] * 20)
    detected = np.array([False] * 45 + [True] * 15 + [False] * 45 + [True] * 15)
    target = np.abs(rng.normal(0.3, 0.1, n))
    delivered = target >= 0.05
    primary = np.where(scheduled == "xleap", np.where(detected, "xleap", "sase"), "sase")
    frame = pd.DataFrame(
        {
            probe.MOMENTUM_PV: momentum,
            "scheduled_mode": scheduled,
            "xleap_detected": detected,
            "delivered": delivered,
            "primary_class": primary,
            target_for("SXR"): target,
        },
        index=idx,
    )
    return probe, frame


def _cells():
    from xfel.core.cell import Cell

    return [Cell.from_key("sase|SXR|SC"), Cell.from_key("xleap|SXR|SC")]


def test_label_sanity_handles_a_tz_aware_index(tmp_path):
    """The exact defect that killed job 34607522."""
    probe, frame = _labeled_frame(tz="US/Pacific")
    report = probe.label_sanity(frame, _cells(), tmp_path)

    assert "error" not in report["momentum"]
    assert report["momentum"]["pre_restart"]["n"] == 60
    assert report["momentum"]["post_restart"]["n"] == 60


def test_label_sanity_still_handles_a_naive_index(tmp_path):
    """Localizing must be conditional -- a tz-naive frame must not acquire a spurious zone."""
    probe, frame = _labeled_frame(tz=None)
    report = probe.label_sanity(frame, _cells(), tmp_path)
    assert report["momentum"]["pre_restart"]["n"] == 60
    assert report["momentum"]["post_restart"]["n"] == 60


def test_momentum_split_separates_the_two_machines(tmp_path):
    """The log line's whole purpose: a row-level jump in final-linac energy across the restart."""
    probe, frame = _labeled_frame()
    report = probe.label_sanity(frame, _cells(), tmp_path)
    pre = report["momentum"]["pre_restart"]["median"]
    post = report["momentum"]["post_restart"]["median"]
    assert pre == pytest.approx(3.8, abs=0.15)
    assert post > pre + 2.0, "a machine swap should be visible as a momentum jump"


def test_xleap_gating_counts_the_actual_gate_chain(tmp_path):
    """schedule -> K-taper -> delivery floor, which is what really gates xleap on this corpus."""
    probe, frame = _labeled_frame()
    report = probe.label_sanity(frame, _cells(), tmp_path)
    gates = report["xleap_gating"]
    assert gates["n_scheduled_xleap"] == 40
    assert gates["n_scheduled_and_taper_detected"] == 30
    # Scheduled xleap whose taper never materialises is demoted to sase, not dropped.
    assert gates["n_scheduled_demoted_to_sase"] == 10
    assert gates["n_final_xleap"] == 30


def test_label_sanity_persists_its_report(tmp_path):
    probe, frame = _labeled_frame()
    probe.label_sanity(frame, _cells(), tmp_path)
    payload = json.loads((tmp_path / "label_sanity.json").read_text())
    assert {"momentum", "xleap_gating", "xleap_intensity"} <= set(payload)


def test_label_sanity_survives_a_missing_momentum_pv(tmp_path):
    """Curation or a dark PV span must degrade the log, never kill a job that has already loaded."""
    probe, frame = _labeled_frame()
    report = probe.label_sanity(frame.drop(columns=[probe.MOMENTUM_PV]), _cells(), tmp_path)
    assert "error" in report["momentum"]
