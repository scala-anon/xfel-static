"""xfel doctor preflight: device / data / calendar checks and the roll-up."""

from __future__ import annotations

import sys
import types
from pathlib import Path

from xfel.core.cell import Cell
from xfel.core.config import load_recipe
from xfel.doctor import FAIL, OK, WARN, run_doctor


def _cfg(**overrides):
    ov = [f"{k}={v}" for k, v in overrides.items()]
    _meta, cfg = load_recipe("sase_hxr", overrides=ov)
    return cfg


def test_calendar_check_passes_when_csv_present(tmp_path: Path):
    cal = tmp_path / "cleaned"
    cal.mkdir()
    (cal / "hxr_classified_all.csv").write_text("start,end,primary_class\n")
    cfg = _cfg()
    object.__setattr__(cfg.paths, "calendar_dir", cal)
    report = run_doctor(cfg, cells=(Cell("sase", "HXR", "NC"),))
    calendar = next(c for c in report.checks if c.name == "calendar")
    assert calendar.status == OK


def test_calendar_check_fails_when_csv_missing(tmp_path: Path):
    cal = tmp_path / "cleaned"
    cal.mkdir()  # empty -> no classified CSV
    cfg = _cfg()
    object.__setattr__(cfg.paths, "calendar_dir", cal)
    report = run_doctor(cfg, cells=(Cell("sase", "HXR", "NC"),))
    calendar = next(c for c in report.checks if c.name == "calendar")
    assert calendar.status == FAIL
    assert not report.ok


def test_data_check_fails_on_missing_pickle_dir(tmp_path: Path):
    cfg = _cfg()
    object.__setattr__(cfg.data, "pickle_dir", str(tmp_path / "nope"))
    report = run_doctor(cfg, cells=(Cell("sase", "HXR", "NC"),))
    data = next(c for c in report.checks if c.name == "data")
    assert data.status == FAIL


def test_sxr_data_gap_hints_at_the_pull(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()  # exists but holds no sxr_archiver_*.pkl
    cfg = _cfg()
    object.__setattr__(cfg.data, "pickle_dir", str(corpus))
    object.__setattr__(cfg.data, "pickle_pattern", "sxr_archiver_*.pkl")
    report = run_doctor(cfg, cells=(Cell("xleap", "SXR", "SC"),))
    data = next(c for c in report.checks if c.name == "data")
    assert data.status == FAIL
    assert "pull" in data.detail.lower()


def test_data_check_passes_when_files_present(tmp_path: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "hxr_archiver_2024-07.pkl").write_bytes(b"x")
    cfg = _cfg()
    object.__setattr__(cfg.data, "pickle_dir", str(corpus))
    report = run_doctor(cfg, cells=(Cell("sase", "HXR", "NC"),))
    data = next(c for c in report.checks if c.name == "data")
    assert data.status == OK


def _fake_meme(monkeypatch, get_fn):
    """Inject a stand-in ``meme.archive`` (site-only package, absent in CI)."""
    meme = types.ModuleType("meme")
    archive = types.ModuleType("meme.archive")
    archive.get = get_fn
    meme.archive = archive  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "meme", meme)
    monkeypatch.setitem(sys.modules, "meme.archive", archive)


def _archiver_check(report):
    return next(c for c in report.checks if c.name == "archiver")


def test_probe_archiver_off_by_default():
    report = run_doctor(_cfg(), cells=(Cell("sase", "HXR", "NC"),))
    assert not any(c.name == "archiver" for c in report.checks)


def test_probe_archiver_warns_when_meme_absent(monkeypatch):
    monkeypatch.setitem(sys.modules, "meme", None)  # -> import meme raises ImportError
    report = run_doctor(_cfg(), probe_archiver=True)
    assert _archiver_check(report).status == WARN  # meme absent is a soft warning, not a hard fail


def test_probe_archiver_ok_when_fetch_returns_samples(monkeypatch):
    _fake_meme(
        monkeypatch,
        lambda pvs, start, end, timeout=None: [{"value": {"value": {"values": [1, 1, 2]}}}],
    )
    report = run_doctor(_cfg(), probe_archiver=True)
    check = _archiver_check(report)
    assert check.status == OK
    assert "SXRSS_MODE" in check.detail


def test_probe_archiver_warns_on_zero_samples(monkeypatch):
    _fake_meme(
        monkeypatch, lambda pvs, start, end, timeout=None: [{"value": {"value": {"values": []}}}]
    )
    assert _archiver_check(run_doctor(_cfg(), probe_archiver=True)).status == WARN


def test_probe_archiver_fails_when_fetch_raises(monkeypatch):
    def boom(pvs, start, end, timeout=None):
        raise ConnectionError("no route to appliance")

    _fake_meme(monkeypatch, boom)
    report = run_doctor(_cfg(), probe_archiver=True)
    assert _archiver_check(report).status == FAIL
    assert not report.ok
