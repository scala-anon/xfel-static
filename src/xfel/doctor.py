"""Preflight checks (device / data / calendar) -- fail fast before a long run.

Exit is non-zero only on a hard ``✗``; a ``⚠`` (e.g. CPU-only) still lets the run start.
torch is imported lazily so a calendar-only checkout can still run ``xfel doctor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from glob import glob
from pathlib import Path

from xfel.core.cell import Cell
from xfel.core.config.schema import FullConfig

__all__ = ["Check", "DoctorReport", "run_doctor"]

OK, WARN, FAIL = "✓", "⚠", "✗"


@dataclass(frozen=True)
class Check:
    """One preflight line: ``status`` in {✓, ⚠, ✗}, a ``name`` and a ``detail``."""

    status: str
    name: str
    detail: str

    @property
    def failed(self) -> bool:
        return self.status == FAIL

    def render(self) -> str:
        return f"  {self.status} {self.name:<16} {self.detail}"


@dataclass(frozen=True)
class DoctorReport:
    """The full checklist plus the roll-up ``ok`` (True iff no hard failure)."""

    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        return not any(c.failed for c in self.checks)

    def render(self) -> str:
        head = "preflight OK" if self.ok else "preflight FAILED"
        body = "\n".join(c.render() for c in self.checks)
        return f"[xfel doctor] {head}\n{body}"


def _check_device() -> Check:
    """CUDA visible? ⚠ (not ✗) on CPU -- training runs, just ~100x slower."""
    try:
        import torch  # noqa: PLC0415  (lazy: only model stages need torch)
    except ImportError:
        return Check(
            WARN, "device", "torch not installed ([model] extra); training stages unavailable"
        )
    if torch.cuda.is_available():
        return Check(OK, "device", f"CUDA available -> {torch.cuda.get_device_name(0)}")
    return Check(
        WARN, "device", "no CUDA -> CPU only (training will be slow; use an iana GPU node)"
    )


def _check_data(cfg: FullConfig) -> Check:
    """Pickle dir set, present, and matching >=1 file (the training corpus)."""
    data = cfg.data
    if data.source == "archiver":
        return Check(OK, "data", "source=archiver (live MEME pull; needs site meme + VPN)")
    if not data.pickle_dir:
        return Check(
            WARN,
            "data",
            "data.pickle_dir unset -- set it or run with `--env s3df` for the S3DF corpus",
        )
    root = Path(data.pickle_dir)
    if not root.exists():
        return Check(
            FAIL, "data", f"pickle_dir not found: {root} (is /sdf mounted? run on an iana node)"
        )
    files = sorted(glob(str(root / data.pickle_pattern)))
    if not files:
        hint = ""
        if data.pickle_pattern.startswith("sxr"):
            hint = " -- SXR archiver pull needed (run xleap_parser/scripts/pull_sxr.py on the SLAC network)"
        return Check(FAIL, "data", f"0 files match {data.pickle_pattern} in {root}{hint}")
    return Check(OK, "data", f"{len(files)} file(s) match {data.pickle_pattern} in {root}")


def _check_archiver(*, timeout: float = 15.0) -> Check:
    """Live MEME reachability probe: can a ``source=archiver`` job pull PVs from this host?

    Opt-in (``--probe-archiver``) because it hits the network. Fetches a short recent window
    of the SXR mode PV -- the one the seeding trial needs -- so this doubles as a check that
    Ernest's PV is actually archived. ``⚠`` (not ``✗``) when meme is simply absent (off-site,
    pickle flow still works); ``✗`` only when meme is present but the fetch fails (the S3DF
    "imported but can't reach the appliance" case that would silently sink a pull job).
    """
    try:
        import meme.archive  # noqa: PLC0415  (lazy + site-only)
    except ImportError:
        return Check(
            WARN, "archiver", "meme not importable here (off-site); source=archiver unavailable"
        )

    from datetime import datetime, timedelta, timezone  # noqa: PLC0415

    from xfel.preprocess.label.mode_pv import mode_pv_for  # noqa: PLC0415  (single source of truth)

    pv = mode_pv_for("SXR")
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=6)
    try:
        data = meme.archive.get([pv], start, end, timeout=timeout)
    except Exception as exc:  # noqa: BLE0001 -- any failure means "not reachable / not archived"
        return Check(
            FAIL,
            "archiver",
            f"meme present but fetch failed ({type(exc).__name__}: {exc}) -- "
            "appliance unreachable from this host, or PV not archived",
        )
    try:
        n = len(data[0]["value"]["value"]["values"]) if data else 0
    except (KeyError, IndexError, TypeError):
        n = 0
    if n == 0:
        return Check(
            WARN,
            "archiver",
            f"meme reachable but 0 samples for {pv} in last 6h (PV idle/unarchived? widen the window)",
        )
    return Check(OK, "archiver", f"meme reachable -> {n} samples of {pv} (source=archiver OK here)")


def _check_calendar(cfg: FullConfig, lines: set[str]) -> Check:
    """Classified calendar CSV present for every line we'll label."""
    from .evaluate.census.common import calendar_csv_for

    cal_dir = cfg.paths.calendar_dir
    if cal_dir is None or not Path(cal_dir).is_dir():
        return Check(FAIL, "calendar", f"calendar_dir not found: {cal_dir}")
    missing = [line for line in sorted(lines) if not calendar_csv_for(cal_dir, line).exists()]
    if missing:
        return Check(
            FAIL,
            "calendar",
            f"missing {', '.join(calendar_csv_for(cal_dir, m).name for m in missing)} in {cal_dir}",
        )
    label = ", ".join(sorted(lines)) if lines else "(none requested)"
    return Check(OK, "calendar", f"classified CSV present for {label} in {cal_dir}")


def run_doctor(
    cfg: FullConfig,
    *,
    cells: tuple[Cell, ...] = (),
    probe_archiver: bool = False,
) -> DoctorReport:
    """Run the device / data / calendar checks for ``cfg`` and the target ``cells``.

    With no cells, both undulator lines are checked so a bare ``xfel doctor`` still validates.
    ``probe_archiver`` adds a live MEME reachability check (network) -- off by default.
    """
    lines = {c.line for c in cells} or {"HXR", "SXR"}
    checks = [
        _check_device(),
        _check_data(cfg),
        _check_calendar(cfg, lines),
    ]
    if probe_archiver:
        checks.append(_check_archiver())
    return DoctorReport(checks=tuple(checks))
