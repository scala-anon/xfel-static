"""Run parameters for a fetch.

Frozen dataclass passed by value, never module-global state, to avoid import-time
coupling. Precedence, low -> high: dataclass defaults -> TOML file -> CLI flags.

Deliberately a SEPARATE, stdlib-only config system from ``xfel.core.config`` (pydantic + YAML):
the snapshot fetcher runs on the site EPICS/MEME host where the scientific + pydantic stack may
be absent, so it must import with the standard library alone. This is the one sanctioned second
config surface -- do not fold it into ``core.config`` (that would drag pydantic onto the fetch
host); see ``tests/test_no_coupling.py`` for the light-import contract it mirrors.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class RunConfig:
    """One fetch's parameters. Defaults reproduce the original script's window."""

    # >=2020 only: pre-2020 archiver data is corrupted by the 2019 beamline rebuild / PV renames.
    from_time: str = "2020-01-10T22:00:00.000Z"  # ISO8601 UTC (Zulu)
    to_time: str = "2020-01-11T08:00:00.000Z"
    bin_seconds: int = 900  # 15-min nominal grid
    operator: str = "firstSample"  # bin-reduction fn (binned at bin_seconds); "" => raw
    protocol: str = "PVA"  # MEME transport: "PVA" (EPICS v4) or "HTTP" (appliance)
    timeout: float = 60.0
    snapshot_delta_s: float = 5.0  # motion window after each nominal time (s); <=0 disables
    motion_threshold: float = (
        1.0e-3  # (max-min)/median over the window => "moved" (tau=1e-3, notebook 5.4)
    )

    @property
    def bin_operator(self) -> str:
        """Full archiver operator, e.g. ``firstSample_900`` (``""`` => raw samples).

        Bin width is derived from ``bin_seconds`` so the server-side bin and the
        client-side nominal grid can't drift apart.
        """
        return f"{self.operator}_{self.bin_seconds}" if self.operator else ""

    def merged(self, **overrides) -> "RunConfig":
        """Return a copy with the non-``None`` overrides applied.

        ``None`` means "not specified at this layer" so CLI flags fall through to
        the TOML/dataclass value.
        """
        clean = {key: val for key, val in overrides.items() if val is not None}
        return replace(self, **clean)


def load_toml(path: str) -> dict:
    """Load a TOML file into a dict of ``RunConfig`` overrides.

    Validates keys against the dataclass so a typo'd key fails loudly.
    """
    try:
        import tomllib
    except ModuleNotFoundError as exc:  # Python < 3.11
        raise RuntimeError(
            "TOML config needs Python 3.11+ (tomllib); pass flags directly instead"
        ) from exc

    with open(path, "rb") as fh:
        table = tomllib.load(fh)

    known = {f.name for f in fields(RunConfig)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
    return table
