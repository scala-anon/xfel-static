"""Read the S3DF monthly archiver corpus (``pickle``), or pull live PVs via MEME (``archiver``).

``meme`` is site-only, imported lazily so off-site imports work.
provenance: adapted from lume-continual-learning/src/lcl/data/archiver.py; the
fork's pickle-caching and CSV-backed PV-group expansion are dropped (curate owns
column selection).
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from glob import glob
from pathlib import Path

import pandas as pd

from xfel.core.atomic import atomic_write
from xfel.core.config.schema import DataConfig

__all__ = ["get_data", "load_pickle_data", "fetch_archiver_data"]

logger = logging.getLogger(__name__)


def _resolve_pv_list(cfg: DataConfig) -> list[str]:
    """Order-preserving, de-duplicated PV list from groups + additional + output."""
    all_pvs: list[str] = []
    for group in cfg.pv_groups:
        group_pvs = list(group.pvs)
        if group.suffix:
            group_pvs = [pv + group.suffix for pv in group_pvs]
        all_pvs.extend(group_pvs)
    all_pvs.extend(item.pv for item in cfg.additional_pvs)
    all_pvs.extend(out.pv for out in cfg.output_pvs)

    seen: set[str] = set()
    unique: list[str] = []
    for pv in all_pvs:
        if pv not in seen:
            seen.add(pv)
            unique.append(pv)
    return unique


def _renames(cfg: DataConfig) -> dict[str, str]:
    """``{archiver_pv: display_name}`` for output/additional PVs that carry a name."""
    renames: dict[str, str] = {}
    for out in (*cfg.output_pvs, *cfg.additional_pvs):
        if out.name and out.name != out.pv:
            renames[out.pv] = out.name
    return renames


def _to_pacific(index: pd.DatetimeIndex, tz: str) -> pd.DatetimeIndex:
    """Localize a naive index to UTC then convert to the configured timezone."""
    if index.tz is None:
        index = index.tz_localize("UTC")
    return index.tz_convert(tz)


def _assert_unique_timestamps(df: pd.DataFrame, origin: str) -> None:
    """Fail loudly if the corpus index carries duplicate timestamps (audit finding I1).

    Overlapping monthly pickles would silently duplicate rows: every row count downstream would be
    wrong, the scaler would double-weight the overlap, and identical rows could land on both sides
    of the time split. Nothing downstream dedups, so the assumption is enforced here, at the seam
    where the files are unioned.
    """
    if df.index.is_unique:
        return
    dups = df.index[df.index.duplicated(keep=False)].unique()
    n_extra = int(df.index.duplicated().sum())
    sample = ", ".join(str(t) for t in dups[:5])
    raise ValueError(
        f"{origin}: {n_extra} duplicate timestamp row(s) across {len(dups)} distinct timestamp(s); "
        f"first offenders: {sample}. The monthly pickle files overlap -- dedupe the source files "
        "(and delete any cached corpus built from them) before rerunning."
    )


def _merge_archive(archive_data: list[dict], tz: str) -> pd.DataFrame:
    """Align raw ``meme.archive`` records onto one timeline via ``merge_asof``.

    Densest PV is the merge base; others back-fill onto it (a sample holds until
    the next arrives).
    """
    frames: dict[str, pd.DataFrame] = {}
    for pv_data in archive_data:
        pv_name = pv_data["pvName"]
        values = pv_data["value"]["value"]
        frame = pd.DataFrame(
            {
                "datetime": pd.to_datetime(
                    values["secondsPastEpoch"] * 1e9 + values["nanoseconds"], utc=True
                ),
                pv_name: values["values"],
            }
        ).set_index("datetime")
        frames[pv_name] = frame.sort_index()

    if not frames:
        raise ValueError("No data returned from archiver")

    base_name = max(frames, key=lambda name: frames[name].index.size)
    base = frames[base_name].reset_index().sort_values("datetime")
    for name, frame in frames.items():
        if name == base_name:
            continue
        other = frame.reset_index().sort_values("datetime")
        base = pd.merge_asof(base, other, on="datetime", direction="backward")

    merged = base.set_index("datetime").dropna()
    merged.index = _to_pacific(pd.DatetimeIndex(merged.index), tz)
    return merged


def fetch_archiver_data(cfg: DataConfig) -> pd.DataFrame:
    """Pull the configured PVs from the SLAC archiver over ``[start_date, end_date]``."""
    pv_list = _resolve_pv_list(cfg)
    if not pv_list:
        raise ValueError("No PVs configured; set data.pv_groups / data.additional_pvs.")

    try:
        import meme.archive  # noqa: PLC0415  (lazy: site-only package)
    except ImportError as exc:  # pragma: no cover -- meme is not installed off-site
        raise RuntimeError(
            "meme.archive is unavailable (site-only). Use data.source='pickle' to "
            "load the S3DF monthly archiver files instead."
        ) from exc

    start = datetime.fromisoformat(cfg.start_date)  # type: ignore[arg-type]
    end = datetime.fromisoformat(cfg.end_date)  # type: ignore[arg-type]
    logger.info("Fetching %d PVs from archiver %s -> %s", len(pv_list), start, end)

    archive_data = meme.archive.get(pv_list, start, end, timeout=cfg.archiver_timeout)
    frame = _merge_archive(archive_data, cfg.timezone)

    renames = _renames(cfg)
    if renames:
        frame = frame.rename(columns=renames)
    logger.info("Fetched %d samples x %d columns", len(frame), frame.shape[1])
    return frame


def _cache_key(cfg: DataConfig) -> str:
    """Filename-safe id for the (glob, subsample) selection."""
    safe = cfg.pickle_pattern.replace("*", "x").replace("/", "_").replace(".", "_")
    return f"{safe}_sub{max(1, cfg.subsample_step)}"


def _cache_paths(cfg: DataConfig) -> tuple[Path | None, Path | None]:
    """``(consolidated_cache, parts_dir)`` when caching is on, else ``(None, None)``.

    Caching is enabled by ``save_pickle`` + ``pickle_output_dir``. Both paths encode the
    selection key, so changing the glob or ``subsample_step`` targets a fresh cache.
    """
    if not cfg.save_pickle or not cfg.pickle_output_dir:
        return None, None
    root = Path(cfg.pickle_output_dir)
    key = _cache_key(cfg)
    return root / f"cache_{key}.pkl", root / f"parts_{key}"


def _atomic_to_pickle(frame: pd.DataFrame, path: Path) -> None:
    # atomic: a kill mid-write can't leave a half file
    atomic_write(path, frame.to_pickle, mkdir=True)


def load_pickle_data(cfg: DataConfig) -> pd.DataFrame:
    """Concat the monthly ``.pkl`` archiver files matching the config glob.

    Downcasts float64 to float32 to halve memory. ``subsample_step`` strides each file
    on read (every Nth row): the ~1 Hz corpus is heavily autocorrelated, so this cuts
    memory ~N-fold with negligible loss of independent samples -- and keeps the full
    33-month corpus from blowing past node RAM in one concat.

    Caching (``save_pickle`` + ``pickle_output_dir``) is **resumable per file**: each
    month's subsampled slice is written to a small part on read, so an interrupted build
    (e.g. preemption during the slow ~55-min 112 GB cold read) resumes -- a rerun reads
    the parts already done and only pulls the remaining months from the big originals.
    Once every part exists they are consolidated into a single cache that later runs read
    in seconds. This is what lets the build survive a queue where one read > one time-slice.
    """
    if not cfg.pickle_dir:
        raise ValueError("data.pickle_dir must be set when data.source='pickle'.")

    cache, parts_dir = _cache_paths(cfg)
    if cache is not None and cache.exists():
        print(f"[xfel]   reading consolidated cache {cache}", file=sys.stderr, flush=True)
        cached = pd.read_pickle(cache)
        # A consolidated cache written before the I1 guard existed could carry duplicates.
        _assert_unique_timestamps(cached, f"cached corpus {cache}")
        return cached

    pickle_dir = Path(cfg.pickle_dir)
    if not pickle_dir.exists():
        raise FileNotFoundError(f"Pickle directory not found: {pickle_dir}")

    files = sorted(glob(str(pickle_dir / cfg.pickle_pattern)))
    if not files:
        raise FileNotFoundError(f"No pickle files match {pickle_dir / cfg.pickle_pattern}")
    step = max(1, cfg.subsample_step)
    n = len(files)
    print(f"[xfel]   reading {n} pickles (subsample_step={step}) ...", file=sys.stderr, flush=True)

    frames: list[pd.DataFrame] = []
    for i, fpath in enumerate(files, 1):
        part = parts_dir / f"{Path(fpath).stem}.pkl" if parts_dir is not None else None
        if part is not None and part.exists():
            frame = pd.read_pickle(part)  # already processed on an earlier attempt -- fast
            tag = "cached"
        else:
            frame = pd.read_pickle(fpath)
            if step > 1:
                # Stride BEFORE accumulating so peak memory never holds the full-res corpus.
                frame = frame.iloc[::step]
            float_cols = frame.select_dtypes(include=["float64"]).columns
            if len(float_cols):
                frame[float_cols] = frame[float_cols].astype("float32")
            if part is not None:
                _atomic_to_pickle(frame, part)  # durable: this month survives a preemption
            tag = "read"
        if not frame.empty:
            frames.append(frame)
        print(f"[xfel]     {i}/{n} {Path(fpath).name} ({tag})", file=sys.stderr, flush=True)

    if not frames:
        raise ValueError("No non-empty data loaded from pickle files.")

    combined = pd.concat(frames, axis=0, ignore_index=False)
    combined.index = _to_pacific(pd.DatetimeIndex(pd.to_datetime(combined.index)), cfg.timezone)
    _assert_unique_timestamps(combined, f"corpus {pickle_dir / cfg.pickle_pattern}")
    logger.info("Loaded %d samples x %d columns", len(combined), combined.shape[1])

    if cache is not None:
        _atomic_to_pickle(combined, cache)
        print(f"[xfel]   wrote cache {cache} ({len(combined):,} rows)", file=sys.stderr, flush=True)
    return combined


def get_data(cfg: DataConfig) -> pd.DataFrame:
    """Dispatch on ``cfg.source``: ``"pickle"`` or ``"archiver"``."""
    if cfg.source == "pickle":
        return load_pickle_data(cfg)
    if cfg.source == "archiver":
        return fetch_archiver_data(cfg)
    raise ValueError(f"Unknown data source: {cfg.source!r}")
