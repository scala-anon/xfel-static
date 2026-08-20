"""Concrete :class:`~xfel.core.contracts.DataSource` -- the archiver corpus loader."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from xfel.core.config.schema import DataConfig

__all__ = ["ArchiverDataSource"]


class ArchiverDataSource:
    """Loads the time-indexed sample frame from the configured archiver/pickle corpus.

    A thin, injectable seam over :func:`xfel.ingest.archiver.get_data` so the drivers
    receive their data source instead of importing the loader directly. ``pandas`` is
    imported (via ``get_data``) inside :meth:`get_data`, keeping construction light.
    """

    def get_data(self, cfg: "DataConfig") -> "pd.DataFrame":
        """Return the consolidated sample frame for ``cfg`` (source=archiver|pickle)."""
        from xfel.ingest.archiver import get_data

        return get_data(cfg)
