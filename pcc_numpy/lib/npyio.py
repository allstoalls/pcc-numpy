"""Local and remote data sources."""

from .._io import NpzFile
from ._datasource import DataSource

__all__ = ["DataSource", "NpzFile"]

NpzFile.__module__ = __name__
