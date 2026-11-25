"""The real store: a cache on disk that folds the log into documents. Losing it loses nothing."""

from .store import LogStore

__all__ = ["LogStore"]
