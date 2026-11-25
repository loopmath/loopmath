"""Times: read as instants, never compared as text."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..harness_runs.rows import TIMESTAMP

START = "1970-01-01T00:00:00+00:00"  # the time of a document nothing else dates
_FIRST = datetime.min.replace(tzinfo=timezone.utc)


def instant(value: Any) -> datetime | None:
    """The instant of an RFC 3339 time with an offset, else None."""
    if not isinstance(value, str) or not TIMESTAMP.match(value):
        return None
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def order(at: Any, ident: str) -> tuple[int, datetime, str]:
    """The sort key of a thing with a time and an id: by instant, then by id. No time sorts first."""
    moment = instant(at)
    return (0, _FIRST, ident) if moment is None else (1, moment, ident)
