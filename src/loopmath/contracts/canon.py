"""One way to write a value as bytes, so that equal values have equal digests."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical(value: Any) -> str:
    """The value as JSON with sorted members and no spaces. Raises ValueError for a value JSON cannot hold."""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except TypeError as exc:
        raise ValueError(f"not a JSON value: {exc}") from None


def sha256(data: bytes) -> str:
    """The 64 hex characters of the sha256 of some bytes."""
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    """`sha256:` and the sha256 of the canonical JSON of a value."""
    return "sha256:" + sha256(canonical(value).encode("utf-8"))


def short(prefix: str, value: Any, size: int = 12) -> str:
    """`prefix` and the first `size` hex characters of the value's digest."""
    return prefix + digest(value)[len("sha256:"):][:size]
