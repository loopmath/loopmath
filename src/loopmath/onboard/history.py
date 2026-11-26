"""The log parse cache and its size, which `loopmath skill doctor` reports, in bytes for a person.

The rest of onboarding (reading history, labelling, usual workflows, `loopmath onboard`) left with the adapters plugin,
as `loopmath_adapters.onboard`; these stay because the core uses them."""

from __future__ import annotations

import os
from pathlib import Path


def size_text(n: int) -> str:
    """Bytes for a person: 9.6 KB, 252 MB."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= scale:
            return f"{n / scale:,.0f} {unit}" if n >= 10 * scale else f"{n / scale:.1f} {unit}"
    return f"{n:,} bytes"


def parse_cache() -> Path:
    """The log parse cache file (under `ingest.cache_dir()`, with the link cache beside it)."""
    from .. import ingest

    return ingest._cache_path()


def cache_size() -> tuple[Path, int]:
    """The cache folder and the bytes its parse cache and link cache hold."""
    from ..ingest.base import cache_dir

    root = cache_dir()
    total = 0
    parsed = parse_cache()
    if parsed.is_file():
        total += parsed.stat().st_size
    for folder, _dirs, names in os.walk(root / "links-v2"):
        for name in names:
            try:
                total += os.stat(os.path.join(folder, name)).st_size
            except OSError:
                pass
    return root, total
