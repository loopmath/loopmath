"""The price table: loaded in one place, with the digest that names it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..price import DEFAULT_PRICES, PriceTable, load_prices
from .canon import sha256

_MARK = "_contracts_digest"


def load(path: str | Path | None = None) -> PriceTable:
    """The price table in a file, else the packaged one. Read from disk at every call."""
    place = Path(path) if path is not None else Path(DEFAULT_PRICES)
    table = load_prices(place)
    setattr(table, _MARK, sha256(place.read_bytes()))
    return table


def digest(table: Any) -> str:
    """The sha256 of the bytes of the table's file, 64 hex characters, as `frontier` writes it today."""
    made = getattr(table, _MARK, None)
    if made is None:
        made = sha256(Path(table.path).read_bytes())
        setattr(table, _MARK, made)
    return made
