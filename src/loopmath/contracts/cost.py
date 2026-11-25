"""A run's dollars: what was paid, exactly as stated, or what its tokens cost at a price table."""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..harness_runs.costs import price_tokens
from . import prices as price_tables
from .values import is_amount

COST_KEY = "dev.loopmath.cost"
ADAPTER_KEY = "dev.loopmath.adapter.harness-runs"
PAID, WORKED_OUT = "paid", "worked_out"


def run_usd(document: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """(the dollars of a run's document, `paid` or `worked_out`), or (None, None) when they are unknown."""
    run = document.get("run")
    held = run.get("ext", {}).get(COST_KEY) if isinstance(run, Mapping) else None
    if not isinstance(held, Mapping) or held.get("usd") is None:
        return None, None
    return held["usd"], held["source"]


def record(usd: float | None, source: str | None, prices: Any) -> dict[str, Any]:
    """What a document holds of a run's dollars. Dollars worked out from tokens name their price table."""
    return {"usd": usd, "source": source, "prices": price_tables.digest(prices) if source == WORKED_OUT else None}


def of_row(row: Mapping[str, Any], prices: Any) -> tuple[float | None, str | None]:
    """The dollars of a row: its own `cost`, else the sum over its stages when each of them has dollars."""
    own = _of_cost(row.get("cost"), row.get("model"), prices)
    stages = row.get("stages")
    if own[0] is not None or not isinstance(stages, list) or not stages:
        return own
    return _sum([_of_cost(s.get("cost"), s.get("model") or row.get("model"), prices) for s in stages])


def of_document(document: Mapping[str, Any], prices: Any) -> dict[str, Any]:
    """The record of an attached OCP run document's dollars. A record the document holds already says what was paid,
    exactly; dollars that were worked out are worked out again, or stay as they are when that cannot be done. Without a
    record, or with one that says nothing is known, it is the sum over the attempts when each of them has dollars."""
    held = _inner(document.get("run"), "ext", COST_KEY)
    if not _is_record(held) or held["usd"] is None:
        return _of_attempts(document, prices)
    if held["source"] != WORKED_OUT or held.get("prices") == price_tables.digest(prices):
        return {"usd": held["usd"], "source": held["source"], "prices": held.get("prices")}
    found = _of_attempts(document, prices)
    again = found["source"] == WORKED_OUT and found["prices"] is not None
    return found if again else {"usd": held["usd"], "source": WORKED_OUT, "prices": held.get("prices")}


def _inner(value: Any, *path: str) -> Any:
    """What is at a path of members, or None when one of them is no object."""
    for member in path:
        value = value.get(member) if isinstance(value, Mapping) else None
    return value


def _is_record(held: Any) -> bool:
    if not isinstance(held, Mapping) or "usd" not in held or "source" not in held:
        return False
    if held["usd"] is None:
        return held["source"] is None
    return is_amount(held["usd"]) and held["source"] in (PAID, WORKED_OUT)


_OURS = ("loopmath-prices", "price-table")  # `usd_source` of dollars worked out from tokens


def _of_attempts(document: Mapping[str, Any], prices: Any) -> dict[str, Any]:
    parts, now = [], True
    for attempt in document.get("attempts") or []:
        cost = attempt.get("cost") if isinstance(attempt.get("cost"), Mapping) else {}
        worked = cost.get("tariff") is not None or _inner(attempt, "ext", ADAPTER_KEY, "cost", "usd_source") in _OURS
        if is_amount(cost.get("usd")) and not worked:
            parts.append((float(cost["usd"]), PAID))
            continue
        usd = _of_tokens(attempt.get("model"), cost, prices)
        if usd is None and is_amount(cost.get("usd")):
            usd, now = float(cost["usd"]), False  # at the table it was worked out with
        parts.append((usd, WORKED_OUT if usd is not None else None))
    usd, source = _sum(parts) if parts else (None, None)
    return {**record(usd, source, prices), **({} if now else {"prices": None})}


def _of_tokens(model: Any, cost: Mapping[str, Any], prices: Any) -> float | None:
    model = model.get("id") or model.get("raw") if isinstance(model, Mapping) else model
    write = cost.get("cache_creation_tokens")
    if write is None:
        write = (cost.get("cache_creation_5m_tokens") or 0) + (cost.get("cache_creation_1h_tokens") or 0)
    tokens = {"input": cost.get("input_tokens"), "cache_read": cost.get("cached_input_tokens"), "cache_write": write,
              "output": cost.get("output_tokens")}
    return price_tokens(model, tokens, prices)[0] if any(tokens.values()) else None


def _of_cost(cost: Any, model: Any, prices: Any) -> tuple[float | None, str | None]:
    if not isinstance(cost, Mapping) or cost.get("complete") is False:
        return None, None
    if is_amount(cost.get("usd")):
        return cost["usd"], PAID
    tokens = cost.get("tokens")
    if not isinstance(tokens, Mapping) or not tokens:
        return None, None
    usd = price_tokens(model, dict(tokens), prices)[0]
    return (None, None) if usd is None else (usd, WORKED_OUT)


def _sum(parts: list[tuple[float | None, str | None]]) -> tuple[float | None, str | None]:
    if any(usd is None for usd, _ in parts):
        return None, None
    try:
        total = math.fsum(usd for usd, _ in parts if usd is not None)
    except OverflowError:
        return None, None
    return total, WORKED_OUT if any(source == WORKED_OUT for _, source in parts) else PAID
