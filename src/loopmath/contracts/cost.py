"""A run's dollars: what was paid, exactly as stated, or what its tokens cost at a price table."""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..harness_runs.costs import price_tokens
from . import prices as price_tables
from .values import is_amount

COST_KEY = "dev.loopmath.cost"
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


def of_document(document: Mapping[str, Any], prices: Any) -> tuple[float | None, str | None]:
    """The dollars of an OCP run document: the sum over its attempts when each of them has dollars."""
    parts = []
    for attempt in document.get("attempts") or []:
        cost = attempt.get("cost") if isinstance(attempt.get("cost"), Mapping) else {}
        model = attempt.get("model")
        model = model.get("id") or model.get("raw") if isinstance(model, Mapping) else model
        if is_amount(cost.get("usd")):
            parts.append((float(cost["usd"]), PAID))
            continue
        tokens = {"input": cost.get("input_tokens"), "cache_read": cost.get("cached_input_tokens"),
                  "cache_write": cost.get("cache_creation_tokens"), "output": cost.get("output_tokens")}
        usd = price_tokens(model, tokens, prices)[0] if any(tokens.values()) else None
        parts.append((usd, WORKED_OUT if usd is not None else None))
    return _sum(parts) if parts else (None, None)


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
