"""The report on everything in the log: no experiment is named."""

from __future__ import annotations

from typing import Any

from ..contracts import answers, goals
from ..contracts.interfaces import Report
from ..contracts.state import Overview
from . import shown
from . import was_right as right


def everything(engine: Any, state: Overview) -> Report:
    """Every experiment with its count of runs, the count of runs that name none, what was decided, and with an engine
    that holds the belief over everything, every config in the log. The count of runs that name none is no warning: a
    run of a judge study names no experiment, and neither does a run that was made before there was one."""
    held = [{"id": e.id, "goal": goals.describe_goal(e), "runs": len(state.states[e.id].runs)}
            for e in state.experiments]
    names = _names(engine) if engine is not None else {}
    return answers.describe_answer(
        None, engine, state, candidates=_configs(engine, names), warn=answers.engine_says(engine, [
            some[0] for some in names.values()]) if engine is not None else (),
        numbers={"experiments": held, "runs": len(state.others), "was_right": _was_right(state)})


def _was_right(state: Overview) -> dict[str, Any]:
    """The decisions of every experiment, and those of none, by time. With no look at an experiment there is no chance of
    today, and the quality of its runs is unknown."""
    entries = {(x.id, e["decision"]): e for x in state.experiments
               for e in right.was_right(x, None, state.states[x.id])}
    out = [entries.get((d.get("experiment"), d["id"])) or right.nothing(d.get("experiment"), d)
           for d in state.decisions]
    return {"decisions": out, "summary": right.summary(out)}


def _names(engine: Any) -> dict[str, list[str]]:
    """The names of each key of an engine, sorted, the keys by their first name."""
    by_key = {k: sorted(engine.design.names_of(k)) or [k] for k in engine.keys}
    return dict(sorted(by_key.items(), key=lambda item: item[1]))


def _configs(engine: Any, names: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Each config the engine holds: its quality and its cost, each with a range, and its support. Names that share a key
    are one config. A cost with no evidence is unknown. No goal is named, so nothing is said of who is the best."""
    keys = list(names)
    if not keys:
        return []
    mean, cov = engine.normal(keys)
    support = {k: engine.support(k) for k in keys}
    priced = [k for k in keys if support[k]["own_priced_runs"] > 0]
    cost = {}
    if priced:
        lo, hi = engine.c_interval(priced, answers.RANGE)
        cost = {k: {"mean": float(c), "lo": float(lo[i]), "hi": float(hi[i])}
                for i, (k, c) in enumerate(zip(priced, engine.c(priced)))}
    return [{"name": names[key][0], "pooled_with": names[key][1:], "parts": dict(engine.design.parts.get(key) or {}),
             "base": False, "listed": True, "quality": shown.quality_span(float(mean[i]), float(cov[i][i])),
             "cost_usd": cost.get(key), "own_runs": int(support[key]["own_runs"]),
             "priced_runs": int(support[key]["own_priced_runs"]), "support": dict(support[key]), "sure": None,
             "misfit": engine.misfit(key)} for i, key in enumerate(keys)]
