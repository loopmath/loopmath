"""What a goal means, and when there is a verdict. Nothing else in the code may state either.

Every number comes from joint draws of quality and cost, with one seed and one number of draws, so the same log gives
the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from ..output import counted
from .experiment import SURE, Experiment, Goal
from .state import LoopState, block_name

DRAWS = 8192
SEED = 20251124

VERDICTS = ("adopt", "keep", "best", "undecided")

# How sure the belief must be, by goal and number of candidates, when the experiment states no number of its own:
# (goal, the most candidates the entry is for, the line). Flat for now; a simulation fills it.
LINES: dict[str, tuple[tuple[float, float], ...]] = {kind: ((math.inf, SURE),) for kind in
                                                     ("best_under_cost", "cheapest_within_margin",
                                                      "cost_per_accepted")}


@dataclass(frozen=True)
class Verdict:
    """What the belief says: the verdict, the candidate it is about, the numbers it rests on and what it covers."""

    verdict: str
    candidate: str | None
    sure: float | None
    line: float
    claim: str
    grounds: str
    checked: tuple[str, ...] = ()
    not_checked: tuple[str, ...] = ()
    numbers: dict[str, Any] = field(default_factory=dict)


# Reading the engine.


def key_of(engine: Any, name: str) -> str:
    """The engine's key of a candidate."""
    return engine.design.key_of(name)


def own_runs(engine: Any, name: str) -> int:
    """How many runs of its own a candidate has."""
    return int(engine.support(key_of(engine, name))["own_runs"])


def has_cost(engine: Any, name: str) -> bool:
    """Whether a candidate has cost evidence: at least one of its own runs has dollars. A cost hint, a prior or the
    price of another candidate is none."""
    return int(engine.support(key_of(engine, name))["own_priced_runs"]) > 0


def supported(engine: Any, experiment: Experiment, candidate: str) -> bool:
    """Whether a candidate has at least `min_runs` runs of its own."""
    return own_runs(engine, candidate) >= experiment.min_runs


def line_for(experiment: Experiment) -> float:
    """How sure the belief must be for a verdict."""
    if experiment.sure is not None:
        return experiment.sure
    return next(line for most, line in LINES[experiment.goal.kind] if len(experiment.names) <= most)


def _joint(engine: Any, names: Sequence[str], tasks: Sequence[str] | None) -> tuple[np.ndarray, np.ndarray]:
    """Draws of quality and cost, one column per name. Two names with one key share their column."""
    keys = [key_of(engine, n) for n in names]
    once = sorted(set(keys))
    q, c = engine.draws(once, DRAWS, np.random.default_rng(SEED), tasks=tasks)
    place = {k: i for i, k in enumerate(once)}
    at = [place[k] for k in keys]
    return np.asarray(q)[:, at], np.asarray(c)[:, at]


# What a goal means.


def meets(goal: Goal, quality: Any, cost: Any, base_quality: Any, base_cost: Any) -> np.ndarray:
    """Whether a candidate meets the goal against the base, in each draw. Unknown dollars meet no limit on cost."""
    quality, cost = np.asarray(quality, float), np.asarray(cost, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        if goal.kind == "best_under_cost":
            better = quality > base_quality
            return better if goal.cost_cap_usd is None else better & (cost <= goal.cost_cap_usd)
        if goal.kind == "cheapest_within_margin":
            return (quality >= np.asarray(base_quality) - goal.margin) & (cost < base_cost)
        return _per_accepted(quality, cost) < _per_accepted(base_quality, base_cost)


def _per_accepted(quality: Any, cost: Any) -> np.ndarray:
    quality, cost = np.asarray(quality, float), np.asarray(cost, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(quality > 0, cost / quality, np.inf) + 0.0 * cost


def best_of(goal: Goal, quality: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """The column of the best candidate in each draw, or -1 in a draw where none can be the best."""
    with np.errstate(invalid="ignore"):
        if goal.kind == "best_under_cost":
            fits = np.ones_like(quality, bool) if goal.cost_cap_usd is None else cost <= goal.cost_cap_usd
            value = np.where(fits, quality, -np.inf)
        elif goal.kind == "cheapest_within_margin":
            fits = (quality >= quality.max(axis=1, keepdims=True) - goal.margin) & ~np.isnan(cost)
            value = np.where(fits, -cost, -np.inf)
        else:
            price = _per_accepted(quality, cost)
            fits = np.isfinite(price)
            value = np.where(fits, -price, -np.inf)
    return np.where(fits.any(axis=1), value.argmax(axis=1), -1)


def order(goal: Goal) -> Callable[[Any, str], tuple[float, str]]:
    """The sort key that puts the best of several candidates that meet the goal first."""
    def rank(engine: Any, name: str) -> tuple[float, str]:
        key = [key_of(engine, name)]
        q, c = float(engine.q(key)[0]), float(engine.c(key)[0])
        if goal.kind == "best_under_cost":
            value = -q
        else:
            value = c if goal.kind == "cheapest_within_margin" else float(_per_accepted(q, c))
        return (math.inf if math.isnan(value) else value, name)
    return rank


def sure(engine: Any, experiment: Experiment, candidate: str, tasks: Sequence[str] | None = None) -> float | None:
    """The share of draws in which a candidate meets the goal against the base; with no base, in which it is the
    best. None when the goal has cost in it and the candidate or the base has no cost evidence."""
    goal = experiment.goal
    if candidate == goal.base:
        return None
    if goal.reads_cost and not all(has_cost(engine, n) for n in {candidate, goal.base or candidate}):
        return None
    if goal.base is None:
        names = list(experiment.names)
        q, c = _joint(engine, names, tasks)
        best, at = best_of(goal, q, c), names.index(candidate)
        twins = [i for i, n in enumerate(names) if key_of(engine, n) == key_of(engine, candidate)]
        return float(np.isin(best, [at, *twins]).mean())
    q, c = _joint(engine, [goal.base, candidate], tasks)
    return float(meets(goal, q[:, 1], c[:, 1], q[:, 0], c[:, 0]).mean())


def sure_none(engine: Any, experiment: Experiment) -> float | None:
    """The share of draws in which no candidate meets the goal against the base, read from the joint draws. None with
    no base, or when the goal has cost in it and the base or a listed candidate has no cost evidence."""
    goal, names = experiment.goal, list(experiment.names)
    others = [n for n in names if n != goal.base]
    if goal.base is None or (goal.reads_cost and not all(has_cost(engine, n) for n in names)):
        return None
    if not others:
        return 1.0
    q, c = _joint(engine, [goal.base, *others], None)
    met = meets(goal, q[:, 1:], c[:, 1:], q[:, :1], c[:, :1])
    return float((~met.any(axis=1)).mean())


# When there is a verdict.


def left(experiment: Experiment, state: LoopState) -> dict[str, Any]:
    """The budget and what is left of it."""
    runs, usd = experiment.budget["runs"], experiment.budget.get("usd")
    return {"runs": runs, "usd": usd, "runs_left": max(0, runs - state.made()),
            "usd_left": None if usd is None else max(0.0, usd - state.spent.usd)}


def price_of(engine: Any, experiment: Experiment, state: LoopState, names: Sequence[str]) -> float | None:
    """What one run of each of some candidates is planned to cost, with judging, or None when none can be planned."""
    prices = list(engine.plan_price([key_of(engine, n) for n in names])) if names else []
    if any(p is None or math.isnan(p) for p in prices):
        return None
    judged = len(state.scored) + len(state.no_score)
    each = state.spent.judging_usd / judged if judged else 0.0
    return math.fsum(float(p) for p in prices) + each * len(prices)


def fits(engine: Any, experiment: Experiment, state: LoopState, names: Sequence[str]) -> bool:
    """Whether one more run of each of some candidates fits in what is left of the budget."""
    rest = left(experiment, state)
    if len(names) > rest["runs_left"]:
        return False
    price = price_of(engine, experiment, state, names) if rest["usd_left"] is not None else None
    return price is None or price <= rest["usd_left"] + 1e-12


def wants_held_back(engine: Any, experiment: Experiment, state: LoopState) -> str | None:
    """The candidate that qualifies on the search tasks and must still run on the held back tasks, or None."""
    if experiment.held_back_use != "last" or not experiment.held_back:
        return None
    for name in _qualified(engine, experiment):
        if not _ran_held_back(experiment, state, name):
            return name
        value = sure(engine, experiment, name, tasks=list(experiment.held_back))
        if value is not None and value >= line_for(experiment):
            return None  # it has its verdict
    return None


def _ran_held_back(experiment: Experiment, state: LoopState, candidate: str) -> bool:
    """Whether the candidate and the base each have a run, scored or with no score, on every held back task."""
    done = {(state.runs[r].arm, state.runs[r].task) for r in state.filler.values()
            if r in state.scored or r in state.no_score}
    return all((name, task) in done or state.status((name, task, block_name(task, 1))) == "failed"
               for name in {candidate, experiment.base or candidate} for task in experiment.held_back)


def _qualified(engine: Any, experiment: Experiment) -> list[str]:
    """The candidates that are sure enough on the search tasks, and supported, the best first."""
    line, base = line_for(experiment), experiment.base
    if base is not None and not supported(engine, experiment, base):
        return []
    found = []
    for name in experiment.names:
        if name == base or not supported(engine, experiment, name):
            continue
        value = sure(engine, experiment, name)
        if value is not None and value >= line:
            found.append(name)
    rank = order(experiment.goal)
    return sorted(found, key=lambda n: rank(engine, n))


def verdict(engine: Any, experiment: Experiment, state: LoopState, ended: str | None = None,
            block: Sequence[str] | None = None) -> Verdict | None:
    """The verdict, or None when the experiment goes on.

    `ended`: why a policy makes no more runs. `block`: the candidates of the block the policy would run next, every
    listed one by default; when it does not fit in the budget, the experiment cannot go on.
    """
    line, base = line_for(experiment), experiment.base
    word = "adopt" if base is not None else "best"
    held = experiment.held_back_use == "last" and bool(experiment.held_back)
    for name in _qualified(engine, experiment):
        value, claim = sure(engine, experiment, name), _claim(experiment, held)
        if held:
            if not _ran_held_back(experiment, state, name):
                break  # the last runs come first
            value = sure(engine, experiment, name, tasks=list(experiment.held_back))
            if value is None or value < line:
                continue
        return Verdict(word, name, value, line, claim, _grounds(engine, experiment, word, name, value, line),
                       *_checked(engine, experiment, held))
    if base is not None:
        none = sure_none(engine, experiment)
        if none is not None and none >= line and all(supported(engine, experiment, n) for n in experiment.names):
            return Verdict("keep", base, none, line, _claim(experiment, False),
                           _grounds(engine, experiment, "keep", base, none, line),
                           *_checked(engine, experiment, False))
    why = ended
    if why is None and not fits(engine, experiment, state, block or experiment.names):
        why = "what is left of the budget does not hold one more block"
    if why is None:
        return None
    name, value = leader(engine, experiment)
    return Verdict("undecided", name, value, line, _claim(experiment, False),
                   f"{why}; " + _grounds(engine, experiment, "undecided", name, value, line),
                   *_checked(engine, experiment, False))


def leader(engine: Any, experiment: Experiment) -> tuple[str | None, float | None]:
    """The candidate that is closest to a verdict, with its `sure`. One whose `sure` is not known comes last."""
    names = [n for n in experiment.names if n != experiment.base]
    if not names:
        return experiment.base, None
    rank = order(experiment.goal)
    scored = [(sure(engine, experiment, n), n) for n in names]
    best = min(scored, key=lambda s: (s[0] is None, -(s[0] or 0.0), rank(engine, s[1])))
    return best[1], best[0]


def _claim(experiment: Experiment, held: bool) -> str:
    tasks = len(experiment.held_back) if held else len(experiment.tasks)
    return f"the {counted(tasks, 'held back task' if held else 'search task')} of the experiment"


def describe_goal(experiment: Experiment) -> str:
    """The goal in words, in the numbers the code reads."""
    goal, base = experiment.goal, experiment.base
    if goal.kind == "best_under_cost":
        cap = "" if goal.cost_cap_usd is None else f" at no more than {goal.cost_cap_usd:g} USD a run"
        return (f"the highest {goal.score}" if base is None else f"a higher {goal.score} than {base}") + cap
    if goal.kind == "cheapest_within_margin":
        if base is None:
            return f"the lowest cost, with {goal.score} at most {goal.margin:g} below the highest (on 0 to 1)"
        return f"a lower cost than {base}, with {goal.score} at most {goal.margin:g} lower (on 0 to 1)"
    return "the lowest cost for each accepted result" if base is None else \
        f"a lower cost for each accepted result than {base}"


def _grounds(engine: Any, experiment: Experiment, word: str, name: str | None, value: float | None,
             line: float) -> str:
    said = "cannot be said" if value is None else f"is {value:.3f}"
    if word == "keep":
        return f"the chance that no candidate has {describe_goal(experiment)} {said}, and {line:g} is needed"
    if name is None:
        return "there is no candidate"
    short = "" if supported(engine, experiment, name) else \
        f"; it has {counted(own_runs(engine, name), 'run')} of its own and {experiment.min_runs} are needed"
    return f"the chance that {name} has {describe_goal(experiment)} {said}, and {line:g} is needed{short}"


def _checked(engine: Any, experiment: Experiment, held: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What a verdict checked, and what it did not."""
    checked, missing = [experiment.goal.score], []
    without = [n for n in experiment.names if not has_cost(engine, n)]
    if experiment.goal.reads_cost and not without:
        checked.append("cost")
    elif without:
        shown = ", ".join(without[:5]) + (" and more" if len(without) > 5 else "")
        missing.append(f"cost: no dollars for {shown}" if experiment.goal.reads_cost else
                       f"cost: the goal does not read it, and {shown} has no dollars")
    else:
        missing.append("cost: the goal does not read it")
    if held:
        checked.append("held back tasks")
    elif experiment.held_back:
        missing.append("held back tasks")
    return tuple(checked), tuple(missing)
