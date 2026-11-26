"""What a goal means, and when there is a verdict. Nothing else in the code may state either.

Every number comes from joint draws of quality and cost, with one seed and one number of draws, so the same log gives
the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..output import counted
from .experiment import SURE, Experiment, Goal
from .state import LoopState, block_name
from .values import is_amount

DRAWS = 8192
SEED = 20251124

VERDICTS = ("adopt", "keep", "best", "undecided")

# How sure the belief must be, by goal and number of candidates, when the experiment states no number of its own:
# (goal, the most candidates the entry is for, the line). Flat for now; a simulation fills it.
LINES: dict[str, tuple[tuple[float, float], ...]] = {kind: ((math.inf, SURE),) for kind in
                                                     ("best_under_cost", "cheapest_within_margin",
                                                      "cost_per_accepted")}


@dataclass(frozen=True)
class Looks:
    """Which look at the verdict this is, counted from 1, and how many the policy plans in all, or None when it cannot
    say. A policy works both out from the state of the log, never from a count of calls, so the same log gives the
    same line."""

    nth: int
    planned: int | None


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
    looks: Looks | None = None  # the looks its line was read with, as the policy gave them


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


def line_for(experiment: Experiment, looks: Looks | None = None) -> float:
    """How sure the belief must be for a verdict. `looks` is not read yet: the table is flat."""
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
    """The column of the best candidate in each draw, or -1 in a draw where none can be the best, or where one whose
    cost is unknown could be."""
    unknown = np.isnan(cost)
    with np.errstate(invalid="ignore"):
        if goal.kind == "best_under_cost":
            capped = goal.cost_cap_usd is not None
            fits = cost <= goal.cost_cap_usd if capped else np.ones_like(quality, bool)
            value = np.where(fits, quality, -np.inf)
            rival = unknown & (quality > value.max(axis=1, keepdims=True)) if capped else np.zeros_like(unknown)
        elif goal.kind == "cheapest_within_margin":
            near = quality >= quality.max(axis=1, keepdims=True) - goal.margin
            fits, rival = near & ~unknown, near & unknown
            value = np.where(fits, -cost, -np.inf)
        else:
            price = _per_accepted(quality, cost)
            fits, rival = np.isfinite(price), unknown & (quality > 0)
            value = np.where(fits, -price, -np.inf)
    return np.where(fits.any(axis=1) & ~rival.any(axis=1), value.argmax(axis=1), -1)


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


def taken_usd(experiment: Experiment, engine: Any, state: LoopState) -> float:
    """What the runs that a take holds and that are not here yet were planned to cost when they were taken. A take
    keeps its answer. Where that says what one run of each candidate was planned to cost (`numbers.planned_usd`), a
    run costs that; else each run of the take has an equal share of the answer's price; else it is priced as of now,
    when there is an engine to ask."""
    held, out = state.takes.runs, []
    for line in state.decisions:
        if line["did"] != "take":
            continue
        answer = line.get("answer") or {}
        each, usd = (answer.get("numbers") or {}).get("planned_usd"), (answer.get("price_usd") or {}).get("usd")
        for run in line["runs"]:
            if run["id"] not in held or run["id"] in state.runs:
                continue
            own = each.get(run["arm"]) if isinstance(each, dict) else None
            if is_amount(own):
                out.append(own)
            elif is_amount(usd):
                out.append(usd / len(line["runs"]))
            elif engine is not None and run["arm"] in experiment.names:
                out.append(price_of(engine, experiment, state, [run["arm"]]) or 0.0)
    return math.fsum(out)


def left_with_takes(experiment: Experiment, engine: Any, state: LoopState) -> dict[str, Any]:
    """The budget and what is left of it, as an answer shows it: `left`, less what the runs that are taken and not
    here yet were planned to cost. Such a run is going to be paid, so its planned dollars are spent until it is here
    or its take is overruled. `runs_left` needs no such step: `left` counts a taken run among the runs that are made.
    `verdict` and `fits` read `left`: the planned dollars of a run that is still out do not end an experiment."""
    rest = left(experiment, state)
    if rest["usd_left"] is not None:
        rest["usd_left"] = max(0.0, rest["usd_left"] - taken_usd(experiment, engine, state))
    return rest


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


def wants_held_back(engine: Any, experiment: Experiment, state: LoopState, looks: Looks | None = None) -> str | None:
    """The candidate that qualifies on the search tasks and must still run on the held back tasks, or None."""
    if experiment.held_back_use != "last" or not experiment.held_back:
        return None
    line = line_for(experiment, looks)
    for name in _qualified(engine, experiment, line):
        if not _ran_held_back(experiment, state, name):
            return name
        value = _sure_held_back(engine, experiment, state, name)[0]
        if value is not None and value >= line:
            return None  # it has its verdict
    return None


def _ran_held_back(experiment: Experiment, state: LoopState, candidate: str) -> bool:
    """Whether the candidate and the base each have a run, scored or with no score, on every held back task."""
    done = {(state.runs[r].arm, state.runs[r].task) for r in state.filler.values()
            if r in state.scored or r in state.no_score}
    return all((name, task) in done or state.status((name, task, block_name(task, 1))) == "failed"
               for name in {candidate, experiment.base or candidate} for task in experiment.held_back)


def _sure_held_back(engine: Any, experiment: Experiment, state: LoopState,
                    candidate: str) -> tuple[float | None, list[str]]:
    """How sure a candidate is on the held back tasks where it and the base both have a score, and those tasks. None
    when there is no such task: a run that gave no score says nothing."""
    scored = {(state.runs[r].arm, state.runs[r].task) for r in state.filler.values() if r in state.scored}
    both = {candidate, experiment.base or candidate}
    tasks = [t for t in experiment.held_back if all((n, t) in scored for n in both)]
    return (sure(engine, experiment, candidate, tasks=tasks) if tasks else None), tasks


def _qualified(engine: Any, experiment: Experiment, line: float) -> list[str]:
    """The candidates that are sure enough on the search tasks, and supported, the best first."""
    base = experiment.base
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
            block: Sequence[str] | None = None, looks: Looks | None = None) -> Verdict | None:
    """The verdict, or None when the experiment goes on.

    `ended`: why a policy makes no more runs. `block`: the candidates of the block the policy would run next, every
    listed one by default; when it does not fit in the budget, the experiment cannot go on. `looks`: for `line_for`;
    the verdict carries them, so that who reads its line later can read it the same way.
    """
    line, base = line_for(experiment, looks), experiment.base
    word = "adopt" if base is not None else "best"
    held = experiment.held_back_use == "last" and bool(experiment.held_back)
    for name in _qualified(engine, experiment, line):
        value, tasks = sure(engine, experiment, name), []
        if held:
            if not _ran_held_back(experiment, state, name):
                break  # the last runs come first
            value, tasks = _sure_held_back(engine, experiment, state, name)
            if value is None or value < line:
                continue
        return Verdict(word, name, value, line, _claim(experiment, tasks),
                       _grounds(engine, experiment, word, name, value, line), *_checked(engine, experiment, held),
                       looks=looks)
    if base is not None:
        none = sure_none(engine, experiment)
        if none is not None and none >= line and all(supported(engine, experiment, n) for n in experiment.names):
            return Verdict("keep", base, none, line, _claim(experiment),
                           _grounds(engine, experiment, "keep", base, none, line),
                           *_checked(engine, experiment, False), looks=looks)
    why = ended
    if why is None and not fits(engine, experiment, state, block or experiment.names):
        why = "what is left of the budget does not hold one more block"
    if why is None:
        return None
    name, value = leader(engine, experiment)
    return Verdict("undecided", name, value, line, _claim(experiment),
                   f"{why}; " + _grounds(engine, experiment, "undecided", name, value, line),
                   *_checked(engine, experiment, False), looks=looks)


def leader(engine: Any, experiment: Experiment) -> tuple[str | None, float | None]:
    """The candidate that is closest to a verdict, with its `sure`. One whose `sure` is not known comes last."""
    names = [n for n in experiment.names if n != experiment.base]
    if not names:
        return experiment.base, None
    rank = order(experiment.goal)
    scored = [(sure(engine, experiment, n), n) for n in names]
    best = min(scored, key=lambda s: (s[0] is None, -(s[0] or 0.0), rank(engine, s[1])))
    return best[1], best[0]


def _claim(experiment: Experiment, held: Sequence[str] = ()) -> str:
    """What a verdict covers: the search tasks, or the held back tasks it was read on."""
    if not held:
        return f"the {counted(len(experiment.tasks), 'search task')} of the experiment"
    some = f"{len(held)} of " if len(held) < len(experiment.held_back) else ""
    return f"{some}the {counted(len(experiment.held_back), 'held back task')} of the experiment"


def describe_goal(experiment: Experiment, written: Mapping[str, str] | None = None) -> str:
    """The goal in words, in the numbers the code reads. A score for which lower is better is named as the quality in
    it: that is what is compared, on 0 to 1 with higher as better. `written` gives, for `cost_cap_usd` or `margin`,
    the text to print in its place, for one who shows a number as the customer wrote it."""
    goal, base = experiment.goal, experiment.base
    scoring = experiment.scoring_of(goal.score)
    score = f"quality in {goal.score}" if scoring is not None and scoring.better == "lower" else goal.score

    def said(member: str) -> str:
        return (written or {}).get(member) or f"{getattr(goal, member):.12g}"  # every digit of a cap, and no 1e+06

    if goal.kind == "best_under_cost":
        cap = "" if goal.cost_cap_usd is None else f" at no more than {said('cost_cap_usd')} USD a run"
        return (f"the highest {score}" if base is None else f"a higher {score} than {base}") + cap
    if goal.kind == "cheapest_within_margin":
        if base is None:
            return f"the lowest cost, with {score} at most {said('margin')} below the highest (on 0 to 1)"
        return f"a lower cost than {base}, with {score} at most {said('margin')} lower (on 0 to 1)"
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
    if any(engine.misfit(key_of(engine, n)) == "not checked" for n in experiment.names):
        missing.append("fit: the engine does not check whether its model fits")
    return tuple(checked), tuple(missing)
