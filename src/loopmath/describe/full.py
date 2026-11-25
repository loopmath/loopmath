"""The report on one experiment, or on everything in the log. It only reads: it gives no verdict and fits nothing."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from ..contracts import answers, goals
from ..contracts import state as st
from ..contracts.experiment import Experiment
from ..contracts.interfaces import NotBuilt, Report
from ..contracts.state import LoopState, Overview
from .everything import everything
from .frontier_view import frontier_view
from .second_look import second_look
from .was_right import summary, was_right

LOST_MOST = 3  # how many tasks, and how many criteria, are named for a candidate that lost to the base on them


class FullDescriber:
    """What the belief holds of each candidate, task, criterion and part, the frontier of quality and cost, what was
    decided and whether it held, and what the log says is wrong."""

    def describe(self, experiment: Experiment | None, engine: Any, state: LoopState | Overview) -> Report:
        """The report on an experiment, or with None on everything. With None, `engine` is the belief over everything
        in the log, or None when there is none."""
        if experiment is None:
            return everything(engine, state)
        candidates = _candidates(experiment, engine, state)
        tasks = _tasks(experiment, engine, [c["name"] for c in candidates if c["name"] in engine.design.keys])
        criteria = answers.criteria_means(experiment, state)
        decisions = was_right(experiment, engine, state)
        return answers.describe_answer(
            experiment, engine, state, candidates=candidates, tasks=tasks, criteria=criteria,
            lost_where=[*_lost(experiment, "task", tasks), *_lost(experiment, "criterion", criteria)],
            parts=_parts(engine),
            warn=answers.engine_says(engine, [c["name"] for c in candidates if c["quality"] is not None]),
            numbers={"frontier": frontier_view(experiment, engine),
                     "was_right": {"decisions": decisions, "summary": summary(decisions)},
                     "second_look": second_look(experiment, engine, state)})


def _candidates(experiment: Experiment, engine: Any, state: LoopState) -> list[dict[str, Any]]:
    """The listed candidates in their order, then every other arm that has a run, by name. Each has the counts of the
    runs it rests on."""
    rests = answers.rests_on(experiment, engine, state)["candidates"]
    out = [{**answers.candidate_entry(experiment, engine, state, name), "not_asked_runs": held["not_asked_runs"]}
           for name, held in rests.items()]
    others = Counter(state.runs[run].arm for run, c in state.counted.items() if st.UNDECLARED in c.counts)
    for name, runs in sorted(others.items()):
        entry = (answers.candidate_entry(experiment, engine, state, name) if name in engine.design.keys
                 else _unknown(name))
        out.append({**entry, "not_asked_runs": runs})
    return out


def _unknown(name: str) -> dict[str, Any]:
    """The entry of an arm that the experiment does not list and that has no run the belief uses: its runs failed, or
    are on tasks the experiment does not list. Nothing is known of it, and nothing is said."""
    return {"name": name, "parts": {}, "base": False, "listed": False, "quality": None, "cost_usd": None,
            "own_runs": 0, "priced_runs": 0, "sure": None, "misfit": None}


def _tasks(experiment: Experiment, engine: Any, names: Sequence[str]) -> list[dict[str, Any]]:
    """The mean of each candidate on each search task, for every candidate the belief holds. A held back task is named,
    and the belief is not asked about it."""
    tasks = list(experiment.tasks)
    mean, _ = engine.by_task([goals.key_of(engine, n) for n in names], tasks)
    out: list[dict[str, Any]] = [{"task": task, "means": {n: float(mean[i, j]) for i, n in enumerate(names)}}
                                 for j, task in enumerate(tasks)]
    return out + [{"task": task, "means": None} for task in experiment.held_back]


def _lost(experiment: Experiment, by: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The search tasks or the criteria on which each candidate lost most to the base, from the means that are shown.
    One without a mean of both says nothing."""
    base, out = experiment.base, []
    shown = [(r[by], r["means"]) for r in rows if r["means"] is not None and base in r["means"]]
    for name in experiment.names:
        lost = sorted(((means[base] - means[name], where) for where, means in shown if name in means),
                      key=lambda x: (-x[0], x[1]))
        out += [{"candidate": name, "by": by, "where": where, "lost": x} for x, where in lost[:LOST_MOST] if x > 0]
    return out


def _parts(engine: Any) -> list[dict[str, Any]]:
    """Each part's effect, or none when the engine has no effects yet."""
    try:
        return engine.effects()
    except NotBuilt:
        return []
