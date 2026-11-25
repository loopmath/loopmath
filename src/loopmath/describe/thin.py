"""The report on one experiment, or on everything in the log. It only reads: it gives no verdict and fits nothing."""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping, Sequence

from ..contracts import answers, goals
from ..contracts import state as st
from ..contracts.experiment import Experiment
from ..contracts.interfaces import NotBuilt, Report
from ..contracts.state import LoopState, Overview

LOST_MOST = 3  # how many tasks are named for a candidate that lost to the base on them

class ThinDescriber:
    """What the belief holds of each candidate and of each task, what was decided, and what the log says is wrong."""

    def describe(self, experiment: Experiment | None, engine: Any, state: LoopState | Overview) -> Report:
        """The report on an experiment, or with None on everything."""
        if experiment is None:
            return _everything(state)
        candidates = _candidates(experiment, engine, state)
        tasks = _tasks(experiment, engine, [c["name"] for c in candidates if c["name"] in engine.design.keys])
        return answers.describe_answer(
            experiment, engine, state, candidates=candidates, tasks=tasks,
            criteria=answers.criteria_means(experiment, state), lost_where=_lost(experiment, tasks),
            parts=_parts(engine),
            warn=answers.engine_says(engine, [c["name"] for c in candidates if c["quality"] is not None]))


def _everything(state: Overview) -> Report:
    """Every experiment with its count of runs, and the count of runs that name none. That count is no warning: a
    run of a judge study names no experiment, and neither does a run that was made before there was one."""
    held = [{"id": e.id, "goal": goals.describe_goal(e), "runs": len(state.states[e.id].runs)}
            for e in state.experiments]
    return answers.describe_answer(None, None, state, numbers={"experiments": held, "runs": len(state.others)})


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


def _lost(experiment: Experiment, tasks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The search tasks on which each candidate lost most to the base, from the means that are shown."""
    base, out = experiment.base, []
    if base is None:
        return []
    shown = [t for t in tasks if t["means"] is not None]
    for name in experiment.names:
        lost = sorted(((t["means"][base] - t["means"][name], t["task"]) for t in shown), key=lambda x: (-x[0], x[1]))
        out += [{"candidate": name, "by": "task", "where": task, "lost": by} for by, task in lost[:LOST_MOST] if by > 0]
    return out


def _parts(engine: Any) -> list[dict[str, Any]]:
    """Each part's effect, or none when the engine has no effects yet."""
    try:
        return engine.effects()
    except NotBuilt:
        return []
