"""A second look at a leader among many: its gain as the winner model of `gate` shrinks it. It is a cross check of the
belief's own number, and never a verdict."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

from ..contracts import goals
from ..contracts.experiment import Experiment
from ..contracts.state import LoopState
from . import shown

MANY = 2  # how many scored candidates beside the base make a leader one that was picked
FEW = 4  # with fewer than this, the shrinking rests on the model's own prior
LEAST = 1e-6  # a standard error below this is none: the scores have no noise to shrink for
NOTE = "a cross check, never a verdict"

Scores = dict[str, tuple[float, float | None]]  # by key: a score on 0 to 1, and its standard error when it is known


def second_look(experiment: Experiment, engine: Any, state: LoopState) -> dict[str, Any]:
    """The gain over the base of the candidate that is closest to a verdict. `raw` is the plain difference of the scores,
    `belief` what the belief holds, and `shrunk` what the winner model gives for one picked among so many scored
    candidates, each with a range. `shrunk` is None when it cannot be worked out, and `why` says why."""
    out: dict[str, Any] = {"cross_check": True, "note": NOTE, "candidate": None, "base": experiment.base,
                           "candidates": 0, "few": False, "raw": None, "belief": None, "shrunk": None, "why": None}
    if experiment.base is None:
        return {**out, "why": "there is no base to gain on"}
    base, scores = goals.key_of(engine, experiment.base), _scores(experiment, engine, state)
    out["candidates"] = max(0, len(scores) - 1)
    if out["candidates"] < MANY:
        return {**out, "why": f"it takes {MANY} candidates with scores on tasks of the base"}
    name, _ = goals.leader(engine, experiment)
    leader = goals.key_of(engine, name)
    out.update(candidate=name, few=out["candidates"] < FEW)
    if leader == base or leader not in scores:
        return {**out, "why": f"{name} has no score of its own on a task of the base"}
    mean, cov = engine.normal([base, leader])
    out.update(raw=scores[leader][0] - scores[base][0],
               belief=shown.span(float(mean[1] - mean[0]), float(cov[0][0] + cov[1][1] - 2 * cov[0][1])))
    if None in [se for _, se in scores.values()]:
        return {**out, "why": "no candidate has two runs on one task, so the spread between runs is not known"}
    if min(se for _, se in scores.values()) < LEAST:
        return {**out, "why": "the runs of one candidate on one task do not differ, so there is no noise to shrink for"}
    return {**out, "shrunk": _shrunk(scores, base, leader)}


def _scores(experiment: Experiment, engine: Any, state: LoopState) -> Scores:
    """The score of the base, and of each other listed candidate with a run on one of the base's tasks, made as `gate`
    makes them: the mean of a candidate's means on the tasks, with the spread between runs of one task pooled over the
    candidates. A candidate that has not run every task of the base is held against the base on those it has."""
    held = shown.values(experiment, state)
    listed = list(dict.fromkeys(goals.key_of(engine, n) for n in experiment.names))
    cells = shown.cells((state.runs[r] for r in sorted(held)), held,
                        lambda r: k if (k := engine.design.keys.get(r.arm)) in listed else None)
    base = goals.key_of(engine, experiment.base)
    tasks = [t for t in experiment.tasks if t in cells.get(base, {})]
    if not tasks:
        return {}
    weight, noise = shown.weights(experiment), _noise(cells, experiment.tasks)

    def variance(key: str, some: list[str]) -> float:
        total = math.fsum(weight[t] for t in some)
        return math.fsum(weight[t] ** 2 * noise[t] / len(cells[key][t]) for t in some) / total ** 2

    at = shown.mean(cells[base], tasks, weight)
    of_base = variance(base, tasks) if noise else None
    out: Scores = {base: (at, math.sqrt(of_base) if noise else None)}
    for key in listed:
        both = [t for t in tasks if t in cells.get(key, {})]
        if key == base or not both:
            continue
        gain = shown.mean(cells[key], both, weight) - shown.mean(cells[base], both, weight)
        se = None
        if noise:  # so that with the base's own error the error of the gain is whole
            own = variance(key, both)
            se = math.sqrt(max(own, own + variance(base, both) - of_base))
        out[key] = (at + gain, se)
    return out


def _noise(cells: shown.Cells, tasks: tuple[str, ...]) -> Mapping[str, float]:
    """The variance between runs of one candidate on one task, by task, pooled over the candidates. A task on which no
    candidate ran twice has the pool over all tasks. Empty when no candidate ran any task twice."""
    squares: dict[str, float] = dict.fromkeys(tasks, 0.0)
    free: dict[str, int] = dict.fromkeys(tasks, 0)
    for cell in cells.values():
        for task, some in cell.items():
            mid = math.fsum(some) / len(some)
            squares[task] += math.fsum((x - mid) ** 2 for x in some)
            free[task] += len(some) - 1
    in_all = sum(free.values())
    if not in_all:
        return {}
    pool = math.fsum(squares.values()) / in_all
    return {t: squares[t] / free[t] if free[t] else pool for t in tasks}


def _shrunk(scores: Scores, base: str, leader: str) -> dict[str, float]:
    """The winner model's gain of the leader, at the defaults of today's command for scores on 0 to 1."""
    from ..gate.winner_model import Data, fit

    others, none = [k for k in scores if k != base], np.array([])
    found = fit(Data(y_p=scores[base][0], s_p=scores[base][1], y=np.array([scores[k][0] for k in others]),
                     s=np.array([scores[k][1] for k in others]), w=others.index(leader), bound=none, count=none,
                     s_c=none), scale="fraction", view="sparse")
    lo, hi = found.quantiles([shown.TAIL, 1 - shown.TAIL])
    return {"mean": found.mean, "lo": lo, "hi": hi}
