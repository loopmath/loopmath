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
    if state.rows is None:
        return {**out, "why": shown.NOT_SCORED}
    base, cells = goals.key_of(engine, experiment.base), _cells(experiment, engine, state)
    out["candidates"] = max(0, len(cells) - 1) if base in cells else 0
    if out["candidates"] < MANY:
        return {**out, "why": f"it takes {MANY} candidates with scores beside a base with scores"}
    if any(set(c) != set(cells[base]) for c in cells.values()):
        return {**out, "why": "the candidates ran different tasks, so their scores differ by the tasks"}
    name, _ = goals.leader(engine, experiment)
    leader = goals.key_of(engine, name)
    out.update(candidate=name, few=out["candidates"] < FEW)
    if leader == base or leader not in cells:
        return {**out, "why": f"{name} has no score of its own"}
    scores = _scores(experiment, cells)
    mean, cov = engine.normal([base, leader])
    out.update(raw=scores[leader][0] - scores[base][0],
               belief=shown.span(float(mean[1] - mean[0]), float(cov[0][0] + cov[1][1] - 2 * cov[0][1])))
    if None in [se for _, se in scores.values()]:
        return {**out, "why": "no candidate has two runs on one task, so the spread between runs is not known"}
    if min(se for _, se in scores.values()) < LEAST:
        return {**out, "why": "the runs of one candidate on one task do not differ, so there is no noise to shrink for"}
    return {**out, "shrunk": _shrunk(scores, base, leader)}


def _cells(experiment: Experiment, engine: Any, state: LoopState) -> shown.Cells:
    """The qualities of the listed candidates that have scored runs, by key, in the order of the list."""
    rows = shown.rows(experiment, state).values()
    listed = dict.fromkeys(goals.key_of(engine, n) for n in experiment.names)
    return shown.cells({key: [r for r in rows if r.key == key] for key in listed}, "quality")


def _scores(experiment: Experiment, cells: shown.Cells) -> Scores:
    """The score of each candidate, made as `gate` makes them: the mean of its means on the tasks, with the spread between
    runs of one task pooled over the candidates. They all ran the same tasks."""
    weight, noise = shown.weights(experiment), _noise(cells, experiment.tasks)

    def error(cell: Mapping[str, list[float]]) -> float:
        return math.sqrt(math.fsum(weight[t] ** 2 * noise[t] / len(cell[t]) for t in cell)) / math.fsum(
            weight[t] for t in cell)

    return {k: (shown.mean(c, list(c), weight), error(c) if noise else None) for k, c in cells.items()}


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
