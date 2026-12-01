"""What several views need: what runs showed, as plain means, and a range. Nothing here is fitted, and nothing reads a
held back task."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Mapping, Sequence

from ..contracts import answers
from ..contracts.experiment import Experiment
from ..contracts.state import LoopState, RunRow

Cells = dict[str, dict[str, list[float | None]]]  # the values of some runs, by candidate and by task
NOT_SCORED = "nothing scored the runs of this report, so their quality is unknown"
TAIL = (1 - answers.RANGE) / 2  # the share of the belief on either side of a range
_Z = NormalDist().inv_cdf(1 - TAIL)


def span(mean: float, variance: float) -> dict[str, float]:
    """A mean with its range, as `answers.candidate_entry` prints one."""
    sd = math.sqrt(max(0.0, variance))
    return {"mean": mean, "lo": mean - _Z * sd, "hi": mean + _Z * sd}


def quality_span(mean: float, variance: float) -> dict[str, float]:
    """The displayed interval of an absolute quality on its 0 to 1 scale."""
    interval = span(mean, variance)
    return {**interval, "lo": min(1.0, max(0.0, interval["lo"])), "hi": min(1.0, max(0.0, interval["hi"]))}


def rows(experiment: Experiment, state: LoopState) -> dict[str, RunRow]:
    """The scored runs on the search tasks, by run id, as the engine took them."""
    tasks = set(experiment.tasks)
    return {row.run: row for row in state.rows or () if row.task in tasks}


def cells(named: Mapping[str, Sequence[RunRow]], member: str) -> Cells:
    """One value of some runs, by candidate and by task. An unknown value stays, as None."""
    out: Cells = {}
    for name, some in named.items():
        for row in some:
            out.setdefault(name, {}).setdefault(row.task, []).append(getattr(row, member))
    return out


def weights(experiment: Experiment) -> dict[str, float]:
    """The weight of each search task."""
    stated = dict(experiment.task_weights)
    return {t: stated.get(t, 1.0) for t in experiment.tasks}


def mean(cell: Mapping[str, Sequence[float | None]], tasks: Sequence[str],
         weight: Mapping[str, float]) -> float | None:
    """The mean of a candidate's means on some tasks, under their weights. None when there is no task, when it has no
    value on one of them, or when a value on one of them is unknown."""
    if not tasks or any(not cell.get(t) or None in cell[t] for t in tasks):
        return None
    total = math.fsum(weight[t] for t in tasks)
    return math.fsum(weight[t] * math.fsum(cell[t]) / len(cell[t]) for t in tasks) / total
