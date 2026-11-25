"""What several views need: what runs showed, as plain means, and a range. Nothing here is fitted, and nothing reads a
held back task."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Callable, Iterable, Mapping, Sequence

from ..contracts import answers
from ..contracts.experiment import Experiment
from ..contracts.state import LoopState, Run

Cells = dict[str, dict[str, list[float]]]  # the values of some runs, by candidate and by task
TAIL = (1 - answers.RANGE) / 2  # the share of the belief on either side of a range
_Z = NormalDist().inv_cdf(1 - TAIL)


def span(mean: float, variance: float) -> dict[str, float]:
    """A mean with its range, as `answers.candidate_entry` prints one."""
    sd = math.sqrt(max(0.0, variance))
    return {"mean": mean, "lo": mean - _Z * sd, "hi": mean + _Z * sd}


def values(experiment: Experiment, state: LoopState) -> dict[str, float]:
    """What each run the belief uses showed on a search task, on 0 to 1, by run id: the mean over its judges. Under the
    goal `cost_per_accepted` it is 1 for a run that is accepted and 0 for one that is not, as in `state.run_rows`."""
    tasks, read = set(experiment.tasks), dict[str, list[float]]()
    for item in state.used:
        run, counted = state.runs.get(item["run"]), state.counted.get(item["run"])
        if run is not None and counted is not None and counted.used and run.task in tasks:
            read.setdefault(run.id, []).append(item["value"])
    out = {run: math.fsum(some) / len(some) for run, some in read.items()}
    if experiment.goal.kind == "cost_per_accepted":
        return {run: float(value >= experiment.goal.accept_at - 1e-12) for run, value in out.items()}
    return out


def cells(runs: Iterable[Run], held: Mapping[str, float | None], name_of: Callable[[Run], str | None]) -> Cells:
    """The values of some runs, by the name `name_of` gives each and by task. A run with no name or no value is left
    out."""
    out: Cells = {}
    for run in runs:
        name, value = name_of(run), held.get(run.id)
        if name is not None and value is not None:
            out.setdefault(name, {}).setdefault(run.task, []).append(value)
    return out


def weights(experiment: Experiment) -> dict[str, float]:
    """The weight of each search task."""
    stated = dict(experiment.task_weights)
    return {t: stated.get(t, 1.0) for t in experiment.tasks}


def mean(cell: Mapping[str, Sequence[float]], tasks: Sequence[str], weight: Mapping[str, float]) -> float | None:
    """The mean of a candidate's means on some tasks, under their weights. None when there is no task, or when it has no
    value on one of them."""
    if not tasks or any(not cell.get(t) for t in tasks):
        return None
    total = math.fsum(weight[t] for t in tasks)
    return math.fsum(weight[t] * math.fsum(cell[t]) / len(cell[t]) for t in tasks) / total
