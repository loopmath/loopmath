"""Scores from before the experiment, as statements: for each candidate the mean of its earlier scores, weighing at most
as many runs as the experiment asks for before a verdict."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import readings
from ..contracts.experiment import Experiment
from ..contracts.values import is_name, is_number, near
from . import state
from .source import source_of

NAMED = 10  # how many problems of a file are named
KIND = "scores"  # the kind of source of these statements
LEAST = 1e-6  # the fewest runs the scores of a candidate can be set to weigh


class BadScores(ValueError):
    """A file of earlier scores that cannot be taken. `problems` names each line."""

    def __init__(self, problems: list[str]) -> None:
        more = len(problems) - NAMED
        super().__init__("; ".join(problems[:NAMED]) + (f"; and {more} more" if more > 0 else ""))
        self.problems = problems


def read(found: Experiment, rows: Iterable[tuple[int, Any]]) -> tuple[dict[str, list[float]], int]:
    """The earlier scores of each candidate, as they were written, and how many lines gave no value. The lines are
    numbered. Each holds a `candidate` and a `value`, and may hold the `name` of the score; its other members are not
    read. Raises BadScores."""
    out: dict[str, list[float]] = {}
    problems: list[str] = []
    empty = 0
    lo, hi = found.scoring_of(found.goal.score).bounds
    for n, row in rows:
        if not isinstance(row, dict) or not {"candidate", "value"} <= row.keys():
            problems.append(f"line {n}: a JSON object with candidate and value is required")
            continue
        wrong, name, value = [], row["candidate"], row["value"]
        if name not in found.names:
            wrong.append(f"candidate: {name!r} is not a candidate of experiment {found.id!r}{near(str(name), found.names)}")
        if row.get("name") not in (None, found.goal.score):
            wrong.append(f"name: the score of the goal is {found.goal.score!r}, got {row['name']!r}")
        if value is not None and not (is_number(value) and lo <= value <= hi):
            wrong.append(f"value: a number from {lo!r} to {hi!r}, or null, is required")
        if wrong:
            problems += [f"line {n}: {text}" for text in wrong]
        elif value is None:
            empty += 1
        else:
            out.setdefault(name, []).append(value)
    if not problems and not out:
        problems.append("there is no score in the file")
    if problems:
        raise BadScores(problems)
    return out, empty


def most_runs(found: Experiment, weight: float | None) -> float:
    """How many runs the earlier scores of one candidate may weigh."""
    return found.min_runs if weight is None else min(weight, found.min_runs)


def statements(found: Experiment, keys: Mapping[str, str], earlier: Mapping[str, Sequence[float]],
               weight: float | None, source: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One statement per candidate with earlier scores. It weighs as many runs as it has scores, and no more than
    `most_runs`. Names with identical parts are one candidate, so they share what one may weigh."""
    most, out = most_runs(found, weight), []
    for name in found.names:
        if name not in earlier:
            continue
        scores = earlier[name]
        together = sum(len(held) for other, held in earlier.items() if keys[other] == keys[name])
        runs = min(together, most) * len(scores) / together
        out.append({"about": "quality", "candidate": name, "versus": None,
                    "value": _mean([_quality(found, v) for v in scores]), "sd": sd_worth(runs),
                    "source": {"kind": KIND, **source, "scores": len(scores), "mean": _mean(scores), "runs": runs}})
    return out


def sd_worth(runs: float) -> float:
    """The sd of a statement that weighs that many runs, and not a rounding more."""
    sd = math.sqrt(state.SPREAD / runs)
    while state.SPREAD / (sd * sd) > runs:
        sd = math.nextafter(sd, math.inf)
    return sd


def earlier_of(found: Experiment) -> list[dict[str, Any]]:
    """The lines that hold, of statements about a candidate that were made from earlier scores."""
    return [line for line in found.priors
            if line["event"] == "prior" and source_of(line["statement"]).get("kind") == KIND
            and is_name(line["statement"].get("candidate")) and line["statement"].get("versus") is None]


def _quality(found: Experiment, value: float) -> float:
    """An earlier score as the quality of a run."""
    quality = readings.unit(value, found.scoring_of(found.goal.score))
    if found.goal.kind == "cost_per_accepted":  # as `contracts.state.run_rows` reads a run
        return float(quality >= found.goal.accept_at - 1e-12)
    return quality


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)
