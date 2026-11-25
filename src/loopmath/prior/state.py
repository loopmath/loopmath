"""One statement of what is known beforehand: checked in the customer's units, and written in the units of a line."""

from __future__ import annotations

import math
from typing import Any, Mapping

from ..contracts import LOG_SCHEMA, readings
from ..contracts.experiment import Experiment
from ..contracts.lines import Line, new_id, statement_problems
from ..contracts.values import MAX_AMOUNT, is_amount, is_number, near

ABOUT = ("quality", "cost")
SPREAD = 0.25  # the widest spread of a run on 0 to 1. An engine learns a narrower one, and the statement weighs less


class BadStatement(ValueError):
    """A statement that cannot be taken. `problems` names each member."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


def stated(found: Experiment, keys: Mapping[str, str], *, about: str, candidate: str, versus: str | None, value: float,
           sd: float) -> dict[str, Any]:
    """The statement as a line holds it. A quality is given on the score of the goal and held on 0 to 1, higher is
    better; a cost is in dollars of one run. With `versus` the value is a difference: the candidate minus the other.
    `keys` are those of the design. Raises BadStatement."""
    problems = [] if about in ABOUT else [f"about: one of {', '.join(ABOUT)}, got {about!r}"]
    for member, name in (("candidate", candidate), ("versus", versus)):
        if name not in found.names and (member == "candidate" or name is not None):
            problems.append(f"{member}: {name!r} is not a candidate of experiment {found.id!r}"
                            f"{near(str(name), found.names)}")
    if not problems and versus is not None and keys[candidate] == keys[versus]:
        problems.append("versus: the candidate itself" if candidate == versus else
                        f"versus: {versus!r} has the parts of {candidate!r}, so the two are one candidate")
    if not is_number(value):
        problems.append("value: a number is required")
    if not is_amount(sd) or sd == 0:
        problems.append("sd: a number above 0 is required")
    if problems:
        raise BadStatement(problems)
    out = {"about": about, "candidate": candidate, "versus": versus}
    if about == "cost":
        if versus is None and value < 0 or abs(value) > MAX_AMOUNT:
            raise BadStatement([f"value: the dollars of a run, {'0 or more, ' if versus is None else ''}got {value!r}"])
        return {**out, "value": value, "sd": sd}
    (lo, hi), lower = scale(found)
    ends = (lo, hi) if versus is None else (lo - hi, hi - lo)
    if not ends[0] <= value <= ends[1]:
        what = "the quality" if versus is None else "a difference in quality"
        raise BadStatement([f"value: {what} lies between {ends[0]!r} and {ends[1]!r} here, got {value!r}"])
    out["value"] = unit(found, value) if versus is None else (-value if lower else value) / (hi - lo) + 0.0
    out["sd"] = sd / (hi - lo)
    wrong = statement_problems(out)
    if wrong:
        raise BadStatement([text.removeprefix("statement.") for text in wrong])
    return out


def scale(found: Experiment) -> tuple[tuple[float, float], bool]:
    """The bounds of a quality as the customer writes it, and whether lower is better. Under `cost_per_accepted` it is the
    share of runs that are accepted."""
    if found.goal.kind == "cost_per_accepted":
        return (0, 1), False
    scoring = found.scoring_of(found.goal.score)
    return scoring.bounds, scoring.better == "lower"


def unit(found: Experiment, value: float) -> float:
    """A quality as the customer writes it, on 0 to 1 and higher is better."""
    if found.goal.kind == "cost_per_accepted":
        return float(value)
    return readings.unit(value, found.scoring_of(found.goal.score))


def given(found: Experiment, about: str, value: float, sd: float) -> dict[str, Any]:
    """What was written, for the source of a statement whose numbers were changed into others."""
    (lo, hi), lower = scale(found)
    if about == "cost" or (lo, hi, lower) == (0, 1, False):
        return {}
    return {"given": {"score": found.goal.score, "value": value, "sd": sd, "range": [lo, hi],
                      "better": "lower" if lower else "higher"}}


def worth(statement: Mapping[str, Any]) -> float | None:
    """How many runs a statement about quality weighs at most; of each of the two, when it is about a difference. None
    for one about cost."""
    if statement["about"] != "quality":
        return None
    each = SPREAD ** 0.5 / statement["sd"]
    return round(min(each * each * (1 if statement.get("versus") is None else 2), MAX_AMOUNT), 6)


def weight(statement: Mapping[str, Any]) -> float:
    """How many runs a statement about the quality of one candidate weighs, as it is."""
    each = SPREAD ** 0.5 / statement["sd"]
    return min(each * each, MAX_AMOUNT)


def sd_worth(runs: float) -> float:
    """The sd of a statement that weighs that many runs, and not a rounding more."""
    sd = math.sqrt(SPREAD / runs)
    while SPREAD / (sd * sd) > runs:
        sd = math.nextafter(sd, math.inf)
    return sd


def line_of(found: Experiment, statement: Mapping[str, Any], at: str) -> Line:
    """The line that states it."""
    line = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "prior", "experiment": found.id,
            "statement": dict(statement), "at": at}
    return {**line, "id": new_id("p_", line)}


def says(statement: Mapping[str, Any]) -> tuple[Any, ...]:
    """What a statement says, whatever its source: two that say the same are one statement made twice."""
    return (statement["about"], statement.get("candidate"), statement.get("part"), statement.get("versus"),
            float(statement["value"]), float(statement["sd"]))
