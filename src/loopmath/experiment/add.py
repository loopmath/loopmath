"""A candidate that joins an experiment, on its way into the log."""

from __future__ import annotations

import copy
from typing import Any

from ..contracts import LOG_SCHEMA
from ..contracts.experiment import BadInput, Candidate, Experiment
from ..contracts.lines import Line, candidate_problems, new_id
from ..contracts.values import same_json
from .define import NotWritten, Taken, unprintable, what_differs

MEMBERS = ("name", "parts", "cost_hint_usd")


def joining(found: Experiment, given: Any) -> Candidate | None:
    """The candidate of the experiment that a given one is already: the same name with the same parts. None when the
    name is new. Raises BadInput for what is no candidate, and Taken for a name with other parts."""
    problems = unprintable(given, "candidate") or candidate_problems(given)
    if problems:
        raise BadInput(problems)
    known, parts = found.candidate(given["name"]), given.get("parts") or {}
    if known is not None and not same_json(known.parts, parts):
        raise Taken(f"candidate {known.name!r} is in experiment {found.id!r} already, with other parts: "
                    + what_differs(known.parts, parts, "parts"))
    return known


def put(log: Any, found: Experiment, given: Any, at: str) -> tuple[Line | None, Candidate | None]:
    """Write the line of a candidate that joins. Gives the line that was written, or the candidate that is there
    already. Raises what `joining` does, and NotWritten."""
    known = joining(found, given)
    if known is not None:
        return None, known
    line: Line = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "experiment": found.id,
                  "candidate": copy.deepcopy({m: given[m] for m in MEMBERS if given.get(m) is not None}), "at": at}
    line["id"] = new_id("e_", line)
    report = log.append([line])
    if not report.ok:  # another candidate of that name came in between
        raise NotWritten("; ".join(item.reason or "" for item in report.items))
    return line, None
