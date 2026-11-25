"""A candidate that joins an experiment, on its way into the log."""

from __future__ import annotations

import copy
from typing import Any

from ..contracts import LOG_SCHEMA
from ..contracts.experiment import BadInput, Candidate, Experiment
from ..contracts.lines import Line, candidate_problems, new_id, resolve
from ..contracts.pipeline import TRIES
from ..contracts.values import same_json
from .define import LogMoved, NotWritten, Taken, unprintable, what_differs
from .parts import resolved

MEMBERS = ("name", "parts", "cost_hint_usd")


def joining(found: Experiment, given: Any) -> Candidate | None:
    """The candidate of the experiment that a given one is already: the same name with the same parts, where a part that
    is not mentioned has the base's value. None when the name is new. Raises BadInput for what is no candidate, and
    Taken for a name with other parts."""
    name = given.get("name") if isinstance(given, dict) else None
    known = found.candidate(name) if isinstance(name, str) else None
    stated = given
    if known is not None and known.base and given.get("base") is True:  # what the input says of the base
        stated = {member: value for member, value in given.items() if member != "base"}
    problems = unprintable(given, "candidate") or candidate_problems(stated)
    if problems:
        raise BadInput(problems)
    if known is None:
        return None
    parts, base = given.get("parts") or {}, None if found.base is None else found.candidate(found.base)
    before, now = resolved(known.parts, base), resolved(parts, base)
    if not same_json(before, now):
        differing = (before, now) if before and now else (known.parts, parts)
        raise Taken(f"candidate {known.name!r} is in experiment {found.id!r} already, with other parts: "
                    + what_differs(*differing, "parts"))
    return known


def put(log: Any, ident: str, given: Any, at: str) -> tuple[Line | None, Candidate | None]:
    """Write the line of a candidate that joins. Gives the line that was written, or the candidate that is there
    already. Nothing is written to a log that moved since the name was checked: it is read and checked again. Raises
    what `joining` does, NotWritten and LogMoved."""
    for _ in range(TRIES):
        seen = log.snapshot()
        found = resolve(seen.lines, log.attached).experiments.get(ident)
        if found is None:
            raise NotWritten(f"the log has no experiment {ident!r} that can be read")
        known = joining(found, given)
        if known is not None:
            return None, known
        line: Line = {"schema": LOG_SCHEMA, "kind": "experiment", "event": "candidate", "experiment": ident,
                      "candidate": copy.deepcopy({m: given[m] for m in MEMBERS if given.get(m) is not None}), "at": at}
        line["id"] = new_id("e_", line)
        report = log.append([line], expect=seen.stamp)
        if report.moved:
            continue
        if not report.ok:
            raise NotWritten("; ".join(item.reason or "" for item in report.items))
        return line, None
    raise LogMoved
