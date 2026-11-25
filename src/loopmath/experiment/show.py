"""An experiment and its counts of runs. The text is made from the payload alone, so the two never say different things.
What the customer wrote is shown as it was written; every count comes from the rules in the contracts."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Iterable, Mapping, Sequence

from ..contracts import answers, goals, warnings
from ..contracts.experiment import Experiment, Scoring
from ..contracts.state import LoopState, Overview
from ..contracts.values import is_number
from ..output import counted

SHOW_SCHEMA = "loopmath.experiment_show/1"
LIST_SCHEMA = "loopmath.experiment_list/1"
SHOWN = 8  # how many tasks or names a line of text holds
CUT = 60  # how much of a value a line of text holds
FIRST = ("made", "scored", "waiting", "handed_out", "own_runs", "priced_runs")  # the counts with words of their own
OTHER = {"not_asked_runs": "not asked for"}
NUMBERS = ("cost_cap_usd", "margin", "accept_at")  # the numbers of a goal
ON_0_TO_1 = "(on 0 to 1)"  # how `goals.describe_goal` ends when a number of the goal is on 0 to 1


# The goal.


class _AsWritten(float):
    """A number that prints as the customer wrote it, whatever the format asks for."""

    written: str

    def __new__(cls, value: Any) -> "_AsWritten":
        made = super().__new__(cls, value)
        made.written = json.dumps(value)
        return made

    def __format__(self, spec: str) -> str:
        return self.written


def goal_text(found: Experiment) -> str:
    """The goal in one sentence, with the numbers as the customer wrote them. What it means is `goals.describe_goal`."""
    goal, scoring = found.goal, found.scoring_of(found.goal.score)
    said = found.input.get("goal") or {}
    missing = [m for m in NUMBERS if getattr(goal, m) is not None and not is_number(said.get(m))]
    if scoring is None or missing:  # not made from an input file: the numbers are those the code reads
        return f"The goal is {goals.describe_goal(found)}."
    written = {m: _AsWritten(said[m]) for m in NUMBERS if getattr(goal, m) is not None}
    lower, name, on = scoring.better == "lower", goal.score, f"(on {_range(scoring)})"
    read = replace(goal, score=f"quality in {name}" if lower else name, **written)
    words = goals.describe_goal(replace(found, goal=read))
    if words.endswith(ON_0_TO_1):
        words = words.removesuffix(ON_0_TO_1) + on
    if "accept_at" in written:
        words += f"; a run is accepted at {name} {written['accept_at']:g} or {'less' if lower else 'more'} {on}"
    return f"The goal is {words}{f'; for {name}, lower is better' if lower else ''}."


def _range(scoring: Scoring) -> str:
    lo, hi = scoring.bounds
    return f"{_value(lo)} to {_value(hi)}"


# One experiment.


def shown(found: Experiment, state: LoopState, report: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """One experiment, as `experiment show` prints it. `report` is what the store reports."""
    said = found.input
    each, over = divmod(found.budget["runs"], len(found.names))
    tasks = said.get("tasks") or {}
    own = [state.runs[r].arm for r in state.filler.values()]
    return {
        "schema": SHOW_SCHEMA, "experiment": found.id, "at": found.at, "digest": found.digest, "as_of": state.as_of,
        "goal": goal_text(found), "sure": goals.line_for(found), "min_runs": found.min_runs,
        "scoring": [{"name": s.name, "scale": s.scale, "range": list(s.bounds), "better": s.better}
                    for s in found.scoring],
        "judges": [{"id": j.id, "by": j.by, "score": j.score} for j in found.judges],
        "tasks": {"ref": tasks.get("ref"), "search": list(found.tasks), "held_back": list(found.held_back),
                  "held_back_use": found.held_back_use},
        "candidates": [{"name": c.name, "base": c.base, "parts": c.parts, "cost_hint_usd": c.cost_hint_usd,
                        "joined": c.joined, "own_runs": own.count(c.name)} for c in found.candidates],
        "budget": dict(said.get("budget") or {}),
        "planned": {"runs": found.budget["runs"], "for_each": each, "over": over},
        "left": goals.left(found, state), "spent": answers.spent_of(state), "runs": _counts(found, state),
        "warnings": warnings.unique([*state.warnings, *_prices_changed(found, state),
                                     *(dict(w) for w in report  # what `next` takes of it
                                       if w.get("experiment") in (None, found.id))]),
        "input": said}


def _prices_changed(found: Experiment, state: LoopState) -> list[dict[str, Any]]:
    """What `next` says when dollars worked out from tokens are in other prices than those of the define line."""
    changed = found.prices is not None and found.prices != state.as_of["prices"]
    return [warnings.make("prices_changed")] if changed else []


def _counts(found: Experiment, state: LoopState) -> dict[str, int]:
    """The counts of runs, under the words every answer uses, with how far the runs that fill a block are."""
    rests = answers.rests_on_all(Overview(state.as_of, [found], {found.id: state}))["experiments"][found.id]
    return {"made": state.made(), "scored": sum(r in state.scored for r in state.filler.values()),
            "waiting": len(state.waiting()), "handed_out": len(state.outstanding()), **rests}


def text(held: Mapping[str, Any]) -> str:
    """The text of one experiment."""
    tasks, planned = held["tasks"], held["planned"]
    out = [f"experiment  {held['experiment']}, defined {held['at']}", f"goal        {held['goal']}",
           f"verdict     needs to be {_value(held['sure'])} sure, and {counted(held['min_runs'], 'run')} of its own for "
           "the candidate it names" + (" and for the base" if any(c["base"] for c in held["candidates"]) else "")]
    for s in held["scoring"]:
        out.append(f"score       {s['name']}: {s['scale']}, {_value(s['range'][0])} to {_value(s['range'][1])}, "
                   f"{s['better']} is better")
    out += [f"judge       {j['id']} ({j['by']}) gives {j['score']}" for j in held["judges"]]
    out.append(f"tasks       {len(tasks['search'])}: {_some(tasks['search'])}")
    if tasks["held_back"]:
        use = "the winner is checked on them last" if tasks["held_back_use"] == "last" else "they are not used"
        out.append(f"held back   {len(tasks['held_back'])}: {_some(tasks['held_back'])}; {use}")
    out += [_candidate(c) for c in held["candidates"]]
    out += [f"budget      {_budget(held['budget'])}",
            f"planned     {counted(planned['runs'], 'run')}, {planned['for_each']} for each of "
            f"{counted(len(held['candidates']), 'candidate')}"
            + (f" and {planned['over']} more" if planned["over"] else "")]
    return "\n".join(out + _runs(held) + [f"warning     {w['text']}" for w in held["warnings"]])


def _candidate(held: Mapping[str, Any]) -> str:
    marks = [m for m, yes in (("base", held["base"]), ("joined later", held["joined"])) if yes]
    more = [f"{k}={_value(v)}" for k, v in sorted(held["parts"].items())]
    if held["cost_hint_usd"] is not None:
        more.append(f"a run may cost {_value(held['cost_hint_usd'])} USD")
    return (f"candidate   {held['name']}{' (' + ', '.join(marks) + ')' if marks else ''}"
            + (f": {', '.join(more)}" if more else ""))


def _budget(stated: Mapping[str, Any]) -> str:
    said = [f"{_value(stated[m])} {unit}" for m, unit in (("usd", "USD"), ("runs", "runs"))
            if stated.get(m) is not None]
    if not said:
        return "none is stated"
    return f"{said[0]} or {said[1]}, whichever is reached first" if len(said) > 1 else said[0]


def _runs(held: Mapping[str, Any]) -> list[str]:
    runs, spent, left = held["runs"], held["spent"], held["left"]
    names = ", ".join(f"{c['name']} {c['own_runs']}" for c in held["candidates"])
    out = [f"runs        {runs['made']} made or handed out: {runs['scored']} scored, {runs['waiting']} waiting for a "
           f"score, {runs['handed_out']} not here yet",
           f"  own runs  {names}"]
    other = [f"{n} {OTHER.get(word, word)}" for word, n in runs.items() if n and word not in FIRST]
    if other:
        out.append(f"  also      {', '.join(other)}")
    unknown = f", and {counted(spent['unknown'], 'run')} with unknown dollars" if spent["unknown"] else ""
    usd = "" if left["usd_left"] is None else f", {_usd(left['usd_left'])}"
    return out + [f"spent       {_usd(spent['runs_usd'])} on runs, {_usd(spent['judging_usd'])} on judging{unknown}",
                  f"left        {left['runs_left']} of {counted(left['runs'], 'run')}{usd}"]


def _usd(value: float) -> str:
    return f"{value:,.4g} USD"


def _some(names: Sequence[str]) -> str:
    more = len(names) - SHOWN
    return ", ".join(names[:SHOWN]) + (f" and {more} more" if more > 0 else "")


def _value(value: Any) -> str:
    """A value on one line: plain text as it is, anything else as JSON."""
    plain = isinstance(value, str) and value.isprintable()
    said = value if plain else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return said if len(said) <= CUT else said[:CUT - 3] + "..."


# Every experiment.


def listed(state: Overview, report: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Every experiment, as `experiment list` prints it. `report` is what the store reports."""
    return {"schema": LIST_SCHEMA, "as_of": state.as_of,
            "experiments": [_row(found, state.states[found.id]) for found in state.experiments],
            "warnings": [dict(w) for w in report]}


def _row(found: Experiment, state: LoopState) -> dict[str, Any]:
    runs = _counts(found, state)
    return {"experiment": found.id, "at": found.at, "goal": goal_text(found), "base": found.base,
            "candidates": list(found.names), "tasks": len(found.tasks), "held_back": len(found.held_back),
            "made": runs["made"], "scored": runs["scored"], "planned": found.budget["runs"]}


def list_text(held: Mapping[str, Any]) -> str:
    """The text of every experiment."""
    out: list[str] = []
    for row in held["experiments"]:
        back = f" and {row['held_back']} held back" if row["held_back"] else ""
        out += [f"{row['experiment']}  {counted(len(row['candidates']), 'candidate')}, "
                f"{counted(row['tasks'], 'task')}{back}, {row['made']} of {counted(row['planned'], 'run')} made, "
                f"{row['scored']} scored", f"  {row['goal']}"]
    if not out:
        out.append("the log has no experiment; define one with: experiment define --file FILE")
    return "\n".join(out + [f"warning     {w['text']}" for w in held["warnings"]])
