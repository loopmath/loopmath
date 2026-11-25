"""What `record check` says of a log: what reading it found, what waits and for what, and what does not agree from one
line to another. It changes nothing."""

from __future__ import annotations

from typing import Any

from ..contracts import lines, readings, state, warnings
from ..contracts.lines import Line, Linked, line_id
from ..harness_runs.check import check_log

warnings.register("rows_disagree", "{text}", "Correct what is wrong under a new id; a line that is there is never changed.")
warnings.register("score_off_scale", "score {id!r} of run {run} by judge {judge} is not used: {why}",
                  "Score the run again, on the scale and in the direction the experiment states.")


def check(log: Any) -> dict[str, Any]:
    """The check of a log, as data. `problems` are warnings, and none of them means that all is well."""
    held = log.snapshot()
    linked = lines.resolve(held.lines, log.attached)
    problems = warnings.unique([*held.problems, *linked.warnings(), *_rows(held.of(["run"]), linked),
                                *_not_listed(linked), *_off_scale(linked)])
    return {"schema": "loopmath.record_check/1", "ok": not problems, "stamp": held.stamp, "files": held.files,
            "lines": {kind: len(held.of([kind])) for kind in lines.KINDS}, "waiting_for_a_file": len(held.held),
            "waiting": len(linked.waiting), "duplicates": held.duplicates, "unknown_members": held.unknown,
            "problems": problems}


def _rows(rows: list[Line], linked: Linked) -> list[dict[str, Any]]:
    """The five checks of `rows check`. A failed run that was replaced is no second run of its key."""
    kept = [row for row in rows if line_id(row) not in linked.replaced and ("run", line_id(row)) not in linked.refused]
    found = check_log(kept, [line_id(row) for row in kept])  # it names a row by its id
    return [warnings.make("rows_disagree", text=text) for text in found["problems"]]


def _not_listed(linked: Linked) -> list[dict[str, Any]]:
    """The runs of a candidate or on a task that their experiment does not list."""
    out = []
    for ident, experiment in linked.experiments.items():
        runs = [state.fact(row, line_id(row) not in linked.not_failed) for row in linked.runs.values()
                if row.get("experiment") == ident]
        takes = state.takes_of([d for d in linked.decisions if d.get("experiment") == ident])
        counted = state.classify(runs, experiment, takes)
        for run in runs:
            if state.UNDECLARED in counted[run.id].counts:
                out.append(warnings.make("candidate_not_listed", run=run.id, candidate=run.arm, experiment=ident))
            if state.UNKNOWN_TASK in counted[run.id].counts:
                out.append(warnings.make("task_not_listed", run=run.id, task=run.task, experiment=ident))
    return out


def _off_scale(linked: Linked) -> list[dict[str, Any]]:
    """The scores whose scale or direction is not the experiment's. A row's `accepted` has a scale of its own."""
    out = []
    for run, row in linked.runs.items():
        experiment = linked.experiments.get(row.get("experiment") or "")
        if experiment is None:
            continue
        if isinstance(row.get("outcome"), dict):
            row = {**row, "outcome": {k: v for k, v in row["outcome"].items() if k != "accepted"}}
        for reading in readings.of_run(row, experiment, linked.scores.get(run, ())):
            scoring = None if reading.get("study") else experiment.scoring_of(reading["name"])
            why = readings.scale_differs(reading, scoring) if scoring is not None else None
            if why is not None:
                out.append(warnings.make("score_off_scale", id=reading["id"], run=run, judge=reading["judge"], why=why))
    return out
