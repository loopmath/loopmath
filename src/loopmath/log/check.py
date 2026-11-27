"""What `record check` says of a log: what reading it found, what waits and for what, and what does not agree from one
line to another. It changes nothing."""

from __future__ import annotations

from typing import Any

from ..contracts import lines, readings, state, warnings
from ..contracts.lines import Attached, Line, Linked, line_id
from ..harness_runs.check import check_log
from ..ocp import finite

warnings.register("rows_disagree", "{text}", "Correct what is wrong under a new id; a line that is there is never changed.")
warnings.register("score_off_scale", "score {id!r} of run {run} by judge {judge} is not used: {why}",
                  "Score the run again, on the scale and in the direction the experiment states.")

Counted = list[tuple[str, state.Run, state.Counted]]  # each run of an experiment, its experiment and how it counts


def check(log: Any) -> dict[str, Any]:
    """The check of a log, as data. `problems` are warnings, and none of them means that all is well."""
    held = log.snapshot()
    linked = lines.resolve(held.lines, log.attached)
    counted = _counted(linked)
    problems = warnings.unique([*held.problems, *linked.warnings(), *_rows(held.of(["run"]), linked, counted),
                                *_not_listed(counted), *_off_scale(linked, log.attached)])
    return {"schema": "loopmath.record_check/1", "ok": not problems, "stamp": held.stamp, "files": held.files,
            "lines": {kind: len(held.of([kind])) for kind in lines.KINDS}, "waiting_for_a_file": len(held.held),
            "waiting": len(linked.waiting), "duplicates": held.duplicates, "unknown_members": held.unknown,
            "problems": problems}


def _rows(rows: list[Line], linked: Linked, counted: Counted) -> list[dict[str, Any]]:
    """The five checks of `rows check`. A failed run that was replaced is no second run of its key. Nor is a good run
    that the contract keeps as an extra run of its key, as when two machines took the same key, nor a run that the
    contract keeps as failed, as when one of those two machines failed: a failed run gave no result. Both are left out
    where the runs of one candidate on one pair are counted, and held against the others in every other check, the one
    of a pair on two tasks too."""
    no_second = {run.id for _, run, how in counted if state.EXTRA in how.counts or state.FAILED in how.counts}
    kept = [row for row in rows if line_id(row) not in linked.replaced and ("run", line_id(row)) not in linked.refused]
    places = [line_id(row) for row in kept]  # it names a row by its id
    # The check of a pair on two tasks reads every row, and only it reads the task. The rest read the rows with no task,
    # and with no pair for an extra or a failed run, as a pair holds one result of each candidate and neither is one.
    on_tasks = check_log([{"id": str(n), **{k: row.get(k) for k in ("experiment", "pair", "task_id")}}
                          for n, row in enumerate(kept)], places)
    rest = check_log([{**row, "id": line_id(row), "task_id": None,
                       **({"pair": None} if line_id(row) in no_second else {})} for row in kept], places)
    return [warnings.make("rows_disagree", text=text) for text in [*rest["problems"], *on_tasks["problems"]]]


def _not_listed(counted: Counted) -> list[dict[str, Any]]:
    """The runs of a candidate or on a task that their experiment does not list."""
    out = []
    for ident, run, how in counted:
        if state.UNDECLARED in how.counts:
            out.append(warnings.make("candidate_not_listed", run=run.id, candidate=run.arm, experiment=ident))
        if state.UNKNOWN_TASK in how.counts:
            out.append(warnings.make("task_not_listed", run=run.id, task=run.task, experiment=ident))
    return out


def _counted(linked: Linked) -> Counted:
    """Each run of an experiment, with its experiment and how it counts (`state.classify`)."""
    out = []
    for ident, experiment in linked.experiments.items():
        runs = [state.fact(row, line_id(row) not in linked.not_failed) for row in linked.runs.values()
                if row.get("experiment") == ident]
        takes = state.takes_of([d for d in linked.decisions if d.get("experiment") == ident])
        counted = state.classify(runs, experiment, takes)
        out += [(ident, run, counted[run.id]) for run in runs]
    return out


def _off_scale(linked: Linked, attached: Attached) -> list[dict[str, Any]]:
    """The scores whose scale or direction is not the experiment's, and those that the selector leaves out since they are
    outside its range. Pass or fail is a score when a judge of the experiment says it."""
    out = []
    for run, row in linked.runs.items():
        experiment = linked.experiments.get(row.get("experiment") or "")
        if experiment is None:
            continue
        found = [*readings.from_document(row, _document(row, attached), experiment),
                 *readings.of_run(row, experiment, linked.scores.get(run, ()))]
        told = row.get("outcome")
        judge = told.get("by") or readings.OUTCOME if isinstance(told, dict) and "accepted" in told else None
        if judge is not None and judge not in [j.id for j in experiment.judges]:
            found = [r for r in found if r["id"] != lines.outcome_id(run, judge, experiment.goal.score)]
        found = list({r["id"]: r for r in found}.values())
        skipped = {s["id"]: s["why"] for s in readings.select(found, experiment)[1]}
        for reading in found:
            scoring = None if reading.get("study") else experiment.scoring_of(reading["name"])
            why = readings.scale_differs(reading, scoring) if scoring is not None else None
            if why is None and skipped.get(reading["id"]) == readings.OUTSIDE:
                why = readings.OUTSIDE
            if why is not None:
                out.append(warnings.make("score_off_scale", id=reading["id"], run=run, judge=reading["judge"], why=why))
    return out


def _document(row: Line, attached: Attached) -> Any:
    """The document that a run's line names. `lines.read` has found it good."""
    for sha in lines.named_files(row):
        data = attached(sha)
        return finite.loads(data.decode("utf-8")) if data is not None else None
    return None
