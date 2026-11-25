"""`score show`: each run's readings and its quality, and what is known of each judge."""

from __future__ import annotations

from typing import Any, Mapping

SCHEMA = "loopmath.scores/1"
AS_GIVEN = ("id", "judge", "name", "criterion", "value", "sd", "scale", "range", "better", "at")
MADE_BY = ("scorer", "designer")  # what a report is made with: the numbers are the first's, and both give warnings
TRIES = 3  # how often a report is made again when another call refreshed the store in between


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("show", run, "show each run's readings and quality, and each judge's bias and noise")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")


def run(args: Any, app: Any) -> int:
    """Print what the scorer made of the readings. Nothing is written to the log."""
    from ..common import emit, experiment_of

    shown = report_of(app, experiment_of(args, app))
    return emit(args, shown, as_text(shown))


def report_of(app: Any, experiment: str) -> dict[str, Any]:
    """The report, from the cache when the state and what it is made with are the same (D9). Another call of the same
    application may refresh the store meanwhile, so a report that is not of the state of its key is made again."""
    from ...contracts import answers, pipeline
    from ...output import EXIT_LOCKED
    from ..common import Stop

    made_by = {name: app.name_of(name) for name in MADE_BY}
    for _ in range(TRIES):
        table = pipeline.refresh(app)
        as_of = app.store.as_of
        key = answers.key("score show", experiment, {}, made_by, as_of)
        held = app.store.cached(key)
        if held is not None and answers.plain_as_of(held["as_of"]) == answers.plain_as_of(as_of):
            return held
        look = pipeline.look_at(app, app.store.experiment(experiment), table)
        if pipeline.is_of(look, app.store, as_of):  # the one check, the same as for `next` and `describe`
            shown = answers.seal(shown_of(look))
            app.store.cache(key, shown)
            return shown
    raise Stop(f"the log moved {TRIES} times while the report was made, so there is none", EXIT_LOCKED, "try again")


def shown_of(look: Any) -> dict[str, Any]:
    """What is shown. A run on a held back task has no numbers, as in `describe`."""
    found, state, scores = look.experiment, look.state, look.scores
    why = {(s["run"], s["id"]): s["why"] for s in scores.skipped}
    return {"schema": SCHEMA, "experiment": found.id, "score": found.goal.score,
            "as_of": dict(state.as_of), "runs": [_run(look, ident, why) for ident in sorted(state.runs)],
            "judges": _judges(look), "skipped": [dict(s) for s in scores.skipped],
            "warnings": [dict(w) for w in state.warnings]}


def _judges(look: Any) -> list[dict[str, Any]]:
    """A row for each judge, or for each version of a rubric that a judge read under. A noise that the readings cannot
    tell is not shown, and `noise_why` says why."""
    from ...score import NOISE_UNKNOWN, told_apart

    told = told_apart(u for u in look.state.used if u["run"] in look.scores.quality)
    out = []
    for judge in sorted(look.experiment.judges, key=lambda j: j.id):
        held = look.scores.judges.get(judge.id) or {"bias": None, "noise": None, "readings": 0}
        for row in held.get("rubrics") or [held]:
            unknown = row["noise"] is not None and not told
            out.append({"id": judge.id, "by": judge.by, "rubric": row.get("rubric"), "bias": row["bias"],
                        "noise": None if unknown else row["noise"], "readings": row["readings"],
                        "noise_why": NOISE_UNKNOWN if unknown else None})
    return out


def _run(look: Any, ident: str, why: Mapping[tuple[str, str], str]) -> dict[str, Any]:
    from ...contracts.readings import reading_order
    from ...contracts.state import readings_of

    fact, counted = look.state.runs[ident], look.state.counted[ident]
    masked = fact.task in look.experiment.held_back
    quality, sd = look.scores.quality.get(ident, (None, None))
    readings = []
    for reading in sorted(readings_of(look.state.documents[ident], look.experiment), key=reading_order):
        reason = why.get((ident, reading["id"]))
        if reason is None and not counted.used:
            reason = f"the run is not used: {counted.counts[0]}"
        given = {m: reading.get(m) for m in AS_GIVEN}
        if masked:
            given.update(value=None, sd=None)
        readings.append({**given, "used": reason is None, "why": reason})
    return {"id": ident, "arm": fact.arm, "task": fact.task, "block": counted.block, "used": counted.used,
            "counts": list(counted.counts), "held_back": masked, "quality": None if masked else quality,
            "sd": None if masked else sd, "cut": None if masked else ident in look.scores.cut, "readings": readings}


def as_text(shown: Mapping[str, Any]) -> str:
    """The text, made from what is shown alone."""
    out = [f"experiment  {shown['experiment']}",
           f"score       {shown['score']}; a quality is on 0 to 1, higher is better, and a reading is as it was given"]
    for run in shown["runs"]:
        out.append(f"run         {run['id']}  {run['arm']} on {run['task']}: {_quality(run)}")
        for reading in run["readings"]:
            out.append(f"  {reading['id']}  {reading['judge']}{_criterion(reading)}: {_value(run, reading)}"
                       + ("" if reading["used"] else f" (not used: {reading['why']})"))
    for judge in shown["judges"]:
        rubric = "" if judge["rubric"] is None else f", rubric {judge['rubric']}"
        out.append(f"judge       {judge['id']} ({judge['by']}){rubric}: bias {_num(judge['bias'])}, "
                   f"noise {_num(judge['noise'])}, {judge['readings']} readings"
                   + ("" if judge["noise_why"] is None else f"; on the noise, {judge['noise_why']}"))
    out += [f"warning     {w['text']}" for w in shown["warnings"]]
    stamp = shown["as_of"]
    out.append(f"as of       log {stamp['log'][:19]}, prices {stamp['prices'][:12]}, loopmath {stamp['software']}")
    return "\n".join(out) + "\n"


def _quality(run: Mapping[str, Any]) -> str:
    if run["held_back"]:
        return "held back, no numbers"
    if run["quality"] is None:
        return "no quality" + ("" if run["used"] else f", not used: {run['counts'][0]}")
    return f"quality {_num(run['quality'])}, sd {_num(run['sd'])}" + (", cut to the range" if run["cut"] else "")


def _criterion(reading: Mapping[str, Any]) -> str:
    return "" if reading["criterion"] is None else f", {reading['criterion']}"


def _value(run: Mapping[str, Any], reading: Mapping[str, Any]) -> str:
    if run["held_back"]:
        return "held back"
    if reading["value"] is None:
        return "no score"
    return str(reading["value"]) + ("" if reading["sd"] is None else f", sd {reading['sd']}")


def _num(value: Any) -> str:
    return "unknown" if value is None else f"{value:.3g}"
