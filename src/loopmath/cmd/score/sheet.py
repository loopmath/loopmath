"""`score sheet`: a blank form of a plan for a person, and reading a filled one back."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .study import STUDY_HELP, fit_of, refusals, study_folder, the_study

BLANK_SCHEMA = "loopmath.score-sheet-blank/1"
READ_SCHEMA = "loopmath.score-sheet-read/1"


def add(group: Any) -> None:
    """Add the command."""
    from ..entry import common

    parser = group.command("sheet", run, "make a blank form for a person, and read a filled one back")
    parser.set_defaults(_verb=None)
    verbs = parser.add_subparsers(dest="verb", metavar="verb")

    def verb(name: str, call: Any, says: str) -> Any:
        made = verbs.add_parser(name, help=says, description=says)
        common(made)
        made.set_defaults(_verb=call, _name=f"score sheet {name}")
        made.add_argument("--study", metavar="STUDY", help=STUDY_HELP)
        return made

    one = verb("blank", blank, "write the blank form of a plan; the form never names the candidate")
    one.add_argument("plan", metavar="PLAN", help="the plan that score labels wrote")
    one.add_argument("--out", metavar="FILE", required=True, help="the form to write, a CSV file")
    one.add_argument("--fit", metavar="FILE", help="the fit of the plan (default: the one score fit made of the study)")
    one = verb("read", read, "take the scores and comparisons of filled forms into the log")
    one.add_argument("forms", nargs="+", metavar="FORM", help="a filled form of scores, one of comparisons, or both")
    one.add_argument("--plan", metavar="PLAN", help="the plan the forms answer: gives each row its assignment")


def run(args: Any, app: Any) -> int:
    """Run the verb."""
    from ..common import Stop

    if args._verb is None:
        raise Stop("score sheet needs a verb: blank, read")
    return args._verb(args, app)


def blank(args: Any, app: Any) -> int:
    """Write the blank form of a plan."""
    from ...score import sheet
    from ..common import emit

    with study_folder(args, app) as (name, _, folder):
        readings, pairs = sheet.blank(args.plan, fit_of(args, app, name, folder), folder)
        written = sheet.write(args.out, readings, pairs)
    payload = {"schema": BLANK_SCHEMA, "study": name, "plan": str(args.plan), "written": written}
    return emit(args, payload, "\n".join(f"wrote {file}" for file in written))


def read(args: Any, app: Any) -> int:
    """Take the rows of filled forms into the log, and say which lines gave none. A form that is read again adds
    nothing."""
    from ...contracts import pipeline
    from ...output import EXIT_OK, EXIT_USER
    from ...score import sheet, study
    from ..common import emit, now

    pipeline.refresh(app)
    with refusals():
        name = the_study(app, args.study)
        found = study.tables(app.store, app.log, name)
        given, not_used = sheet.read(found, [str(Path(f).expanduser()) for f in args.forms], args.plan)
        plan = study.plan(app.store, app.log, name, given, now(), allow_simulated=True)
        report = app.log.append(plan.lines)
    counts = {k: v for k, v in plan.counts.items() if k != "runs"}
    payload = {"schema": READ_SCHEMA, "study": name, "new": counts, "not_used": not_used, "log": report.to_dict()}
    text = [f"study {name}: " + ", ".join(f"{n} new {what}" for what, n in counts.items())]
    text += [f"not used: {entry['kind']} {entry['id']!r} ({entry['source']}): {entry['reason']}" for entry in not_used]
    text += [f"refused  {item.kind or 'line'} {item.id}: {item.reason}" for item in report.items
             if item.status == "refused"]
    emit(args, payload, "\n".join(text))
    return EXIT_OK if report.ok else EXIT_USER
