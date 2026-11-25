"""`experiment define`: start an experiment from an input file."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("define", run, "start an experiment from an input file")
    parser.add_argument("--file", required=True, metavar="FILE", help="the input file, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Check the input, attach the flow document and write the define line."""
    from ...contracts import prices
    from ...contracts.experiment import BadInput, define_line
    from ...output import EXIT_USER
    from ..common import Stop, emit, now, read_json

    given = read_json(args.file)
    try:
        line, data = define_line(given, at=now(), prices=prices.load(app.prices))
    except BadInput as exc:
        raise Stop("; ".join(exc.problems), EXIT_USER) from None
    held = [x for x in app.log.read(["experiment"]) if x["event"] == "define" and x["experiment"] == given["id"]]
    if any(x["id"] != line["id"] for x in held):
        raise Stop(f"experiment {given['id']!r} is defined already, with another input", EXIT_USER,
                   "give the new input an id of its own")
    if not held:
        app.log.attach(data)
        report = app.log.append([line])
        if not report.ok:
            raise Stop("; ".join(i.reason or "" for i in report.items), EXIT_USER)
    what = "defined already" if held else "defined"
    return emit(args, {"schema": "loopmath.define/1", "experiment": given["id"], "line": line["id"],
                       "document": line["document"]["sha256"], "written": not held},
                f"{given['id']} is {what}; ask what to run with: next --experiment {given['id']}")
