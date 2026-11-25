"""`experiment add`: a candidate joins an experiment."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("add", run, "let a candidate join an experiment")
    parser.add_argument("--file", required=True, metavar="FILE", help="the candidate, as the input lists one: a JSON "
                        "object with name, parts and cost_hint_usd; or - for standard input")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")


def run(args: Any, app: Any) -> int:
    """Write the line of a candidate that joins. The same name with the same parts is there already."""
    from ...contracts.experiment import BadInput
    from ...experiment import add, define, show
    from ...output import EXIT_LOCKED, EXIT_USER
    from ..common import Stop, emit, experiment_of, now, read_json

    given = read_json(args.file)
    ident = experiment_of(args, app)
    try:
        line, known = add.put(app.log, ident, given, now())
    except define.Taken as exc:
        raise Stop(str(exc), EXIT_USER, "a candidate keeps its parts; give the new one a name of its own") from None
    except define.LogMoved as exc:
        raise Stop(str(exc), EXIT_LOCKED, "try again") from None
    except (BadInput, define.NotWritten) as exc:
        raise Stop(str(exc), EXIT_USER) from None
    name, notes = given["name"], []
    if known is not None and given.get("cost_hint_usd") not in (None, known.cost_hint_usd):
        notes.append("its cost hint is not changed")
    what = f"{name} is in {ident} already, with these parts" if line is None else f"{name} joined {ident}"
    return emit(args, {"schema": "loopmath.experiment_add/1", "experiment": ident, "candidate": name,
                       "line": None if line is None else line["id"], "written": line is not None, "notes": notes},
                f"{'; '.join([what, *notes])}; ask what to run with: {show.ask_next(ident)}")
