"""`experiment define`: start an experiment from an input file."""

from __future__ import annotations

import shlex
from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("define", run, "start an experiment from an input file")
    parser.add_argument("--file", required=True, metavar="FILE", help="the input file, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Check the input, attach the flow document and write the define line."""
    from ...contracts import prices
    from ...contracts.experiment import BadInput
    from ...experiment import define
    from ...output import EXIT_USER
    from ..common import Stop, emit, now, read_json

    given = read_json(args.file)
    try:
        line, data = define.define_line(given, at=now(), prices=prices.load(app.prices))
        line, written = define.put(app.log, line, data)
    except BadInput as exc:
        raise Stop("; ".join(exc.problems), EXIT_USER) from None
    except define.Taken as exc:
        raise Stop(str(exc), EXIT_USER, "give the new input an id of its own") from None
    except define.Pending as exc:
        files = " and ".join(f"docs/{sha}.json" for sha in exc.waits)
        raise Stop(str(exc), EXIT_USER, f"copy {files} from the log it was defined in, then define it again; or give "
                   "the new input an id of its own") from None
    except define.NotWritten as exc:
        raise Stop(str(exc), EXIT_USER) from None
    what = "defined" if written else "defined already"
    ident = shlex.quote(line["experiment"])
    named = f"--experiment={ident}" if line["experiment"].startswith("-") else f"--experiment {ident}"
    return emit(args, {"schema": "loopmath.define/1", "experiment": line["experiment"], "line": line["id"],
                       "document": line["document"]["sha256"], "written": written},
                f"{line['experiment']} is {what}; ask what to run with: next {named}")
