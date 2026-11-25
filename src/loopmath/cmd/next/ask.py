"""`next`: what to do next."""

from __future__ import annotations

import argparse
from typing import Any

TAKES = 5  # how often the runs are taken again when the log moved in between
KEEP, UNDECIDED, GO_ON = 10, 11, 12  # exit codes of `next --check`

CODES = """exit codes of next --check:
   0  a candidate is adopted, or is the best (with --candidate: that candidate)
  10  the base is kept (with --candidate: or another candidate is adopted or the best)
  11  the search ended, and nothing is sure enough
  12  there are runs to make or to wait for
   1  the command was wrong
   2  there is no such experiment or candidate
   4  the log or the store kept changing; try again
"""


def add(group: Any) -> None:
    """Add the command."""
    parser = group.default(run)
    parser.epilog, parser.formatter_class = CODES, argparse.RawDescriptionHelpFormatter
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")
    how = parser.add_mutually_exclusive_group()
    how.add_argument("--take", action="store_true", help="take the runs, so that no other runner gets them. Use the ids "
                     "that are printed")
    how.add_argument("--check", action="store_true", help="also say the answer by the exit code, see below")
    parser.add_argument("--by", metavar="NAME", help="with --take: who takes the runs (default: this log's writer)")
    parser.add_argument("--candidate", metavar="NAME", help="with --check: the candidate that is asked about")


def run(args: Any, app: Any) -> int:
    """Print the answer. Nothing is written to the log, except with `--take`."""
    from ...contracts import pipeline, render
    from ...output import EXIT_NOT_FOUND, EXIT_USER
    from ..common import Stop, emit, experiment_of

    if args.by is not None and not args.take:
        raise Stop("--by is for --take", EXIT_USER)
    if args.candidate is not None and not args.check:
        raise Stop("--candidate is for --check", EXIT_USER)
    ident = experiment_of(args, app)
    if args.candidate is not None:
        names = app.store.experiment(ident).names
        if args.candidate not in names:
            raise Stop(f"{args.candidate!r} is not a candidate of experiment {ident!r}", EXIT_NOT_FOUND,
                       f"the candidates are {', '.join(names)}")
    if args.take:
        return _take(args, app, ident)
    answer = pipeline.next_answer(app, ident)
    code = emit(args, answer, render(answer))
    return _code(answer, args.candidate) if args.check else code


def _code(answer: Any, candidate: str | None) -> int:
    from ...output import EXIT_OK

    stop = answer["stop"]
    if answer["action"] != "stop":
        return GO_ON
    if stop["verdict"] == "undecided":
        return UNDECIDED
    named = stop["verdict"] in ("adopt", "best") and candidate in (None, stop["candidate"])
    return EXIT_OK if named else KEEP


def _take(args: Any, app: Any, ident: str) -> int:
    """Take the runs of the answer, or print an answer that has none."""
    from ...contracts import answers, pipeline, render
    from ...output import EXIT_LOCKED, EXIT_USER
    from ..common import Stop, emit, now

    by = args.by if args.by is not None else app.log.writer
    for _ in range(TAKES):
        answer = pipeline.next_answer(app, ident)
        if answer["action"] != "run":
            return emit(args, answer, render(answer))
        try:
            line = answers.take_line(answer, by=by, at=now(), now=answer["as_of"], writer=app.log.writer)
        except ValueError as exc:
            raise Stop(str(exc), EXIT_USER) from None
        report = app.log.append([line], expect=answer["as_of"]["log"])  # only while the log is what the answer read
        if not report.moved:
            break
    else:
        raise Stop(f"the log moved {TAKES} times while the runs were taken, so nothing was taken", EXIT_LOCKED,
                   "try again")
    if not report.ok:
        raise Stop("; ".join(i.reason or "" for i in report.items), EXIT_USER)
    text = f"taken       {line['id']} by {by}\n" + render({**answer, "runs": line["runs"]})
    return emit(args, {"schema": "loopmath.take/1", "experiment": ident, "action": "run", "runs": line["runs"],
                       "line": line}, text)
