"""`describe`: what the belief holds, and what the log says so far."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.default(run)
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: everything in the log)")
    parser.add_argument("--for", dest="reader", choices=("proposer",),
                        help="who reads it: a short text for a proposer of candidates, about one experiment (default: "
                             "the only one there is)")


def run(args: Any, app: Any) -> int:
    """Print the report, as text or as JSON. Both are made from the same answer, whoever reads it."""
    from ...contracts import pipeline, render
    from ...describe.text import more, proposer
    from ..common import emit, experiment_of

    one = args.experiment is not None or args.reader is not None
    report = pipeline.describe_answer(app, experiment_of(args, app) if one else None)
    return emit(args, report, proposer(report) if args.reader is not None else render(report) + more(report))
