"""`describe`: what the belief holds, and what the log says so far."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.default(run)
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: everything in the log)")


def run(args: Any, app: Any) -> int:
    """Print the report, as text or as JSON. Both are made from the same answer."""
    from ...contracts import pipeline, render
    from ..common import emit, experiment_of

    ident = experiment_of(args, app) if args.experiment is not None else None
    report = pipeline.describe_answer(app, ident)
    return emit(args, report, render(report))
