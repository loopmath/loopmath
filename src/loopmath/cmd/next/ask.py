"""`next`: what to do next."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.default(run)
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")
    parser.add_argument("--take", action="store_true", help="take the runs, so that no other runner gets them "
                        "(not built yet)")


def run(args: Any, app: Any) -> int:
    """Print the answer. Nothing is written to the log."""
    from ...contracts import pipeline, render
    from ...output import EXIT_NOT_IMPLEMENTED
    from ..common import Stop, emit, experiment_of

    if args.take:
        raise Stop("next --take is not built yet", EXIT_NOT_IMPLEMENTED,
                   "`next` without it hands out the same runs to everyone who asks")
    answer = pipeline.next_answer(app, experiment_of(args, app))
    return emit(args, answer, render(answer))
