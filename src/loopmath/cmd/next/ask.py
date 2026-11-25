"""`next`: what to do next."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.default(run)
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")


def run(args: Any, app: Any) -> int:
    """Print the answer. Nothing is written to the log."""
    from ...contracts import pipeline, render
    from ..common import emit, experiment_of

    answer = pipeline.next_answer(app, experiment_of(args, app))
    return emit(args, answer, render(answer))
