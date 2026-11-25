"""`experiment show`: one experiment, as it was defined, with its counts of runs."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("show", run, "one experiment: its tasks, candidates, design, goal, budget and runs")
    parser.add_argument("experiment", metavar="ID", help="the experiment")


def run(args: Any, app: Any) -> int:
    """Print one experiment. Nothing is written to the log."""
    from ...contracts.state import loop_state
    from ...experiment import show
    from ..common import emit, experiment_of

    found = app.store.experiment(experiment_of(args, app))
    state = loop_state(app.store, found)
    held = show.shown(found, state, app.designer.design(found, show.observed(state)), app.store.report())
    return emit(args, held, show.text(held))
