"""`ui experiment`: a page of one experiment: its frame, what was spent and decided, and what is left."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import options

    parser = group.command("experiment", run, "a page of one experiment: its candidates, tasks and goal, what was "
                                              "spent and decided, and what is left of the budget")
    options(parser, "the experiment (default: the only one there is)")


def run(args: Any, app: Any) -> int:
    """Write the page."""
    from ...ui import pages
    from ..common import experiment_of
    from . import show

    data = pages.experiment(app, experiment_of(args, app))
    return show(args, app, "experiment", data, pages.render("experiment", data))
