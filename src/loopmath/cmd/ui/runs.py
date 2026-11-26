"""`ui runs`: a page of the runs in the log, as the store holds them."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import options

    parser = group.command("runs", run, "a page of the runs in the log: candidate, task, dollars, how each run "
                                        "counts, and its readings")
    options(parser, "only the runs of this experiment (default: every run in the log)")


def run(args: Any, app: Any) -> int:
    """Write the page."""
    from ...ui import pages
    from ..common import experiment_of
    from . import show

    data = pages.runs(app, experiment_of(args, app) if args.experiment is not None else None)
    return show(args, app, "runs", data, pages.render("runs", data))
