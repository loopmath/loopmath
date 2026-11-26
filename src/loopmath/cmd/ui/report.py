"""`ui report`: a page of each decision beside what later runs showed: was loopmath right."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import options

    parser = group.command("report", run, "a page of each decision beside what the runs after it showed, from the "
                                          "answer of describe")
    options(parser, "the experiment (default: every decision in the log)")


def run(args: Any, app: Any) -> int:
    """Write the page."""
    from ...ui import pages
    from ..common import experiment_of
    from . import show

    data = pages.report(app, experiment_of(args, app) if args.experiment is not None else None)
    return show(args, app, "report", data, pages.render("report", data))
