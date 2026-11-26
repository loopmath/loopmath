"""`ui belief`: a page of what the belief holds, from the answer of `describe`."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import options

    parser = group.command("belief", run, "a page of what the belief holds: each candidate's quality and cost with "
                                          "their ranges, by task and by part, from the answer of describe")
    options(parser, "the experiment (default: everything in the log)")


def run(args: Any, app: Any) -> int:
    """Write the page."""
    from ...ui import pages
    from ..common import experiment_of
    from . import show

    data = pages.belief(app, experiment_of(args, app) if args.experiment is not None else None)
    return show(args, app, "belief", data, pages.render("belief", data))
