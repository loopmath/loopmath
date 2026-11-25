"""`generate edits`: the base with one edit, for each edit of a list."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import flow_option, options

    parser = group.command("edits", run, "the base with one edit, for each edit of a list")
    options(parser)
    flow_option(parser)


def run(args: Any, app: Any) -> int:
    """Print the base with each edit that is not there yet."""
    from ...generate import Edits
    from . import flow, give

    return give(args, app, "edits", Edits(), flow(args))
