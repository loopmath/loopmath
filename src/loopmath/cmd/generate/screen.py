"""`generate screen`: candidates that each have about half of the edits on."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import flow_option, options

    parser = group.command("screen", run, "candidates that each have about half of the edits on, to see in few "
                           "candidates what each edit does")
    options(parser)
    flow_option(parser)
    parser.add_argument("--seed", type=int, metavar="N", help="picks the design (default: the experiment's seed)")


def run(args: Any, app: Any) -> int:
    """Print the candidates of the design that are not there yet."""
    from ...generate import Screen
    from . import flow, give

    return give(args, app, "screen", Screen(), {**flow(args), **({} if args.seed is None else {"seed": args.seed})})
