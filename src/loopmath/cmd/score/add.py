"""`score add`: append score lines."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("add", run, "append score lines to the log")
    parser.add_argument("file", nargs="?", default="-", metavar="FILE", help="JSON lines, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Append the score lines of a file, and no other kind of line."""
    from ...contracts.lines import kind_of
    from ...output import EXIT_USER
    from ..common import Stop, append, read_lines

    lines = read_lines(args.file)
    other = [x for x in lines if kind_of(x) not in ("score", None)]
    if other:
        raise Stop(f"{len(other)} lines are not score lines, and nothing was written", EXIT_USER,
                   "write them with: record add")
    return append(args, app, lines)
