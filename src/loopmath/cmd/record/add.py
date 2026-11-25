"""`record add`: append lines to the log."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("add", run, "append lines to the log: rows, scores, decisions, experiment lines")
    parser.add_argument("file", nargs="?", default="-", metavar="FILE", help="JSON lines, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Append the lines of a file. Exit 1 when a line was refused; the others are taken."""
    from ..common import append, read_lines

    return append(args, app, read_lines(args.file))  # a line whose id cannot be printed is refused there, as its text
