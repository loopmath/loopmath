"""`record add`: append lines to the log."""

from __future__ import annotations

import json
from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("add", run, "append lines to the log: rows, scores, decisions, experiment lines")
    parser.add_argument("file", nargs="?", default="-", metavar="FILE", help="JSON lines, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Append the lines of a file. Exit 1 when a line was refused; the others are taken."""
    from ..common import append, read_lines

    return append(args, app, [_shown(line) for line in read_lines(args.file)])


def _shown(line: Any) -> Any:
    """A line, or its text when its id cannot be printed, since it has half a character in it. No such line is taken, and
    its refusal is printed."""
    from ...contracts.lines import kind_of, line_id

    try:
        str(kind_of(line) and line_id(line)).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(line)
    return line
