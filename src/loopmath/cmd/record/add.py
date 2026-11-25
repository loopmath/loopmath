"""`record add`: append lines to the log."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("add", run, "append lines to the log: rows, scores, decisions, experiment lines")
    parser.add_argument("file", nargs="?", default="-", metavar="FILE", help="JSON lines, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Append the lines of a file. Exit 1 when a line was refused; the others are taken."""
    from ..common import Stop, append, read_bytes

    lines = given(read_bytes(args.file))
    try:
        return append(args, app, lines)
    except BrokenPipeError:  # nobody reads what is printed; the lines are written
        raise
    except OSError as exc:
        raise Stop(f"the log cannot be written: {exc}") from None


def given(data: bytes) -> list[Any]:
    """The JSON lines of a file, read by the rules of the log. A line that is not JSON is given as its text, so that it
    is refused by itself."""
    from ...contracts.lines import split
    from ...ocp import finite

    out: list[Any] = []
    for _, text in split(data + b"\n")[0]:  # the last line of a file that is given whole is a line like the others
        try:
            out.append(finite.loads(text))
        except (ValueError, RecursionError):
            out.append(text)
    return out
