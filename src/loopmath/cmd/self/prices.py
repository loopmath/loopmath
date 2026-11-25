"""`self prices`: check the price table."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("prices", run, "check the price table: what is wrong in it, what is old, what is a guess")
    parser.add_argument("--file", metavar="FILE", help="another table (default: the one in use)")


def run(args: Any, app: Any) -> int:
    """Check the table. Exit 1 when it has an error; a warning is no error."""
    from ... import price
    from ...output import EXIT_OK, EXIT_USER
    from ..common import emit

    found = price.validate_prices(args.file or app.prices)
    emit(args, {"schema": "loopmath.prices/1", **found}, "\n".join(price.validation_lines(found)))
    return EXIT_OK if found["ok"] else EXIT_USER
