"""`generate grid`: every mix of the listed values of parts."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    from . import options

    options(group.command("grid", run, "every mix of the listed values of parts, such as models by efforts"))


def run(args: Any, app: Any) -> int:
    """Print the mixes that are not there yet."""
    from ...generate import Grid
    from . import give

    return give(args, app, "grid", Grid(), {})
