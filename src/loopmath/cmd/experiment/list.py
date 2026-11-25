"""`experiment list`: every experiment in the log."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    group.command("list", run, "every experiment in the log")


def run(args: Any, app: Any) -> int:
    """Print every experiment. Nothing is written to the log."""
    from ...contracts import pipeline
    from ...contracts.state import overview
    from ...experiment import show
    from ..common import emit

    pipeline.refresh(app)
    held = show.listed(overview(app.store), app.store.report())
    return emit(args, held, show.list_text(held))
