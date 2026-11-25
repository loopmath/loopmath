"""`self status`: what the root folder, the log and the store hold."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    group.command("status", run, "what the root folder, the log and the store hold, and whether a newer loopmath is out")


def run(args: Any, app: Any) -> int:
    """Print the state. Nothing is written to the log."""
    from ...contracts import pipeline
    from ...ingest.base import use_home
    from ...selfcmd import doctor, status
    from ...update import status_object
    from ..common import emit

    use_home(app.home)
    pipeline.refresh(app)
    found = status.report(app.home, app.folders(), app.log, app.store, app.prices, status_object(then=doctor.INSTALL))
    return emit(args, found, status.text(found))
