"""`self doctor`: what loopmath can see on this machine."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    group.command("doctor", run, "check the agents' logs, the log, the store, the prices and the skill on this machine")


def run(args: Any, app: Any) -> int:
    """Check, and say what was found. Exit 1 when a check failed; a warning is no failure."""
    import sys

    from ... import __version__
    from ...ingest.base import use_home
    from ...output import EXIT_OK, EXIT_USER
    from ...selfcmd import doctor
    from ..common import Stop, emit

    if app.home is None:
        raise Stop("name the root folder with --home")
    use_home(app.home)
    found = doctor.report(app.home, app.log, app.store, app.prices,
                          progress=lambda line: print(line, file=sys.stderr, flush=True))
    emit(args, {"schema": "loopmath.doctor/1", "version": __version__, **found}, doctor.text(found, __version__))
    return EXIT_OK if found["ok"] else EXIT_USER
