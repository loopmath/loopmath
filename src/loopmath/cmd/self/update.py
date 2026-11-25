"""`self update`: whether a newer loopmath is out, and the commands that upgrade. It never upgrades."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("update", run, "say whether a newer loopmath is out and how to upgrade; it never upgrades")
    parser.add_argument("--refresh", action="store_true", help="ask pypi.org again, whatever was heard before")


def run(args: Any, app: Any) -> int:
    """Ask, and say what was heard."""
    from ... import update
    from ...ingest.base import use_home
    from ...selfcmd import doctor

    use_home(app.home)
    return update.command(args, name="loopmath self update", then=doctor.INSTALL)
