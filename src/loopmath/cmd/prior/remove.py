"""`prior remove`: take a prior out."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("remove", run, "take out a statement or a shared prior")
    parser.add_argument("name", metavar="ID", help="the id of its line, or shared:ORG for all that came from there")


def run(args: Any, app: Any) -> int:
    """Write the line that removes it. The line that stated it stays in the log, and no longer holds."""
    from ...contracts.values import near
    from ...output import EXIT_NOT_FOUND, counted
    from ...prior import shared, source
    from ..common import Stop, emit, now
    from . import put

    at, found = now(), {}

    def make() -> list[dict[str, Any]]:
        found["held"], found["gone"] = shared.named(app.log, args.name)
        return [shared.remove_line(line, at) for line in found["held"]]

    try:
        written = put(app, make)
    except shared.Later as exc:
        raise Stop(str(exc), hint="try again when that time has come") from None
    if not found["held"] and not found["gone"]:
        known = [*source.in_force(app.log)]
        raise Stop(f"there is no prior {args.name!r}{near(args.name, known)}", EXIT_NOT_FOUND,
                   f"the log has {', '.join(known)}" if known else "the log has none")
    ids = [line["target"] for line in written]
    text = f"{', '.join(ids)} removed" if ids else f"removed already: {', '.join(x['id'] for x in found['gone'])}"
    return emit(args, {"schema": "loopmath.prior_remove/1", "removed": ids, "lines": [line["id"] for line in written],
                       "already": [x["id"] for x in found["gone"]]},
                text if len(ids) < 2 else f"{counted(len(ids), 'prior')}: {text}")
