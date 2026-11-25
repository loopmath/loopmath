"""`prior export`: write the part of our own runs that can be shared."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("export", run, "write your runs as a file to share, with no text, names or paths in it")
    to = parser.add_mutually_exclusive_group(required=True)
    to.add_argument("--out", metavar="FILE", help="the file to write: plain JSON for .json, else packed with gzip")
    to.add_argument("--preview", action="store_true", help="print what the file would hold, and write nothing")
    parser.add_argument("--since", metavar="TIME", help="only runs from then on: 36h, 90d, 12w or a date")


def run(args: Any, app: Any) -> int:
    """Reduce the runs of the log to what can be shared, and write or print that."""
    import datetime as dt
    from pathlib import Path

    from ...contracts import pipeline
    from ...output import EXIT_NOT_FOUND, EXIT_USER, counted
    from ...prior import shared
    from ...share import export
    from ...store.ids import parse_since
    from ..common import Stop, emit

    if app.home is None or not app.home.is_dir():  # a mistyped folder must not become a new one with a salt of its own
        raise Stop(f"there is no root folder {app.home or ''}".rstrip(), EXIT_NOT_FOUND,
                   "name it with --home: the names in the file are hashed with a secret that is kept there")
    at = dt.datetime.now().astimezone()
    try:
        since = parse_since(args.since, at)
    except ValueError as exc:
        raise Stop(str(exc), getattr(exc, "exit_code", EXIT_USER)) from None
    pipeline.refresh(app)
    try:
        held, left = shared.share_out(app.store.runs(None), app.home, since, at)
    except ValueError as exc:
        raise Stop(str(exc)) from None
    if args.preview:
        return emit(args, held, export.dumps(held, indent=1))
    out = export.write_share(held, Path(args.out).expanduser())
    runs, source = len(held["runs"]), shared.ORG + held["org_hash"]
    text = [f"{counted(runs, 'run')} written to {out} as {source}"]
    text += [f"left out: {', '.join(f'{n} {why}' for why, n in sorted(left.items()))}"] if left else []
    text += ["It holds task types, workflows, settings, tokens, dollars and outcomes. Repositories, tasks and runs are "
             "hashed, and there are no titles, paths, commands or sessions.",
             f"Look at it before you send it: prior export --preview{' --since ' + args.since if args.since else ''}"]
    return emit(args, {"schema": "loopmath.prior_export/1", "out": str(out), "source": source,
                       "created_at": held["created_at"], "runs": runs, "left_out": left}, "\n".join(text))
