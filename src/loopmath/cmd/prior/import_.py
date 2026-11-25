"""`prior import`: use the runs that another organization shared."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("import", run, "use a file of runs that another organization shared")
    parser.add_argument("file", metavar="FILE", help="the shared file, or - for standard input")


def run(args: Any, app: Any) -> int:
    """Check the file, attach it and write the line that imports it, unless it is active already."""
    from ...contracts import pipeline
    from ...output import counted
    from ...prior import shared
    from ..common import Stop, emit, now, read_bytes
    from . import put

    data = read_bytes(args.file)
    try:
        held = shared.read(data)
    except shared.BadShare as exc:
        raise Stop(f"{args.file} is no shared prior: {exc}", hint="nothing was imported") from None
    pipeline.refresh(app)  # a log that cannot be read is told before a file is attached
    if shared.ours(held, app.store.runs(None), app.home):
        raise Stop(f"{args.file} holds the runs of this root folder, which are in the log already",
                   hint="nothing was imported, so no run counts twice")
    sha, at, made = app.log.attach(data), now(), {}

    def make() -> list[dict[str, Any]]:
        made["line"], new = shared.import_line(app.log, sha, at)
        return [made["line"]] if new else []

    written, line = bool(put(app, make)), made["line"]
    source, runs = shared.ORG + held["org_hash"], len(held["runs"])
    text = (f"{counted(runs, 'run')} of {source} {'imported' if written else 'imported already'} by {line['id']}; "
            f"take them out with: prior remove {line['id']}")
    return emit(args, {"schema": "loopmath.prior_import/1", "line": line["id"], "written": written, "source": source,
                       "sha256": sha, "created_at": held["created_at"], "runs": runs}, text)
