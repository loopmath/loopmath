"""`self import`: the data of loopmath 0.4, into the log."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("import", run, "read a root folder of loopmath 0.4 and write what it holds to the log")
    parser.add_argument("--from", dest="old", required=True, metavar="HOME",
                        help="the root folder of 0.4, such as ~/.loopmath; its files are read and never changed")
    parser.add_argument("--flow", action="append", default=[], metavar="DIR",
                        help="a flow folder whose runs are in that home; may be given several times")


def run(args: Any, app: Any) -> int:
    """Import, and say what was not imported and why."""
    from pathlib import Path

    from ...contracts import prices
    from ...output import EXIT_NOT_FOUND, EXIT_OK, EXIT_USER
    from ...selfcmd import importer, old_home
    from ..common import Stop, emit

    path = Path(args.old).expanduser()
    here = app.home is not None and path.exists() and path.resolve() == Path(app.home).resolve()
    try:
        flows = importer.load_flows(Path(p).expanduser() for p in args.flow)
        old = old_home.read(path, here=here)
    except importer.BadFlow as exc:
        raise Stop(str(exc), EXIT_USER) from None
    except old_home.NotAHome as exc:
        raise Stop(str(exc), EXIT_NOT_FOUND, "give the root folder of loopmath 0.4 with --from") from None
    for folder in app.folders()[:1]:  # the one that is written to
        if old_home.holds(path, folder):
            raise Stop(f"the log folder {folder} lies in {path}, where nothing is changed; use {path / 'log'}, or a "
                       "folder outside it, with --log", EXIT_USER)
    done = importer.write(app.log, old, flows, prices.load(app.prices), app.scorer)
    emit(args, done, importer.text(done))
    return EXIT_OK
