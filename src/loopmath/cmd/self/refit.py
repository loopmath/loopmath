"""`self refit`: make the belief of every experiment again from the log."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("refit", run, "make the belief of each experiment again from the log, and show it")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: every one)")
    parser.add_argument("--full", action="store_true", help="with the full fit, which is slower; next and describe use "
                                                            "the quick one")


def run(args: Any, app: Any) -> int:
    """Fit, and say what was fitted. Nothing is written to the log."""
    from ...contracts import pipeline
    from ...selfcmd import refit
    from ..common import emit, experiment_of

    if args.experiment is not None:
        chosen = [experiment_of(args, app)]
    else:
        pipeline.refresh(app)
        chosen = [e.id for e in app.store.experiments()]
    found = {"schema": refit.PAYLOAD, "full": args.full,
             "experiments": [refit.fitted(pipeline.look(app, ident), args.full) for ident in chosen]}
    return emit(args, found, refit.text(found))
