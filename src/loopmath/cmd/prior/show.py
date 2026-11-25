"""`prior show`: what is known before the first run."""

from __future__ import annotations

from typing import Any


def add(group: Any) -> None:
    """Add the command."""
    parser = group.command("show", run, "the statements of an experiment, the shared priors, and the data that ships")
    parser.add_argument("--experiment", metavar="ID", help="the experiment (default: the only one there is)")
    parser.add_argument("--fit", metavar="FILE", help="the meta.json of a kept fit: say what that fit started from")


def run(args: Any, app: Any) -> int:
    """Print the priors. Nothing is written to the log."""
    from ...contracts import pipeline
    from ...prior import Priors, show
    from ..common import Stop, emit, experiment_of, read_json

    meta = None if args.fit is None else read_json(args.fit)
    if meta is not None and not show.is_meta(meta):
        raise Stop(f"{args.fit} is not the meta.json of a fit")
    pipeline.refresh(app)
    known = [e.id for e in app.store.experiments()]
    found = None
    if args.experiment is not None or len(known) == 1:
        found = app.store.experiment(experiment_of(args, app))
    used = app.prior_source  # what the engine reads, so what is listed is what it uses
    held = show.shown(used if isinstance(used, Priors) else Priors(app.log), found, known, meta)
    return emit(args, held, show.text(held))
