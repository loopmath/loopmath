"""`self rebuild`: throw the store away, and make it again from the log."""

from __future__ import annotations

from typing import Any

REFUSED = ("line_refused", "duplicate_id", "not_projected")  # each of these is a line that is not used
WAITS = "waiting_"  # how the codes of what waits start


def add(group: Any) -> None:
    """Add the command."""
    group.command("rebuild", run, "throw the store away and make it again from the log; kept answers stay")


def run(args: Any, app: Any) -> int:
    """Rebuild, and say what the store holds. A store that keeps nothing has only to fold."""
    from ...contracts import prices as price_tables
    from ...contracts.state import readings_of
    from ...output import EXIT_LOCKED, EXIT_USER
    from ...store.lock import StoreLocked
    from ..common import Stop, emit

    store = app.store
    try:
        getattr(store, "rebuild", store.refresh)(app.log, price_tables.load(app.prices))
    except StoreLocked as exc:
        raise Stop(str(exc), EXIT_LOCKED, "another process is making it; try again") from None
    except OSError as exc:
        raise Stop(f"the store cannot be made: {exc}", EXIT_USER) from None
    runs, report = store.runs(None), store.report()
    refused = [w for w in report if w["code"] in REFUSED]
    waits = [w for w in report if w["code"].startswith(WAITS)]
    readings = sum(len(readings_of(document)) for document in runs)
    text = [f"runs {len(runs)}, readings {readings}, refused {len(refused)}, waiting {len(waits)}"]
    text += [f"refused  {w['text']}" for w in refused] + [f"waiting  {w['text']}" for w in waits]
    left = list(getattr(store, "left", ()))
    text += [f"left     {name}: it holds what the store did not make" for name in left]
    return emit(args, {"schema": "loopmath.rebuild/1", "as_of": store.as_of, "runs": len(runs), "readings": readings,
                       "refused": refused, "waiting": waits, "left": left}, "\n".join(text))
