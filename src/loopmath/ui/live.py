"""The session of `ui builder`: the carried builder (`loopmath.builder`) on the live belief of what the log holds.

The builder answers as `recommend` does, from a belief. Here that belief is the application's `LiveBelief`, made from
the log by the quick fit that runs by itself (D14), so there is no fit to load or to name. What stands for a fit's
seed key, in the id of a task that the builder makes up, is the state of the log and of the price table: the same state
asks the same question, and so gets the same numbers. The configurations the runs used, and how many runs there are,
come from the store's documents of that same state.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable, Mapping, Sequence

from ..builder.context import Live
from ..contracts import answers, pipeline
from ..contracts.project import LOG_KEY


def live(app: Any) -> Live:
    """The live belief of the application, with the key, the fit block, the recorded configurations and the count of
    runs of the state it was made from. Raises Moved when the log moves each time it is read."""
    for _ in range(pipeline.TRIES):
        pipeline.refresh(app)
        before = dict(app.store.as_of)
        belief = app.live_belief()
        documents = app.store.runs(None)
        as_of = dict(app.store.as_of)
        if answers.plain_as_of(as_of) == answers.plain_as_of(before):
            break
    else:
        raise pipeline.Moved
    state = answers.plain_as_of(as_of)
    stamp = str(state["log"]).rpartition(":")[2]
    fit = {"id": f"live, log {stamp[:12]}", "at": None, "age_s": None, "n_runs": {"prior": None, "user": None},
           "as_of": as_of}  # the block `recommend.commands.fit_info` gives, of a belief that no fit file holds
    done = [d for d in documents if _status(d) != "failed"]
    return Live(belief, "log:" + json.dumps(state, sort_keys=True), fit, app.home, recorded_in(documents), len(done))


def recorded_in(documents: Sequence[Mapping[str, Any]]) -> Callable[[str, str], list[Any]]:
    """`recorded(type, repo)`: the configurations the runs used for that type and repo, else for the type, most runs
    first, then the most recent, as `recommend.storeread.recorded_configs` orders those of today's store."""
    from ..recommend.storeread import RECORDED_LIMIT, config_from_any

    def recorded(task_type: str, repo: str) -> list[Any]:
        by_repo: Counter = Counter()
        by_type: Counter = Counter()
        last: dict[str, int] = {}
        held: dict[str, Any] = {}
        for i, doc in enumerate(documents):
            run = doc.get("run") or {}
            task, cfg = run.get("task") or {}, config_from_any(run.get("configuration"))
            if cfg is None or task.get("type") != task_type:
                continue
            by_type[cfg.id] += 1
            if task.get("repo") == repo:
                by_repo[cfg.id] += 1
            last[cfg.id], held[cfg.id] = i, cfg
        counts = by_repo or by_type
        return [held[c] for c in sorted(counts, key=lambda c: (-counts[c], -last[c]))][:RECORDED_LIMIT]

    return recorded


def _status(document: Mapping[str, Any]) -> str:
    log = ((document.get("run") or {}).get("ext") or {}).get(LOG_KEY) or {}
    return log.get("status") or "done"
