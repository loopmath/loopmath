"""The data of each page, and the page made of it.

`ui belief` and `ui report` hold the answer of `describe` itself, as `describe --json` prints it: a page and that
command cannot disagree. `ui runs` holds what the store's documents say of each run. `ui experiment` holds the
experiment as the store reads it, beside the answer of `describe` on it. Nothing here works out a number: each one is
copied from a document or an answer, and the page only draws it.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping

from ..contracts import answers, goals, pipeline
from ..contracts import warnings as told
from ..contracts.cost import run_usd
from ..contracts.project import ASKED_KEY, CHOSEN_KEY, LOG_KEY
from ..contracts.state import readings_of

RUNS_SCHEMA = "loopmath.ui.runs/1"
EXPERIMENT_SCHEMA = "loopmath.ui.experiment/1"
PAGES = {"runs": "runs", "belief": "what the belief holds", "experiment": "experiment",
         "report": "was loopmath right"}  # each page, and the title it has
READING = ("id", "judge", "by", "name", "criterion", "value", "sd", "at", "replaces", "study")  # no text of a judge


def runs(app: Any, experiment: str | None = None) -> dict[str, Any]:
    """Every run of an experiment, or with None every run in the log, by time then id, as the store's documents hold
    it: its candidate, task, block, time and status, its dollars and where they come from, how it counts, how it was
    chosen and its readings. KeyError for an experiment that is not there. Raises Moved."""
    def read() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if experiment is not None:
            app.store.experiment(experiment)
        said = app.store.report()
        return ([run_entry(d) for d in app.store.runs(experiment)],
                told.about(said, experiment) if experiment is not None else [dict(w) for w in said])

    (entries, said), as_of = _steady(app, read)
    return {"schema": RUNS_SCHEMA, "experiment": experiment, "as_of": as_of, "runs": entries, "warnings": said}


def run_entry(document: Mapping[str, Any]) -> dict[str, Any]:
    """What a run's document says of it. `counts` and `eligible` are how the store folded it: what it counts as, and
    whether the belief may use it once it is scored (the store's `used`). Whether the belief did use it is the
    describer's (`rests_on`). Both are None for a run of no experiment. A cost that is not known is None, never 0."""
    run = document["run"]
    ext = run.get("ext") or {}
    log, asked = ext.get(LOG_KEY) or {}, ext.get(ASKED_KEY)
    usd, source = run_usd(document)
    task = log.get("task") or (run.get("task") or {}).get("id")  # a run of no experiment has its task in the run only
    return {"id": log.get("run", run.get("id")), "experiment": log.get("experiment"), "candidate": log.get("arm"),
            "task": task, "block": log.get("pair"), "at": log.get("at"),
            "status": log.get("status") or "done", "replaces": log.get("replaces"), "usd": usd, "usd_source": source,
            "counts": list(asked["counts"]) if asked else None, "eligible": asked["used"] if asked else None,
            "chosen": ext.get(CHOSEN_KEY),
            "readings": [{k: r[k] for k in READING if k in r} for r in readings_of(document)]}


def belief(app: Any, experiment: str | None = None) -> dict[str, Any]:
    """The answer of `describe` on an experiment, or with None on everything. KeyError for an experiment that is not
    there. Raises Moved."""
    return pipeline.describe_answer(app, experiment)


def report(app: Any, experiment: str | None = None) -> dict[str, Any]:
    """The same answer: the page shows what was decided, and what later runs say of it (`numbers.was_right`)."""
    return pipeline.describe_answer(app, experiment)


def experiment(app: Any, ident: str) -> dict[str, Any]:
    """The experiment as the store reads it, without the input it was read from, with the goal in words, beside the
    answer of `describe` on it, both of one state of the log. KeyError for an experiment that is not there. Raises
    Moved."""
    for _ in range(pipeline.TRIES):
        answer = pipeline.describe_answer(app, ident)
        found = app.store.experiment(ident)
        if answers.plain_as_of(answer["as_of"]) == answers.plain_as_of(app.store.as_of):
            from ..views.common import plain

            held = plain({k: v for k, v in dataclasses.asdict(found).items() if k != "input"})
            return {"schema": EXPERIMENT_SCHEMA, "experiment": {**held, "goal_text": goals.describe_goal(found)},
                    "describe": answer}
    raise pipeline.Moved


def render(page: str, data: Any) -> str:
    """The page: one HTML file with `data` inside it, which `ui.js` draws."""
    from ..views.common import asset, page as shell

    if page not in PAGES:
        raise ValueError(f"no page {page!r}; they are {', '.join(PAGES)}")
    return shell(title=f"loopmath: {PAGES[page]}", data=data, body=f'<main id="ui" data-page="{page}"></main>',
                 scripts=[asset("ui.js")])


def _steady(app: Any, read: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    """What `read` gives, and the state of the store it was read at. `read` asks the store more than once, and another
    call may move the store meanwhile: it is read again until the state is the same before and after. Raises Moved."""
    for _ in range(pipeline.TRIES):
        pipeline.refresh(app)
        before = dict(app.store.as_of)
        got = read()
        if answers.plain_as_of(app.store.as_of) == answers.plain_as_of(before):
            return got, before
    raise pipeline.Moved
