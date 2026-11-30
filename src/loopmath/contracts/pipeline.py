"""From an application to an answer: the one path that `next` and `describe` both take, so a run has one quality."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from . import answers, prices as price_tables
from . import warnings
from .experiment import Experiment
from .interfaces import Design, Engine, ScoreInput, ScoreResult, Statement
from .state import LoopState, Overview, loop_state, not_asked_warning, overview, run_rows


@dataclass
class Look:
    """Everything known about one experiment at one moment."""

    experiment: Experiment
    state: LoopState
    design: Design
    scores: ScoreResult
    engine: Engine


def refresh(app: Any) -> Any:
    """Bring the application's store up to the log and the price table of now. Gives the price table."""
    table = price_tables.load(app.prices)
    app.store.refresh(app.log, table)
    return table


def look(app: Any, experiment: str) -> Look:
    """Refresh, then read, score, design and fit one experiment. KeyError for an experiment that is not there."""
    table = refresh(app)
    return look_at(app, app.store.experiment(experiment), table)


def scored(app: Any, found: Experiment, table: Any) -> tuple[LoopState, Design, ScoreResult]:
    """Read, score and design one experiment, on a store that was refreshed with a price table. No belief is made.
    The state's `rows` are its scored runs as an engine takes them, and its warnings are those of a look."""
    state = loop_state(app.store, found)
    used = [(ident, state.runs[ident], c) for ident, c in sorted(state.counted.items()) if c.used]
    keep = {ident for ident, _, _ in used}
    given = ScoreInput(found, tuple({"id": i, "arm": r.arm, "task": r.task, "block": c.block} for i, r, c in used),
                       tuple(u for u in state.used if u["run"] in keep), tuple(state.skipped))
    scores = app.scorer.score(given)
    design = app.designer.design(found, sorted({r.arm for _, r, _ in used}))
    rows = run_rows(state, scores, design, found)
    state.rows = rows  # so that whoever reads the state has the one quality of each run, and not the readings again
    # How many of the runs nobody asked for the belief uses is known for sure only here: those that are handed on.
    state.warnings = [not_asked_warning(state, found, sum(not r.asked for r in rows))
                      if w.get("code") == "run_not_asked" else w for w in state.warnings]
    if found.prices is not None and found.prices != price_tables.digest(table):
        state.warnings.append(warnings.make("prices_changed"))
    if scores.cut:
        state.warnings.append(warnings.make("quality_cut", count=len(scores.cut)))
    state.warnings = warnings.unique([*state.warnings, *(dict(w) for w in (*design.warnings, *scores.warnings)),
                                      *warnings.about(app.store.report(), found.id)])
    return state, design, scores


SAYS = ("about", "candidate", "versus", "part", "value", "sd")  # what a stated prior says; the rest is where from


def stated(app: Any, found: Experiment) -> list[Statement]:
    """The priors stated for an experiment as an engine takes them: in the order of what they say, and not of when
    or in which line each was stated. So two logs that state the same priors give an engine the same statements in
    the same order, and an engine that takes them one after the other answers the same on both."""
    def says(statement: Statement) -> str:
        return json.dumps([statement.get(member) for member in SAYS], sort_keys=True, default=str)

    return sorted(app.prior_source.statements(found), key=says)


def look_at(app: Any, found: Experiment, table: Any) -> Look:
    """Read, score, design and fit one experiment, on a store that was refreshed with a price table."""
    state, design, scores = scored(app, found, table)
    engine = app.engine(found, design, stated(app, found), table)
    engine.add(state.rows)
    return Look(found, state, design, scores, engine)


def look_at_all(app: Any, table: Any) -> Overview:
    """The state of everything, on a store that was refreshed with a price table. The state of each experiment is the
    one a look at it gives, with its scored runs in `rows`, so that a report on everything reads a run as the report
    on its experiment does. No belief is made."""
    seen = overview(app.store)
    for found in seen.experiments:
        seen.states[found.id] = scored(app, found, table)[0]
    told = [w for state in seen.states.values() for w in state.warnings]
    seen.warnings = warnings.unique([*app.store.report(), *told])
    return seen


def belief(app: Any, experiment: str) -> Engine:
    """The engine that holds the belief of one experiment."""
    return look(app, experiment).engine


ANSWER_REVISION = 2  # Revision 1 cached these derived answers without a calculation revision.
_FIT = ("engine", "scorer", "designer", "prior_source")  # what a belief is made with


def _fit(app: Any, *also: str) -> dict[str, Any]:
    """What an answer is made with, for the key of a cached answer."""
    return {"kind": "quick", "revision": ANSWER_REVISION, **{name: app.name_of(name) for name in (*_FIT, *also)}}


def key_of(app: Any, what: str, experiment: str, options: Mapping[str, Any] | None = None,
           as_of: Mapping[str, Any] | None = None) -> str:
    """The key under which the answer of `next` or of `describe` is cached, on a store that was refreshed. `as_of` is
    the state the answer is of, when the caller has read it; else the store is asked."""
    made_by = {"next": "policy", "describe": "describer"}[what]
    return answers.key(what, experiment, options or {}, _fit(app, made_by), app.store.as_of if as_of is None else as_of)


TRIES = 3  # how often an answer is made again when the store moved while it was made


class Moved(RuntimeError):
    """The store moved every time an answer was made, so there is none that is of one state. Try again."""

    def __init__(self) -> None:
        super().__init__(f"the log moved {TRIES} times while the answer was made, so there is none")


def is_of(seen: Look, store: Any, as_of: Mapping[str, Any]) -> bool:
    """Whether a look rests on the state that a stamp names. A look reads the store more than once, and another call on
    the same application may refresh the store in between, to a newer state or back to an older one. So the stamp of the
    look alone does not tell: what it read must still be what the store holds, and the store must still be at the
    stamp."""
    ident = seen.experiment.id
    try:
        return (seen.state.as_of == as_of and seen.experiment == store.experiment(ident)
                and list(seen.state.documents.values()) == list(store.runs(ident))
                and list(seen.state.decisions) == list(store.decisions(ident)) and store.as_of == as_of)
    except KeyError:  # the store is at a state that does not know the experiment
        return False


def _kept_or_made(app: Any, what: str, experiment: str, options: Mapping[str, Any] | None, make: Any) -> dict[str, Any]:
    """An answer and its key from one state (D9). The stamp is read once, the key is made of it, and the answer is kept
    under the key only when everything it was made from is of that stamp. A kept answer of another stamp is not served.
    KeyError for an experiment that is not there."""
    for _ in range(TRIES):
        table = refresh(app)
        as_of = dict(app.store.as_of)
        found = app.store.experiment(experiment)
        key = key_of(app, what, experiment, options, as_of)
        held = app.store.cached(key)
        if held is not None and answers.plain_as_of(held["as_of"]) == answers.plain_as_of(as_of):
            return held
        seen = look_at(app, found, table)
        if is_of(seen, app.store, as_of):
            answer = make(seen)
            app.store.cache(key, answer)
            return answer
    raise Moved


def next_answer(app: Any, experiment: str, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The answer of `next`, from the cache when the question and the state are the same. Raises Moved."""
    return _kept_or_made(app, "next", experiment, options,
                         lambda seen: app.policy.next(seen.experiment, seen.engine, seen.state))


def describe_answer(app: Any, experiment: str | None, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The answer of `describe`, for one experiment or for everything. Raises Moved."""
    if experiment is not None:
        return _kept_or_made(app, "describe", experiment, options,
                             lambda seen: app.describer.describe(seen.experiment, seen.engine, seen.state))
    for _ in range(TRIES):
        table = refresh(app)
        as_of = dict(app.store.as_of)
        seen = look_at_all(app, table)
        engine = app.everything()  # it reads the store itself; one of another state is caught just below
        if seen.as_of == as_of == app.store.as_of and all(state.as_of == as_of for state in seen.states.values()):
            return app.describer.describe(None, engine, seen)
    raise Moved
