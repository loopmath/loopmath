"""From an application to an answer: the one path that `next` and `describe` both take, so a run has one quality."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from . import answers, prices as price_tables
from . import warnings
from .experiment import Experiment
from .interfaces import Design, Engine, ScoreInput, ScoreResult
from .state import LoopState, loop_state, not_asked_warning, overview, run_rows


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


def look_at(app: Any, found: Experiment, table: Any) -> Look:
    """The same, on a store that was refreshed with a price table."""
    state = loop_state(app.store, found)
    used = [(ident, state.runs[ident], c) for ident, c in sorted(state.counted.items()) if c.used]
    keep = {ident for ident, _, _ in used}
    given = ScoreInput(found, tuple({"id": i, "arm": r.arm, "task": r.task, "block": c.block} for i, r, c in used),
                       tuple(u for u in state.used if u["run"] in keep), tuple(state.skipped))
    scores = app.scorer.score(given)
    design = app.designer.design(found, sorted({r.arm for _, r, _ in used}))
    engine = app.engine(found, design, app.prior_source.statements(found), table)
    rows = run_rows(state, scores, design, found)
    engine.add(rows)
    # How many of the runs nobody asked for the belief uses is known for sure only here: those that were handed on.
    state.warnings = [not_asked_warning(state, found, sum(not r.asked for r in rows))
                      if w.get("code") == "run_not_asked" else w for w in state.warnings]
    if found.prices is not None and found.prices != price_tables.digest(table):
        state.warnings.append(warnings.make("prices_changed"))
    if scores.cut:
        state.warnings.append(warnings.make("quality_cut", count=len(scores.cut)))
    state.warnings = warnings.unique([*state.warnings, *(dict(w) for w in (*design.warnings, *scores.warnings)),
                                      *_about(app.store.report(), found.id)])
    return Look(found, state, design, scores, engine)


def _about(report: list[dict[str, Any]], experiment: str) -> list[dict[str, Any]]:
    """What the store reports, without what is plainly another experiment's."""
    return [w for w in report if w.get("experiment") in (None, experiment)]


def belief(app: Any, experiment: str) -> Engine:
    """The engine that holds the belief of one experiment."""
    return look(app, experiment).engine


_FIT = ("engine", "scorer", "designer", "prior_source")  # what a belief is made with


def _fit(app: Any, *also: str) -> dict[str, Any]:
    """What an answer is made with, for the key of a cached answer."""
    return {"kind": "quick", **{name: app.name_of(name) for name in (*_FIT, *also)}}


def key_of(app: Any, what: str, experiment: str, options: Mapping[str, Any] | None = None) -> str:
    """The key under which the answer of `next` or of `describe` is cached, on a store that was refreshed."""
    made_by = {"next": "policy", "describe": "describer"}[what]
    return answers.key(what, experiment, options or {}, _fit(app, made_by), app.store.as_of)


def next_answer(app: Any, experiment: str, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The answer of `next`, from the cache when the question and the state are the same."""
    table = refresh(app)
    found = app.store.experiment(experiment)
    key = key_of(app, "next", experiment, options)
    held = app.store.cached(key)
    if held is not None:
        return held
    seen = look_at(app, found, table)
    answer = app.policy.next(found, seen.engine, seen.state)
    app.store.cache(key, answer)
    return answer


def describe_answer(app: Any, experiment: str | None, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The answer of `describe`, for one experiment or for everything."""
    table = refresh(app)
    if experiment is None:
        return app.describer.describe(None, None, overview(app.store))
    found = app.store.experiment(experiment)
    key = key_of(app, "describe", experiment, options)
    held = app.store.cached(key)
    if held is not None:
        return held
    seen = look_at(app, found, table)
    answer = app.describer.describe(found, seen.engine, seen.state)
    app.store.cache(key, answer)
    return answer
