"""The main belief of everything in a log, for `describe` with no experiment and for live work.

The fit is automatic (D14). It is made when it is asked for and the log has changed, and kept beside the store under
the store's `as_of`. It reads, each under its own source: the store's documents, the runs that ship with loopmath, and
the shared priors that are active, which the application's `PriorSource` gives. A run of an experiment has one quality,
the `Scorer`'s. The clock is not read: the fit is made as of the newest time in what it reads, so it is the same after
the store was deleted.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .. import __version__
from ..belief import fit as beliefs
from ..belief.design import CANDIDATE_DESIGN_VERSION, ParsedRun, Unusable, candidate_nodes, parse_run
from ..belief.fit import RunQuality
from ..belief.priors import bundle_entries
from ..belief.state import FitState
from ..contracts import pipeline
from ..contracts.canon import short
from ..contracts.cost import run_usd
from ..contracts.experiment import Experiment, Goal
from ..contracts.interfaces import Design, ScoreInput
from ..contracts.project import LOG_KEY
from ..contracts.state import LoopState, RunRow, overview, run_rows
from ..contracts.times import START, instant
from ..harness_runs.ocp import to_ocp
from ..harness_runs.rows import SCHEMA as ROW_SCHEMA
from ..types import Configuration, Task
from .main import USER, Everything, said_of
from .main_reads import Pair, Reads, Subject, empty_state

HELD = "__belief__"  # the member of a kept fit with everything that is no array


@dataclass
class Gathered:
    """What the belief of everything is made from."""

    documents: list[tuple[str, dict[str, Any]]] = field(default_factory=list)  # the store's, each with its source
    quality: dict[str, RunQuality] = field(default_factory=dict)  # by the id in the document, as `candidates`
    candidates: dict[str, tuple[str, ...]] = field(default_factory=dict)
    rows: list[RunRow] = field(default_factory=list)
    keys: dict[str, str] = field(default_factory=dict)  # by name
    listed: list[str] = field(default_factory=list)
    parts: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    cost_hints: dict[str, float] = field(default_factory=dict)
    own_tasks: dict[str, list[str]] = field(default_factory=dict)
    weights: dict[Pair, float] = field(default_factory=dict)
    score: dict[str, str | None] = field(default_factory=dict)  # the score the quality of a key is read from
    parsed: dict[str, list[ParsedRun]] = field(default_factory=dict)  # by key
    of_experiment: dict[str, str] = field(default_factory=dict)
    warnings: list[Mapping[str, Any]] = field(default_factory=list)
    unread: Counter = field(default_factory=Counter)  # the runs the belief cannot read, by why

    def take(self, document: Mapping[str, Any], key: str | None = None) -> ParsedRun | None:
        """Take the document of a run of a key, or of the key of its configuration. None for one that the belief cannot
        read."""
        self.documents.append((USER, dict(document)))
        try:
            parsed = parse_run(dict(document), origin=USER, quality=(None, None))
        except (Unusable, KeyError, TypeError, ValueError) as exc:
            self.unread[str(exc) if isinstance(exc, Unusable) else f"unreadable: {type(exc).__name__}"] += 1
            return None
        self.parsed.setdefault(parsed.config.id if key is None else key, []).append(parsed)
        return parsed


def gather(app: Any) -> Gathered:
    """Read, score and design everything in a store that was refreshed."""
    out, seen = Gathered(), overview(app.store)
    for found in seen.experiments:
        _experiment(app, found, seen.states[found.id], out)
    for document in seen.others:
        _other(document, out)
    out.documents.sort(key=lambda pair: str(pair[1]["run"]["id"]))
    return out


def _experiment(app: Any, found: Experiment, state: LoopState, out: Gathered) -> None:
    """Take an experiment, scored and designed as `contracts.pipeline.look_at` does it."""
    used = [(ident, state.runs[ident], c) for ident, c in sorted(state.counted.items()) if c.used]
    keep = {ident for ident, _, _ in used}
    scores = app.scorer.score(ScoreInput(
        found, tuple({"id": i, "arm": r.arm, "task": r.task, "block": c.block} for i, r, c in used),
        tuple(u for u in state.used if u["run"] in keep), tuple(state.skipped)))
    design = app.designer.design(found, sorted({r.arm for _, r, _ in used}))
    at = {key: f"{found.id}/{key}" for key in dict.fromkeys(design.keys.values())}
    out.keys.update({f"{found.id}/{name}": at[key] for name, key in design.keys.items()})
    out.listed += [at[k] for k in design.listed]
    out.warnings += [*design.warnings, *scores.warnings]
    passes = found.goal.kind == "cost_per_accepted"
    for key, mine in at.items():
        held = design.parts.get(key)
        if held:
            out.parts[mine] = held
        out.own_tasks[mine] = list(found.tasks)
        out.weights.update({(mine, t): found.weight(t) for t in found.tasks})
        out.score[mine] = None if passes else found.goal.score
        out.of_experiment[mine] = found.id
        hints = [design.cost_hints[n] for n in (key, *design.names_of(key)) if n in design.cost_hints]
        if hints:
            out.cost_hints[mine] = hints[0]
    rows = {r.run: r for r in run_rows(state, scores, design, found)}
    for ident, run, _ in used:
        mine, document = at[design.key_of(run.arm)], state.documents[ident]
        out.take(document, mine)
        out.candidates[document["run"]["id"]] = candidate_nodes(mine, out.parts.get(mine))
        row = rows.get(ident)
        out.quality[document["run"]["id"]] = said_of(found.goal, None if row is None else row.quality)
        if row is not None:
            out.rows.append(RunRow(ident, mine, row.task, row.quality, row.quality_sd, row.usd, row.block, row.asked,
                                   row.chosen))


def _other(document: Mapping[str, Any], out: Gathered) -> None:
    """Take a run of no experiment, under its configuration. It is a block of its own."""
    parsed = out.take(document)
    if parsed is None:
        return
    key, ident = parsed.config.id, document["run"]["ext"][LOG_KEY]["run"]
    out.keys.setdefault(key, key)
    out.score.setdefault(key, None)
    tasks = out.own_tasks.setdefault(key, [])
    if parsed.task.id not in tasks:
        tasks.append(parsed.task.id)
    out.rows.append(RunRow(ident, key, parsed.task.id, float("nan"), 0.0, run_usd(document)[0], ident, False))


# The fit.


def settings(app: Any) -> dict[str, Any]:
    """The table of `config.toml` in the root folder."""
    return beliefs._read_config(app.home) if app.home is not None else {}


def shared(app: Any) -> list[tuple[str, dict[str, Any]]]:
    """The runs of the shared priors that are active for everything, each with its source. A `PriorSource` that has no
    `documents` gives none."""
    given = getattr(app.prior_source, "documents", None)
    return list(given()) if given is not None else []


def newest(documents: Iterable[Mapping[str, Any]]) -> datetime:
    """The newest time that some documents hold."""
    out = instant(START)
    for document in documents:
        run = document["run"]
        said = [run.get("started_at"), run.get("ended_at"), run.get("ext", {}).get(LOG_KEY, {}).get("at"),
                *(s.get("observed_at") for s in run.get("signals") or [])]
        out = max([out, *(t for t in map(instant, said) if t is not None)])
    return out


def state_of(app: Any, full: bool = False, held: Gathered | None = None) -> FitState:
    """The belief of everything in a refreshed store: the one that is kept, or a new one, which is then kept."""
    path, key = _path(app, full), _key(app, full)
    kept = _load(path, key) if path is not None else None
    if kept is not None:
        return kept
    held, config = held if held is not None else gather(app), settings(app)
    if full:
        belief = config.get("belief") if isinstance(config.get("belief"), dict) else {}
        config = {**config, "belief": {**belief, "success_head": "sampled"}}
    documents = [*held.documents, *bundle_entries(), *shared(app)]
    try:
        made = beliefs.assemble(documents, fit_id=key, config=config, full=False, quality=held.quality,
                                candidates=held.candidates, now=newest(d for _, d in documents))
    except beliefs.NothingToFit:
        return empty_state(config)
    if path is not None:
        _keep(path, key, made)
    return made.state()


def _key(app: Any, full: bool) -> str:
    """What a fit depends on: the state of the store, and what the belief is made with."""
    made_with = {name: app.name_of(name) for name in ("scorer", "designer", "prior_source")}
    return short("fit-", {"as_of": dict(app.store.as_of), "design": CANDIDATE_DESIGN_VERSION, "full": full,
                          "config": settings(app), "software": __version__, **made_with}, 24)


def _path(app: Any, full: bool) -> Path | None:
    """The file the belief is kept in. There is one for each kind, so what is kept does not grow with the log."""
    return None if app.home is None else Path(app.home) / "store" / "belief" / f"{'full' if full else 'quick'}.npz"


def _keep(path: Path, key: str, made: beliefs.Assembled) -> None:
    """Keep a belief. One that cannot be written is not kept, and is made again when it is asked for."""
    text = json.dumps({"key": key, "meta": made.meta, "design": made.design}).encode("utf-8")
    data = io.BytesIO()
    np.savez(data, **made.arrays, **{HELD: np.frombuffer(text, dtype=np.uint8)})
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.stem}-{os.getpid()}.part")
        part.write_bytes(data.getvalue())
        os.replace(part, path)
    except OSError:
        pass


def _load(path: Path, key: str) -> FitState | None:
    """The belief that is kept, when it is the one asked for. A file that cannot be read is as none."""
    try:
        with np.load(path, allow_pickle=False) as found:
            arrays = {name: found[name] for name in found.files}
        said = json.loads(arrays.pop(HELD).tobytes().decode("utf-8"))
        if said["key"] != key:
            return None
        return beliefs.Assembled(said["meta"], said["design"], arrays).state()
    except (OSError, EOFError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None


# What it is for.


def everything(app: Any, full: bool = False) -> Everything:
    """The belief of everything in a refreshed store. The full fit samples the chance that a run is accepted."""
    held = gather(app)
    state = state_of(app, full, held)
    keys = list(dict.fromkeys(held.keys.values()))
    tasks = list(dict.fromkeys(t for k in keys for t in held.own_tasks[k]))
    found = Experiment(id="", digest="", tasks=tuple(tasks), held_back=(), candidates=(),
                       goal=Goal("best_under_cost", "quality"), scoring=(), judges=(), budget={}, acceptance_rule={})
    design = Design(held.keys, tuple(held.listed), held.parts, cost_hints=held.cost_hints,
                    warnings=tuple(held.warnings))
    return Everything(Reads(state, _subjects(held, keys), _tasks(held)), found, design, held.rows, held.own_tasks,
                      held.weights, _notes(held), "full" if full else "quick")


def _subjects(held: Gathered, keys: Sequence[str]) -> dict[str, Subject]:
    """What each key is: the configuration most of its runs have, and for a candidate with no run the one most runs of
    its experiment have."""
    near: dict[str, list[ParsedRun]] = {}
    for key, some in held.parsed.items():
        near.setdefault(held.of_experiment.get(key, key), []).extend(some)
    out = {}
    for key in keys:
        own = held.of_experiment.get(key)
        config, factors, flow = _most(held.parsed.get(key) or near.get(own or key) or [], own)
        nodes = candidate_nodes(key, held.parts.get(key)) if own is not None else ()
        out[key] = Subject(config, nodes, held.score[key], factors, flow)
    return out


def _most(runs: Sequence[ParsedRun], flow: str | None) -> tuple[Configuration, tuple[str, ...], str | None]:
    if not runs:
        return _bare("task").config, (), flow
    by = {(r.config.id, r.factors, r.flow or ""): r for r in runs}
    counted = Counter((r.config.id, r.factors, r.flow or "") for r in runs)
    best = by[min(counted, key=lambda k: (-counted[k], k))]
    return best.config, best.factors, best.flow


def _bare(task: str) -> ParsedRun:
    """A run that tells nothing but its task."""
    return parse_run(to_ocp({"schema": ROW_SCHEMA, "id": "run", "task_id": task}, observed_default=START), origin=USER)


def _tasks(held: Gathered) -> Any:
    """The task of a key by its id: the one its own runs were on, or runs of its experiment, or any run. A task that no
    run was on is one that nothing is known of."""
    known: dict[tuple[str | None, str], Task] = {}
    for key, some in sorted(held.parsed.items()):
        for run in some:
            for scope in (key, held.of_experiment.get(key), None):
                known.setdefault((scope, run.task.id), run.task)

    def task_of(key: str, task: str) -> Task:
        for scope in (key, held.of_experiment.get(key), None):
            if (scope, task) in known:
                return known[scope, task]
        return known.setdefault((None, task), _bare(task).task)

    return task_of


def _notes(held: Gathered) -> list[str]:
    """The runs that the belief of everything does not use."""
    return ["this belief does not read every run: " + beliefs.dropped_text(dict(held.unread))] if held.unread else []


class MainLiveBelief:
    """The belief for live work: the reads of a state of the main belief. `state` is that state, for a search that reads
    more of it."""

    def __init__(self, state: FitState) -> None:
        self.state = state

    def predict(self, task: Any, config: Any, rule: Any = None, *, rescue_usd: float | None = None,
                factors: Sequence[str] = ()) -> Any:
        """The prediction of one configuration on a task."""
        return self.state.predict(task, config, rule, rescue_usd=rescue_usd, factors=factors)

    def predict_many(self, task: Any, configs: Sequence[Any], rule: Any = None, *, rescue_usd: float | None = None,
                     factors: Sequence[str] = ()) -> list[Any]:
        """The predictions of several configurations, in order."""
        return self.state.predict_many(task, configs, rule, rescue_usd=rescue_usd, factors=factors)

    def predict_with_draws(self, task: Any, configs: Sequence[Any], rule: Any = None, *,
                           rescue_usd: float | None = None, factors: Sequence[str] = ()) -> list[tuple[Any, dict]]:
        """Each prediction with its joint draws."""
        return self.state.predict_with_draws(task, configs, rule, rescue_usd=rescue_usd, factors=factors)

    def lookahead(self, task: Any, explore: Any, goal: Any, candidates: Sequence[Any], rule: Any = None, *,
                  rescue_usd: float | None = None) -> Any:
        """What one run of a configuration would tell."""
        return self.state.lookahead(task, explore, goal, candidates, rule, rescue_usd=rescue_usd)

    def conditioned(self, task: Any, config: Any, rule: Any = None, rescue_usd: float | None = None
                    ) -> "MainLiveBelief":
        """The belief after one more run at its predicted mean."""
        return MainLiveBelief(self.state.conditioned(task, config, rule, rescue_usd))

    def support(self, task: Any) -> dict[str, int]:
        """How many runs stand behind a task, by level."""
        return self.state.support(task)

    def resolve_task(self, task: Any) -> tuple[Any, dict]:
        """The task with what the fit recorded for it filled in, and what was filled."""
        return self.state.resolve_task(task)

    def task_notes(self, task: Any) -> list[str]:
        """Plain notes on a task."""
        return self.state.task_notes(task)


def live_belief(app: Any, full: bool = False) -> MainLiveBelief:
    """The factory of the live belief: of what the log holds now."""
    pipeline.refresh(app)
    return MainLiveBelief(state_of(app, full))
