"""The main belief of everything in a log, for `describe` with no experiment and for live work.

The fit is automatic (D14). It is made when it is asked for and the log has changed, and kept beside the store under
the store's `as_of`, with what the `Scorer` said. It reads, each under its own source: the store's documents, the runs
that ship with loopmath, and the shared priors that are active, which the application's `PriorSource` gives. All of it
is of one state of the log (`_read`). A run of an experiment has one quality, the `Scorer`'s, and one that has none is
in no fit. The clock is not read: the fit is made as of the newest time in what it reads, so it is the same after the
store was deleted.

Nor are the ids of the runs (plan 02, section 6.3, check 9). The store's documents are in the order of what they hold,
less what names them (`stated`), and the fit reads each under the name of its place (`placed`), since its seed is a hash
of the names of its runs. A choice between runs, such as the task of a key, is by what they say, never by their ids.
"""

from __future__ import annotations

import copy
import io
import json
import math
import os
import uuid
import zipfile
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .. import __version__
from ..belief import fit as beliefs
from ..belief.design import CANDIDATE_DESIGN_VERSION, Paid, ParsedRun, Unusable, candidate_nodes, parse_run
from ..belief.fit import RunQuality
from ..belief.priors import bundle_entries, run_id_of
from ..belief.state import FitState
from ..contracts import answers, pipeline, prices as price_tables
from ..contracts.canon import short
from ..contracts.cost import ADAPTER_KEY, COST_KEY, WORKED_OUT, of_document, run_usd
from ..contracts.experiment import Experiment, Goal
from ..contracts.interfaces import Design, ScoreInput, ScoreResult
from ..contracts.project import CHOSEN_KEY, LOG_KEY
from ..contracts.readings import READING_KEY
from ..contracts.state import LoopState, Overview, RunRow, overview, run_rows
from ..contracts.times import START, instant
from ..harness_runs.ocp import to_ocp
from ..harness_runs.rows import SCHEMA as ROW_SCHEMA
from ..types import Configuration, Task
from .main import PLACE, USER, Everything, not_fitted, said_of
from .main_reads import Pair, Reads, Subject, empty_state

HELD = "__belief__"  # the member of a kept fit with everything that is no array


@dataclass
class Gathered:
    """What the belief of everything is made from. `scores` is what the scorer said, by experiment."""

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
    merged: list[Mapping[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what the belief does not fit of a design
    scores: dict[str, ScoreResult] = field(default_factory=dict)
    unread: Counter = field(default_factory=Counter)  # the runs the belief cannot read, by why

    def take(self, document: Mapping[str, Any], prices: Any, key: str | None = None) -> ParsedRun | None:
        """Take the document of a run of a key, or of the key of its configuration. None for one that the belief cannot
        read."""
        self.documents.append((USER, dict(document)))
        try:
            parsed = parse_run(dict(document), origin=USER, quality=(None, None), paid=paid_for(document, prices))
        except (Unusable, KeyError, TypeError, ValueError) as exc:
            self.unread[str(exc) if isinstance(exc, Unusable) else f"unreadable: {type(exc).__name__}"] += 1
            return None
        self.parsed.setdefault(parsed.config.id if key is None else key, []).append(parsed)
        return parsed


def gather(app: Any, seen: Overview, scores: Mapping[str, ScoreResult], prices: Any) -> Gathered:
    """Design and score everything in a state of the store. `scores` is what the scorer has said of that state."""
    out = Gathered(scores=dict(scores))
    for found in seen.experiments:
        _experiment(app, found, seen.states[found.id], prices, out)
    for document in sorted(seen.others, key=lambda d: (*_when(d), unnamed(d))):
        _other(document, prices, out)
    out.documents.sort(key=lambda pair: stated(pair[1], out))
    return out


def _when(document: Mapping[str, Any]) -> tuple[bool, datetime]:
    """The time of a run's line, as an instant: what orders the runs of no experiment, whose keys and tasks are listed
    in the order they come. One with no time is first (plan 01). Of runs at one time, what they hold decides, not the
    ids by which the store gives them."""
    at = instant(_member(_member(_member(document, "run"), "ext"), LOG_KEY).get("at"))
    return at is not None, at or instant(START)


def stated(document: Mapping[str, Any], held: Gathered) -> tuple[str, str, str, str]:
    """The place of a store document in the fit: by what the fit is told of its run, which is the document less what
    names it (`unnamed`), the quality the scorer gave it and the nodes of its candidate, and by its id only last. The
    fit sums in that order, and a sum in floats depends on its order a little. Documents alike in all of that differ in
    their names alone, which the fit does not read (`placed`)."""
    ident = str(document["run"]["id"])
    return unnamed(document), repr(held.quality.get(ident)), repr(held.candidates.get(ident)), ident


def unnamed(document: Mapping[str, Any]) -> str:
    """A document as the text of what it holds, less what names its run: the ids of the run, its attempts, its readings
    and its lines, which a value anywhere in it may be, how it was chosen, whose members may name runs too, and what the
    log says of its line, which names its experiment and arm. The fit reads neither of the last two. A reading names
    its attempt by its place."""
    doc = copy.deepcopy(dict(document))
    run = _member(doc, "run")
    ext = _member(run, "ext")
    log, adapter = _member(ext, LOG_KEY), _member(ext, ADAPTER_KEY)
    ext.pop(CHOSEN_KEY, None)
    ext.pop(LOG_KEY, None)
    attempts = {a["id"]: i for i, a in enumerate(_items(doc.get("attempts"))) if isinstance(a.get("id"), str)}
    names = {run.get("id"), log.get("run"), adapter.get("row_id"), *_items(log.get("lines"), str), *attempts}
    for signal in _items(run.get("signals")):
        names |= {signal.get("id"), _member(_member(signal, "ext"), READING_KEY).get("run")}
        if isinstance(signal.get("at_attempt"), str) and signal["at_attempt"] in attempts:
            signal["at_attempt"] = attempts[signal["at_attempt"]]
    names = {n for n in names if isinstance(n, str)}
    return json.dumps(_blank(doc, names), sort_keys=True, separators=(",", ":"), default=repr)


def _member(held: Any, name: str) -> Any:
    """The member of an object that is an object, else an empty one."""
    found = held.get(name) if isinstance(held, dict) else None
    return found if isinstance(found, dict) else {}


def _items(held: Any, kind: type = dict) -> list[Any]:
    """The items of a list that are of a kind."""
    return [item for item in held if isinstance(item, kind)] if isinstance(held, list) else []


def _blank(value: Any, names: set[str]) -> Any:
    """A value with every text that is one of some names blanked."""
    if isinstance(value, dict):
        return {k: _blank(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [_blank(v, names) for v in value]
    return "" if isinstance(value, str) and value in names else value


def _experiment(app: Any, found: Experiment, state: LoopState, prices: Any, out: Gathered) -> None:
    """Take an experiment, scored and designed as `contracts.pipeline.look_at` does it."""
    used = [(ident, state.runs[ident], c) for ident, c in sorted(state.counted.items()) if c.used]
    keep = {ident for ident, _, _ in used}
    if found.id not in out.scores:
        out.scores[found.id] = app.scorer.score(ScoreInput(
            found, tuple({"id": i, "arm": r.arm, "task": r.task, "block": c.block} for i, r, c in used),
            tuple(u for u in state.used if u["run"] in keep), tuple(state.skipped)))
    scores = out.scores[found.id]
    design = app.designer.design(found, sorted({r.arm for _, r, _ in used}))
    at = {key: f"{found.id}/{key}" for key in dict.fromkeys(design.keys.values())}
    out.keys.update({f"{found.id}/{name}": at[key] for name, key in design.keys.items()})
    out.listed += [at[k] for k in design.listed]
    out.warnings += [*design.warnings, *scores.warnings]
    out.merged += design.merged
    out.notes += [f"{found.id}: {note}" for note in not_fitted(design)]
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
    for row in run_rows(state, scores, design, found):
        mine, document = at[row.key], state.documents[row.run]
        parsed = out.take(document, prices, mine)
        out.candidates[document["run"]["id"]] = candidate_nodes(mine, out.parts.get(mine))
        out.quality[document["run"]["id"]] = said_of(found.goal, row.quality)
        out.rows.append(replace(row, key=mine, usd=_taken(row.usd, parsed)))


def _other(document: Mapping[str, Any], prices: Any, out: Gathered) -> None:
    """Take a run of no experiment, under its configuration. It is a block of its own."""
    parsed = out.take(document, prices)
    if parsed is None:
        return
    key, ident = parsed.config.id, document["run"]["ext"][LOG_KEY]["run"]
    out.keys.setdefault(key, key)
    out.score.setdefault(key, None)
    tasks = out.own_tasks.setdefault(key, [])
    if parsed.task.id not in tasks:
        tasks.append(parsed.task.id)
    usd = _taken(run_usd(document)[0], parsed)
    out.rows.append(RunRow(ident, key, parsed.task.id, float("nan"), 0.0, usd, ident, False))


def _taken(usd: float | None, parsed: ParsedRun | None) -> float | None:
    """A run's dollars, or None when the cost fit does not take them. It counts a run that cost nothing as free."""
    if parsed is None or not (usd == 0 or parsed.whole is not None or any(a.usd for a in parsed.attempts)):
        return None
    return usd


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


def paid_for(document: Mapping[str, Any], prices: Any) -> Paid:
    """The dollars of a document that the store folded. What was paid stays as it was stated. Those of its attempts sum
    to the run's, and where they are not all known, the run's are one sum. None for a document that was not folded."""
    attempts = document.get("attempts") or []
    if COST_KEY not in (document["run"].get("ext") or {}):
        return Paid()
    usd, source = run_usd(document)
    total = None if usd is None else (float(usd), source == WORKED_OUT)
    if total is not None and len(attempts) == 1:
        return Paid([total])
    each = [of_document({"attempts": [a]}, prices) for a in attempts]
    known = math.fsum(e["usd"] or 0.0 for e in each)
    if total is not None and (not known or any(e["usd"] is None for e in each)):
        return Paid(run=total)
    by = 1.0 if total is None or total[0] == known else total[0] / known
    return Paid([None if e["usd"] is None else (e["usd"] * by, e["source"] == WORKED_OUT) for e in each])


@dataclass
class Kept:
    """A belief as it is kept: what was assembled, None when there was nothing to fit, and what the scorer said."""

    made: beliefs.Assembled | None
    scores: Mapping[str, ScoreResult]

    def state(self, config: Mapping[str, Any]) -> FitState:
        """The state of the belief."""
        return empty_state(config) if self.made is None else self.made.state()


def _read(app: Any, full: bool, rows: bool = True) -> tuple[FitState, Gathered | None]:
    """The belief of everything in the log, the one that is kept or a new one, and with `rows` what it was made from.
    The documents, the scores and the priors are of one state of the log, which the key names (D9). It is read again
    when the log moves meanwhile. Raises Moved."""
    for _ in range(pipeline.TRIES):
        pipeline.refresh(app)
        as_of, config = dict(app.store.as_of), settings(app)
        path, key = _path(app, full), _key(app, full, as_of, config)
        kept = _load(path, key) if path is not None else None
        if kept is not None and not rows:
            return kept.state(config), None
        seen, table = overview(app.store), price_tables.load(app.prices)
        held = gather(app, seen, {} if kept is None else kept.scores, table)
        others = [*bundle_entries(), *shared(app)] if kept is None else []
        # A prior is read from the log itself, and the prices from their file, which may be newer than the store.
        same = price_tables.digest(table) == as_of["prices"] and (kept is not None or app.log.stamp() == as_of["log"])
        if not (same and seen.as_of == as_of == app.store.as_of):
            continue
        if kept is None:
            kept = Kept(_assembled(*placed(held, others), key, config, full, table), held.scores)
            if path is not None:
                _keep(path, key, kept)
        return kept.state(config), held
    raise pipeline.Moved


def placed(held: Gathered, others: Sequence[tuple[str, dict[str, Any]]]) -> tuple[Gathered, list[tuple[str, dict]]]:
    """What the fit reads: the store's documents, each named by its place among them, and then the others, with what
    the fit is told of each run under that name. The fit is seeded by a hash of the names of its runs, so the store's
    ids would choose its draws. A store document of which a shipped or shared one is a copy keeps its id, by which the
    copy is known (`run_id_of`), and no name is one that another document has."""
    theirs = [d for _, d in others if isinstance(d, dict) and isinstance(d.get("run"), dict)]
    copies = {run_id_of(d) for d in theirs}
    kept = {str(d["run"]["id"]) for _, d in held.documents if run_id_of(d) in copies}
    taken = copies | kept | {str(d["run"].get("id")) for d in theirs}
    prefix = PLACE
    while any(f"{prefix}{i}" in taken for i in range(len(held.documents))):
        prefix += "-"
    names, documents = {}, []
    for place, (origin, document) in enumerate(held.documents):
        ident = str(document["run"]["id"])
        if ident not in kept:
            names[ident] = f"{prefix}{place}"
            document = {**document, "run": {**document["run"], "id": names[ident]}}
        documents.append((origin, document))
    told = replace(held, quality={names.get(i, i): v for i, v in held.quality.items()},
                   candidates={names.get(i, i): v for i, v in held.candidates.items()})
    return told, [*documents, *others]


def _assembled(held: Gathered, documents: Sequence[tuple[str, dict[str, Any]]], key: str, config: Mapping[str, Any],
               full: bool, prices: Any) -> beliefs.Assembled | None:
    """Today's fit of some documents. The quick fit is the quick one whatever the settings say (D14). The first document
    of an id is the one that is read."""
    paid: dict[str, Paid] = {}
    for _, document in documents:
        paid.setdefault(str(document["run"]["id"]), paid_for(document, prices))
    belief = config.get("belief") if isinstance(config.get("belief"), dict) else {}
    config = {**config, "belief": {**belief, "success_head": "sampled" if full else "eb"}}
    try:
        return beliefs.assemble(documents, fit_id=key, config=config, full=False, quality=held.quality,
                                candidates=held.candidates, paid=paid, now=newest(d for _, d in documents))
    except beliefs.NothingToFit:
        return None


def state_of(app: Any, full: bool = False) -> FitState:
    """The state of the belief of everything in the log."""
    return _read(app, full, rows=False)[0]


def _key(app: Any, full: bool, as_of: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    """What a fit depends on: the state of the store, and what the belief is made with."""
    made_with = {name: app.name_of(name) for name in ("scorer", "designer", "prior_source")}
    return short("fit-", {"as_of": answers.plain_as_of(as_of), "design": CANDIDATE_DESIGN_VERSION, "full": full,
                          "config": dict(config), "software": __version__, **made_with}, 24)


def _path(app: Any, full: bool) -> Path | None:
    """The file the belief is kept in. There is one for each kind, so what is kept does not grow with the log."""
    return None if app.home is None else Path(app.home) / "store" / "belief" / f"{'full' if full else 'quick'}.npz"


def _keep(path: Path, key: str, kept: Kept) -> None:
    """Keep a belief, written beside its file and renamed, since two processes may do so. One that cannot be written is
    not kept, and is made again when it is asked for."""
    scores = {ident: {"quality": {run: list(v) for run, v in s.quality.items()},
                      "warnings": [dict(w) for w in s.warnings]} for ident, s in kept.scores.items()}
    made = {} if kept.made is None else {"meta": kept.made.meta, "design": kept.made.design}
    text = json.dumps({"key": key, "scores": scores, **made}).encode("utf-8")
    data = io.BytesIO()
    np.savez(data, **({} if kept.made is None else kept.made.arrays), **{HELD: np.frombuffer(text, dtype=np.uint8)})
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f".{path.stem}-{uuid.uuid4().hex}.part")
        part.write_bytes(data.getvalue())
        os.replace(part, path)
    except OSError:
        pass


def _load(path: Path, key: str) -> Kept | None:
    """The belief that is kept, when it is the one asked for. A file that cannot be read is as none."""
    try:
        with np.load(path, allow_pickle=False) as found:
            arrays = {name: found[name] for name in found.files}
        said = json.loads(arrays.pop(HELD).tobytes().decode("utf-8"))
        if said["key"] != key:
            return None
        scores = {ident: ScoreResult({run: (v, sd) for run, (v, sd) in s["quality"].items()},
                                     warnings=tuple(s["warnings"])) for ident, s in said["scores"].items()}
        return Kept(beliefs.Assembled(said["meta"], said["design"], arrays) if "meta" in said else None, scores)
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile):
        return None


# What it is for.


def everything(app: Any, full: bool = False) -> Everything:
    """The belief of everything in the log. The full fit samples the chance that a run is accepted."""
    state, held = _read(app, full)
    keys = list(dict.fromkeys(held.keys.values()))
    tasks = list(dict.fromkeys(t for k in keys for t in held.own_tasks[k]))
    found = Experiment(id="", digest="", tasks=tuple(tasks), held_back=(), candidates=(),
                       goal=Goal("best_under_cost", "quality"), scoring=(), judges=(), budget={}, acceptance_rule={})
    design = Design(held.keys, tuple(held.listed), held.parts, merged=tuple(held.merged), cost_hints=held.cost_hints,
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
    """The task of a key by its id: the one its own runs were on, or runs of its experiment, or any run. Where runs say
    other things of one task, it is what most of them say, and of what as many say, the first in the order of what they
    say, as `_most` takes a configuration: a run's id does not choose. A task that no run was on is one that nothing is
    known of."""
    said: dict[tuple[str | None, str], Counter] = {}
    records: dict[str, Task] = {}
    for key, some in held.parsed.items():
        for run in some:
            text = json.dumps(run.task.to_dict(), sort_keys=True, separators=(",", ":"), default=repr)
            records.setdefault(text, run.task)
            for scope in dict.fromkeys((key, held.of_experiment.get(key), None)):
                said.setdefault((scope, run.task.id), Counter())[text] += 1
    known = {at: records[min(texts, key=lambda t: (-texts[t], t))] for at, texts in said.items()}

    def task_of(key: str, task: str) -> Task:
        for scope in (key, held.of_experiment.get(key), None):
            if (scope, task) in known:
                return known[scope, task]
        return known.setdefault((None, task), _bare(task).task)

    return task_of


def _notes(held: Gathered) -> list[str]:
    """The runs that the belief of everything does not use, and what it does not fit."""
    unread = ["this belief does not read every run: " + beliefs.dropped_text(dict(held.unread))] if held.unread else []
    return [*unread, *held.notes]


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
    return MainLiveBelief(state_of(app, full))
