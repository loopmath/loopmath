"""What the log says about one experiment: which runs count and as what, which are scored, what is taken and spent.

`classify` is the table of section 2 of `spec/log.md`. No station decides it again.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from . import readings as rd
from . import warnings
from .canon import short
from .cost import COST_KEY, run_usd
from .experiment import Experiment
from .lines import Line, line_id, line_time, overruled, taken_keys, was_asked
from .project import CHOSEN_KEY, LOG_KEY
from .times import order

Key = tuple[str, str, str]  # (arm, task, block), inside one experiment

TRIES = 3  # how often a key is tried before it stays failed

# How a run counts.
OWN, NOT_ASKED, EXTRA, UNDECLARED = "own", "not asked", "extra", "undeclared"
UNKNOWN_TASK, REPLACED, FAILED, NO_SCORE = "unknown task", "replaced", "failed", "no score"


@dataclass(frozen=True)
class Run:
    """The facts of one run that say how it counts. `pair` is None for a row with no block."""

    id: str
    arm: str
    task: str
    pair: str | None
    at: str | None = None
    status: str = "done"
    chosen: Mapping[str, Any] | None = None
    replaces: str | None = None
    usd: float | None = None
    usd_source: str | None = None  # `paid`, or `worked_out` from tokens
    usd_prices: str | None = None  # the digest of the price table that dollars were worked out with

    @property
    def key(self) -> Key:
        """The run's key. A run with no block is a block of its own."""
        return (self.arm, self.task, self.pair or f"{self.task}@{self.id}")


@dataclass(frozen=True)
class Counted:
    """How a run counts: whether the belief uses it, under which words, and the block it fills, if any."""

    used: bool
    counts: tuple[str, ...]
    block: str | None = None


def fact(line: Line, replaces: bool = True) -> Run:
    """The facts of a run line of an experiment. `replaces` is whether the line's own `replaces` holds."""
    return Run(line_id(line), line["arm"], line["task_id"], line.get("pair") or None, line_time(line),
               line.get("status") or "done", line.get("chosen"), line.get("replaces") if replaces else None)


def fact_of(document: Mapping[str, Any]) -> Run:
    """The facts of a run's document."""
    ext = document["run"]["ext"]
    log = ext[LOG_KEY]
    usd, source = run_usd(document)
    table = ext[COST_KEY].get("prices") if usd is not None else None
    return Run(log["run"], log["arm"], log["task"], log.get("pair"), log.get("at"), log.get("status") or "done",
               ext.get(CHOSEN_KEY), log.get("replaces"), usd, source, table)


@dataclass
class Takes:
    """What takes hold: the runs handed out for each key by the takes that hold it, every key any take ever named, and
    the keys two takes named at once."""

    held: dict[Key, list[str]] = field(default_factory=dict)
    ever: set[Key] = field(default_factory=set)
    twice: list[tuple[Key, str, str]] = field(default_factory=list)  # (key, the take that holds it, the other)

    @property
    def runs(self) -> set[str]:
        """The ids of the runs that the holding takes handed out."""
        return {run for several in self.held.values() for run in several}


def takes_of(decisions: Sequence[Line]) -> Takes:
    """The takes of one experiment. Of two takes of one try of a key, the earlier holds it. An overruled take holds
    nothing."""
    out, gone = Takes(), overruled(decisions)
    holder: dict[tuple[Key, str | None], str] = {}
    for line in sorted(decisions, key=lambda d: order(d["at"], d["id"])):
        if line["did"] != "take":
            continue
        for (_, *parts), run in zip(taken_keys(line), line["runs"]):
            key: Key = (parts[0], parts[1], parts[2])
            out.ever.add(key)
            if line["id"] in gone:
                continue
            tried = (key, run.get("replaces"))  # a retry names the failed run it replaces
            if tried in holder:
                out.twice.append((key, holder[tried], line["id"]))
            else:
                holder[tried] = line["id"]
                out.held.setdefault(key, []).append(run["id"])
    return out


def is_asked(run: Run, takes: Takes) -> bool:
    """Whether a run was asked for."""
    return was_asked(run.chosen, run.key in takes.ever)


def classify(runs: Iterable[Run], experiment: Experiment, takes: Takes) -> dict[str, Counted]:
    """How each run of an experiment counts, by run id."""
    ordered = sorted(runs, key=lambda r: order(r.at, r.id))
    by_id = {r.id: r for r in ordered}
    replaced = {r.replaces for r in ordered if r.replaces in by_id}
    known = set(experiment.tasks) | set(experiment.held_back)
    names = set(experiment.names)
    handed = takes.runs
    out: dict[str, Counted] = {}
    filling: dict[Key, list[Run]] = {}
    for run in ordered:
        listed = run.arm in names
        more = (UNDECLARED, NOT_ASKED) if not listed else () if is_asked(run, takes) else (NOT_ASKED,)
        if run.task not in known:
            out[run.id] = Counted(False, (UNKNOWN_TASK, *more))
        elif run.id in replaced or run.status == "failed":
            out[run.id] = Counted(False, (REPLACED if run.id in replaced else FAILED, *more))
        elif not listed:
            out[run.id] = Counted(True, more)
        else:
            filling.setdefault(run.key, []).append(run)
    for key, several in filling.items():
        several.sort(key=lambda r: (r.id not in handed, not is_asked(r, takes), order(r.at, r.id)))
        first = several[0]
        out[first.id] = Counted(True, (OWN,) if is_asked(first, takes) else (OWN, NOT_ASKED), key[2])
        for other in several[1:]:
            out[other.id] = Counted(True, (EXTRA, NOT_ASKED))
    return out


@dataclass
class Spent:
    """What an experiment spent so far. `unknown` counts the runs whose dollars are not known."""

    runs_usd: float = 0.0
    judging_usd: float = 0.0
    unknown: int = 0

    @property
    def usd(self) -> float:
        """The dollars on runs and on judging."""
        return self.runs_usd + self.judging_usd


def spent(documents: Iterable[Mapping[str, Any]], experiment: Experiment | None) -> Spent:
    """What some runs cost, and what judging them cost. Every reading with a price counts once, a replaced one and a
    repeat too, but not one of a judge study, which the study paid for. A person's minutes cost what the experiment says
    a minute costs."""
    runs, judging, unknown = [], [], 0
    minute = (experiment.usd_per_minute if experiment is not None else None) or 0.0
    seen: set[tuple[str, str]] = set()
    for document in documents:
        usd = run_usd(document)[0]
        unknown += usd is None
        runs.append(usd or 0.0)
        for reading in readings_of(document):
            price = reading.get("cost")
            at = (reading["run"], reading["id"])
            if at in seen or reading.get("study") or not isinstance(price, Mapping):
                continue
            seen.add(at)
            judging.append(float(price.get("usd") or 0.0) + minute * float(price.get("minutes") or 0.0))
    return Spent(math.fsum(runs), math.fsum(judging), unknown)


def readings_of(document: Mapping[str, Any], experiment: Experiment | None = None) -> list[rd.Reading]:
    """The readings a document holds: those that were folded in, and the judges' scores of an attached document."""
    run = document["run"]
    found = (rd.from_signal(s, run["ext"][LOG_KEY]["run"], experiment) for s in run.get("signals") or [])
    return [r for r in found if r is not None]


@dataclass
class LoopState:
    """The state of one experiment, made from its documents and decisions alone."""

    experiment: str
    as_of: dict[str, Any]
    runs: dict[str, Run] = field(default_factory=dict)  # by run id
    documents: dict[str, Mapping[str, Any]] = field(default_factory=dict)  # by run id
    keys: dict[Key, list[str]] = field(default_factory=dict)  # every run of a key, by time then id
    filler: dict[Key, str] = field(default_factory=dict)  # the run that fills a key
    counted: dict[str, Counted] = field(default_factory=dict)
    used: list[dict[str, Any]] = field(default_factory=list)  # what `readings.select` kept
    skipped: list[dict[str, Any]] = field(default_factory=list)
    scored: frozenset[str] = frozenset()
    no_score: frozenset[str] = frozenset()
    takes: Takes = field(default_factory=Takes)
    decisions: list[Line] = field(default_factory=list)
    decision: Line | None = None  # the adopt or keep in force, if any
    spent: Spent = field(default_factory=Spent)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    rows: list[RunRow] | None = None  # the scored runs as the engine takes them, set by a look. None: nothing scored it

    def count(self, word: str) -> int:
        """How many runs count under a word."""
        return sum(word in c.counts for c in self.counted.values()) if word != NO_SCORE else len(self.no_score)

    def failures(self, key: Key) -> list[str]:
        """The runs of a key that failed, the latest last."""
        return [r for r in self.keys.get(key, ()) if self.runs[r].status == "failed"]

    def status(self, key: Key) -> str:
        """`filled`, `failed` (tried as often as it is tried), `taken` or `open`."""
        if key in self.filler:
            return "filled"
        if len(self.failures(key)) >= TRIES:
            return "failed"
        return "taken" if any(run not in self.runs for run in self.takes.held.get(key, ())) else "open"

    def waiting(self) -> list[str]:
        """The runs that fill a key and are not scored yet: what `next` waits for."""
        return sorted(r for r in self.filler.values() if r not in self.scored and r not in self.no_score)

    def outstanding(self) -> list[Key]:
        """The keys that were taken and have no run yet."""
        return sorted(k for k in self.takes.held if self.status(k) == "taken")

    def made(self) -> int:
        """How many runs of the planned size are made or handed out: the runs on keys of listed candidates, failed
        and replaced ones too, and the keys that are taken."""
        made = [c.counts for c in self.counted.values() if UNDECLARED not in c.counts]
        return sum(any(w in c for w in (OWN, REPLACED, FAILED)) for c in made) + len(self.outstanding())


def loop_state(store: Any, experiment: Experiment) -> LoopState:
    """The state of an experiment, from a store that is fresh."""
    documents = list(store.runs(experiment.id))
    decisions = list(store.decisions(experiment.id))
    state = LoopState(experiment.id, dict(store.as_of), decisions=decisions, takes=takes_of(decisions))
    for document in documents:
        run = fact_of(document)
        state.runs[run.id], state.documents[run.id] = run, document
    ordered = sorted(state.runs.values(), key=lambda r: order(r.at, r.id))
    for run in ordered:
        state.keys.setdefault(run.key, []).append(run.id)
    state.counted = classify(ordered, experiment, state.takes)
    state.filler = {state.runs[r].key: r for r, c in state.counted.items() if OWN in c.counts}
    readings = [r for run in ordered for r in readings_of(state.documents[run.id], experiment)]
    state.used, state.skipped = rd.select(readings, experiment)
    state.scored = frozenset(u["run"] for u in state.used)
    state.no_score = _no_score(state, readings, experiment)
    state.decision = _in_force(decisions)
    state.spent = spent(documents, experiment)
    state.warnings = _warnings(state, experiment)
    return state


def _no_score(state: LoopState, readings: Iterable[rd.Reading], experiment: Experiment) -> frozenset[str]:
    """The runs on which every listed judge gave null."""
    null: dict[str, set[str]] = {}
    for item in state.skipped:
        if item["why"] == rd.NULL:
            null.setdefault(item["run"], set()).add(item["judge"])
    judges = {j.id for j in experiment.judges}
    return frozenset(run for run, gave in null.items() if gave >= judges and run not in state.scored)


def _in_force(decisions: Sequence[Line]) -> Line | None:
    gone = overruled(decisions)
    live = [d for d in decisions if d["did"] in ("adopt", "keep") and d["id"] not in gone]
    return max(live, key=lambda d: order(d["at"], d["id"])) if live else None


def not_asked_warning(state: LoopState, experiment: Experiment, used: int) -> dict[str, Any]:
    """The warning about the runs nobody asked for: how many the log holds, and how many of them the belief uses. A
    failed or replaced one, one on a task that is not listed and one with no quality are held and not used."""
    return warnings.make("run_not_asked", count=state.count(NOT_ASKED), used=used, experiment=experiment.id)


def _warnings(state: LoopState, experiment: Experiment) -> list[dict[str, Any]]:
    out = list(experiment.problems)
    if state.count(NOT_ASKED):
        scored = sum(c.used and NOT_ASKED in c.counts and r in state.scored for r, c in state.counted.items())
        out.append(not_asked_warning(state, experiment, scored))
    for ident, counted in sorted(state.counted.items()):
        run = state.runs[ident]
        if UNDECLARED in counted.counts:
            out.append(warnings.make("candidate_not_listed", run=ident, candidate=run.arm, experiment=experiment.id))
        if UNKNOWN_TASK in counted.counts:
            out.append(warnings.make("task_not_listed", run=ident, task=run.task, experiment=experiment.id))
    for key, holder, other in state.takes.twice:
        out.append(warnings.make("key_taken_twice", arm=key[0], task=key[1], pair=key[2], holder=holder, other=other))
    if state.no_score:
        out.append(warnings.make("no_score", count=len(state.no_score)))
    for ident, document in sorted(state.documents.items()):
        text = document["run"]["ext"][LOG_KEY].get("harness")
        if text is not None:
            out.append(warnings.make("harness_text", run=ident, harness=text))
    if experiment.goal.reads_cost:
        for name in experiment.names:
            missing = sum(1 for r in state.filler.values() if state.runs[r].arm == name and state.runs[r].usd is None)
            if missing:
                out.append(warnings.make("cost_missing", count=missing, candidate=name))
    return warnings.unique(out + rd.skipped_warnings(state.skipped, state.used))


@dataclass
class Overview:
    """The state of everything in the log, for an answer about no one experiment."""

    as_of: dict[str, Any]
    experiments: list[Experiment] = field(default_factory=list)
    states: dict[str, LoopState] = field(default_factory=dict)  # by experiment id
    others: list[Mapping[str, Any]] = field(default_factory=list)  # the documents of runs of no experiment
    decisions: list[Line] = field(default_factory=list)
    spent: Spent = field(default_factory=Spent)
    warnings: list[dict[str, Any]] = field(default_factory=list)


def overview(store: Any) -> Overview:
    """The state of everything in a store that is fresh."""
    found = sorted(store.experiments(), key=lambda e: e.id)
    states = {e.id: loop_state(store, e) for e in found}
    others = [d for d in store.runs(None) if d["run"].get("ext", {}).get(LOG_KEY, {}).get("experiment") is None]
    own = [s.spent for s in states.values()] + [spent(others, None)]
    total = Spent(math.fsum(s.runs_usd for s in own), math.fsum(s.judging_usd for s in own),
                  sum(s.unknown for s in own))
    decisions = sorted(store.decisions(None), key=lambda d: order(d["at"], d["id"]))
    return Overview(dict(store.as_of), found, states, others, decisions, total,
                    warnings.unique([*store.report(), *(w for s in states.values() for w in s.warnings)]))


# The list of runs for the engine.

# A quality this close to 0 or 1 is on the end. The scorer puts such a quality on the end, so that the last digits of
# a fit do not make a pass into a score in between, and an engine that reads pass or fail apart from a score in
# between reads it as one. Both read this number, so that they cut at one place.
ON_THE_END = 1e-9


@dataclass(frozen=True)
class RunRow:
    """One run as the engine takes it. `block` is None for a run that fills no key. `at` is the time of the run as the
    log has it, or None. `usd_source` says whether the dollars were `paid` or `worked_out` from tokens, and
    `usd_prices` is the digest of the price table that worked out dollars were worked out with. Dollars that were
    paid name no table: they are what was paid, whatever the prices are now."""

    run: str
    key: str
    task: str
    quality: float
    quality_sd: float
    usd: float | None
    block: str | None
    asked: bool
    chosen: Mapping[str, Any] | None = None
    at: str | None = None
    usd_source: str | None = None
    usd_prices: str | None = None
    direct_outcome: bool = False


def run_rows(state: LoopState, result: Any, design: Any, experiment: Experiment) -> list[RunRow]:
    """One row per run the belief uses and that has a quality, by run id. Under the goal `cost_per_accepted` the
    quality is 1 for a run that is accepted and 0 for one that is not."""
    out = []
    direct = {r["run"] for r in state.used if r.get("origin") == rd.DIRECT_OUTCOME}
    for ident, counted in sorted(state.counted.items()):
        if not counted.used or ident not in result.quality:
            continue
        run = state.runs[ident]
        value, sd = result.quality[ident]
        if experiment.goal.kind == "cost_per_accepted":
            value, sd = float(value >= experiment.goal.accept_at - 1e-12), 0.0
        out.append(RunRow(ident, design.key_of(run.arm), run.task, value, sd, run.usd, counted.block,
                          NOT_ASKED not in counted.counts, run.chosen, run.at, run.usd_source, run.usd_prices,
                          direct_outcome=ident in direct))
    return out


# Handing out work.


def handout_id(experiment: str, key: Key, tries: int, salt: str | None = None) -> str:
    """The id of a run that is handed out: `run_` and 12 hex characters. It does not show the candidate. `salt` is the
    id of the take line, so two machines that take the same key hand out two runs."""
    said = [experiment, *key, tries] + ([salt] if salt is not None else [])
    return short("run_", said)


def block_name(task: str, j: int) -> str:
    """The name of a block: the task and the number of the repeat, from 1."""
    return f"{task}#{j}"


def run_config(experiment: Experiment, arm: str) -> dict[str, Any]:
    """Every part a run of the candidate runs with: the base's parts, with the candidate's in their place. A candidate
    that lists no parts is a config of its own, `{}`, and so is the base when it lists none."""
    candidate = experiment.candidate(arm)
    if candidate is None or not candidate.parts:
        return {}
    base = experiment.candidate(experiment.base) if experiment.base is not None else None
    return {**(base.parts if base is not None else {}), **candidate.parts}


def hand_out(experiment: Experiment, state: LoopState, key: Key, *, purpose: str = "search",
             chosen: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The run that an answer hands out for an open key, with the members a row copies."""
    arm, task, pair = key
    failed = [r for r in state.failures(key) if REPLACED not in state.counted[r].counts]
    tries = len(state.keys.get(key, ())) + 1
    candidate = experiment.candidate(arm)
    return {"id": handout_id(experiment.id, key, tries), "experiment": experiment.id, "task_id": task, "arm": arm,
            "parts": dict(candidate.parts) if candidate else {}, "config": run_config(experiment, arm),
            "pair": pair, "purpose": purpose,
            "chosen": dict(chosen) if chosen is not None else {"by": "plan", "p": None, "predicted": None},
            "replaces": failed[-1] if failed else None,
            "judges": [j.id for j in experiment.judges if j.by != "person"],
            "person": any(j.by == "person" for j in experiment.judges)}


def open_blocks(experiment: Experiment, state: LoopState, tasks: Sequence[str], count: int,
                names: Sequence[str] | None = None) -> list[list[Key]]:
    """The keys still open in the first `count` blocks of each task, block by block: every task's first block, then
    every task's second. A block with no open key is left out."""
    out = []
    for j in range(1, count + 1):
        for task in tasks:
            keys = [(name, task, block_name(task, j)) for name in (names or experiment.names)]
            still = [k for k in keys if state.status(k) == "open"]
            if still:
                out.append(still)
    return out
