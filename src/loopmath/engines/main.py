"""Today's main belief (`loopmath.belief`) behind the `Engine` interface.

`MainEngine` is the belief of one experiment, and its own factory. It makes an OCP document of every row it is given, by
the one conversion of `contracts.project`, and fits them by today's fit. A run's quality is the scorer's; no judge fit
is made here. A candidate is in the fit by its nodes: one per part, or one of its own name when it has no parts (D3).

`Everything` is the same belief of everything in the log (`main_fit.everything`), for `describe` with no experiment.

The fit takes its runs in an order made from what it is told of them (`told`), and each document is named by its place
in that order. A run's id reaches neither the order nor the fit, whose seed is a hash of the names of its runs: the same
evidence under other ids gives the same belief to the bit (plan 02, section 6.3, check 9).
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import datetime
from statistics import NormalDist
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..belief.design import candidate_nodes, parse_run, part_node
from ..belief.fit import MIN_SCORE_RUNS, NothingToFit, RunQuality, assemble
from ..belief.state import FitState
from ..contracts.canon import canonical
from ..contracts.experiment import Experiment
from ..contracts.interfaces import Design
from ..contracts.project import project_run
from ..contracts.state import RunRow
from ..contracts.times import START, instant
from ..contracts.values import same_json
from ..harness_runs.rows import SCHEMA as ROW_SCHEMA
from .main_reads import Cost, Pair, Quality, Reads, Subject, empty_state

USER = "user"  # the source of the store's documents
LEVEL = 0.9  # of the interval of a part's effect
DRAWS = 1000  # that it is read from
PLACE = "fit-"  # the name of a run's document in the fit: this and its place in the fit's order


class MainEngine:
    """The belief of one experiment. The class is the factory."""

    name = "main"
    fit_kind = "quick"

    def __init__(self, experiment: Experiment, design: Design, statements: Sequence[Mapping[str, Any]] = (),
                 prices: Any = None) -> None:
        self.experiment, self.design, self.prices = experiment, design, prices
        self.keys = list(dict.fromkeys(design.keys.values()))
        self.tasks = [*experiment.tasks, *experiment.held_back]
        self._at = {k: i for i, k in enumerate(self.keys)}
        self._statements = list(statements)
        self._rows: dict[str, RunRow] = {}
        self._held: Reads | None = None

    def add(self, rows: Sequence[RunRow]) -> None:
        """Take more runs."""
        for row in rows:
            if row.key not in self._at or row.task not in self.tasks:
                raise ValueError(f"run {row.run!r}: key {row.key!r} or task {row.task!r} is not in the design")
            if not 0.0 <= row.quality <= 1.0:
                raise ValueError(f"run {row.run!r}: a quality of {row.quality!r} is not from 0 to 1")
            if not 0.0 <= row.quality_sd < math.inf:
                raise ValueError(f"run {row.run!r}: {row.quality_sd!r} is no sd of a quality")
            if row.usd is not None and not 0.0 <= row.usd < math.inf:
                raise ValueError(f"run {row.run!r}: {row.usd!r} is no amount of dollars")
        for row in rows:
            self._rows.setdefault(row.run, row)
        self._held = None

    # The fit.

    def _reads(self) -> Reads:
        if self._held is None:
            self._held = self._fit(list(self._rows.values()))
        return self._held

    def _document(self, run: str, key: str, task: str, usd: float | None) -> dict[str, Any]:
        """The document of a run of a key, as far as a row tells."""
        line: dict[str, Any] = {"schema": ROW_SCHEMA, "id": run, "experiment": self.experiment.id, "task_id": task,
                                "arm": next(iter(self.design.names_of(key)), key)}
        if usd is not None:
            line["cost"] = {"usd": usd}
        return project_run(line, self.experiment, (), self.prices)

    def _fit(self, rows: Sequence[RunRow]) -> Reads:
        """The belief of some runs, taken in the order `told` gives, each under the name of its place."""
        nodes = {k: candidate_nodes(k, self.design.parts.get(k)) for k in self.keys}
        goal = self.experiment.goal
        passes = goal.kind == "cost_per_accepted"  # each quality is 0 or 1, and means accepted
        like = {t: parse_run(self._document("run", self.keys[0], t, None), origin=USER) for t in self.tasks} \
            if self.keys else {}
        subjects = {k: Subject(pr.config, nodes[k], None if passes else goal.score, pr.factors, pr.flow)
                    for k in self.keys for pr in list(like.values())[:1]}
        documents, quality, candidates = [], {}, {}
        for place, row in enumerate(sorted(rows, key=told)):
            document = self._document(f"{PLACE}{place}", row.key, row.task, row.usd)
            ident = document["run"]["id"]
            documents.append((USER, document))
            candidates[ident] = nodes[row.key]
            quality[ident] = said_of(goal, row.quality)
        state = fitted(documents, quality, candidates, now=instant(self.experiment.at))
        return Reads(state, subjects, lambda key, task: like[task].task)

    # The thin part: quality.

    def _weights(self, keys: Sequence[Any], tasks: Sequence[str] | None, owner: Callable[[Any], str] = str
                 ) -> tuple[list[Pair], np.ndarray]:
        """Pairs of a key and a task, and the weights (K, pairs) with which they make the mean quality of each key."""
        pairs: dict[Pair, int] = {}
        entries = []
        for i, key in enumerate(keys):
            some = self._tasks_of(owner(key)) if tasks is None else list(tasks)
            weights = [self._weight(owner(key), t) for t in some]
            total = math.fsum(weights)
            entries += [(i, pairs.setdefault((key, t), len(pairs)), w / total) for t, w in zip(some, weights)]
        out = np.zeros((len(keys), len(pairs)))
        for i, j, w in entries:
            out[i, j] += w
        return list(pairs), out

    def _tasks_of(self, key: str) -> Sequence[str]:
        """The tasks over which the quality of a key is meant."""
        return self.experiment.tasks

    def _weight(self, key: str, task: str) -> float:
        """The weight of a task in it."""
        return self.experiment.weight(task)

    def _quality(self, keys: Sequence[Any], tasks: Sequence[str] | None, also: Sequence[Pair] = (),
                 reads: Reads | None = None, owner: Callable[[Any], str] = str) -> tuple[Quality, np.ndarray]:
        """The quality of the pairs that some keys' mean qualities are made of, and of some more, with the weights.
        `reads` has subjects of other names, each with the tasks of the key that owns it."""
        pairs, weights = self._weights(keys, tasks, owner)
        held = (reads or self._reads()).quality([*pairs, *also])
        out = np.zeros((len(keys), len(held.at)))
        out[:, [held.at[p] for p in pairs]] = weights
        return held, out

    def q(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> np.ndarray:
        """The mean quality of each key."""
        held, weights = self._quality(keys, tasks)
        return weights @ held.mean

    def normal(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The joint normal of the keys' mean quality."""
        held, weights = self._quality(keys, tasks)
        return weights @ held.mean, held.covariance(weights)

    def by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The quality of each key on each task."""
        held = self._reads().quality([(k, t) for k in keys for t in tasks])
        at, shape = [held.at[k, t] for k in keys for t in tasks], (len(keys), len(tasks))
        return held.mean[at].reshape(shape), held.sd[at].reshape(shape)

    def draws(self, keys: Sequence[str], n: int, rng: Any,
              tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Joint draws of quality and of the mean cost of a run."""
        held, weights = self._quality(keys, tasks)
        q = held.draws(weights, n, rng)
        cost, weights = self._cost(keys, tasks)
        return q, cost.draws(weights, n, rng) * self._share(keys)

    # The thin part: cost. A key has cost evidence when a run of its own has dollars (contracts 3.6, D7).

    def _share(self, keys: Sequence[str]) -> np.ndarray:
        """Of each key's runs with dollars, the share that cost something. NaN for a key with no cost evidence."""
        out = np.full(len(keys), np.nan)
        for i, key in enumerate(keys):
            usd = [r.usd for r in self._rows.values() if r.key == key and r.usd is not None]
            if usd and self.support(key)["own_priced_runs"]:
                out[i] = sum(u > 0 for u in usd) / len(usd)
        return out

    def _cost(self, keys: Sequence[str], tasks: Sequence[str] | None) -> tuple[Cost, np.ndarray]:
        """The dollars of the pairs that some keys' mean costs are made of, with the weights."""
        pairs, weights = self._weights(keys, tasks)
        held = self._reads().cost(pairs)
        out = np.zeros((len(keys), len(held.at)))
        out[:, [held.at[p] for p in pairs]] = weights
        return held, out

    def c(self, keys: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key."""
        held, weights = self._cost(keys, None)
        return (weights @ held.mean()) * self._share(keys)

    def c_interval(self, keys: Sequence[str], level: float) -> tuple[np.ndarray, np.ndarray]:
        """The interval of that mean cost, of a log normal with its mean and variance. It holds the mean."""
        held, weights = self._cost(keys, None)
        mean, sd = self.c(keys), held.spread(weights)
        z = NormalDist().inv_cdf((1 + level) / 2)
        lo, hi = (mean * np.exp(-sd ** 2 / 2 + side * z * sd) for side in (-1, 1))
        return np.minimum(lo, mean), np.maximum(hi, mean)

    def plan_price(self, keys: Sequence[str], *, fallback: bool = True) -> list[float | None]:
        """What a run of each key is planned to cost."""
        known: dict[str, float] = {}
        for key, mean in zip(self.keys, self.c(self.keys)):
            hints = [self.design.cost_hints[n] for n in (key, *self.design.names_of(key))
                     if n in self.design.cost_hints]
            if not math.isnan(mean):
                known[key] = float(mean)
            elif hints:
                known[key] = float(hints[0])
        if not fallback:
            return [known.get(k) for k in keys]
        listed = [known[k] for k in self.keys if k in known and k in self.design.listed]
        other = math.fsum(listed) / len(listed) if listed else None
        return [known.get(k, other) for k in keys]

    # The thin part: what the belief rests on.

    def runs(self, key: str, task: str) -> int:
        """How many runs of a key are on a task."""
        return sum(r.key == key and r.task == task for r in self._rows.values())

    def support(self, key: str) -> dict[str, Any]:
        """What stands behind a key."""
        own = [r for r in self._rows.values() if r.key == key and r.block is not None]
        parts = dict(self.design.parts.get(key) or {})
        near = {k for k, held in self.design.parts.items() if k != key and
                any(p in parts and same_json(parts[p], v) for p, v in held.items())}
        return {"own_runs": len(own), "own_priced_runs": sum(r.usd is not None for r in own),
                "part_runs": sum(r.key in near for r in self._rows.values()),
                "prior_only": not any(r.key == key for r in self._rows.values())}

    def misfit(self, key: str) -> str | None:
        """This belief has no check of a key."""
        return "not checked"

    def notes(self) -> list[str]:
        """What was given and is not used."""
        out = []
        if self._statements:
            out.append(f"{len(self._statements)} stated priors were not used: this belief does not take them")
        few = len(self._rows)
        if self.experiment.goal.kind != "cost_per_accepted" and 0 < few < MIN_SCORE_RUNS:
            out.append(f"{few} scored runs were not used for quality: this belief reads a score from "
                       f"{MIN_SCORE_RUNS} runs on")
        return out + not_fitted(self.design)

    # The full part.

    def c_by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key on each task."""
        held = self._reads().cost([(k, t) for k in keys for t in tasks])
        mean = held.mean()
        at = [held.at[k, t] for k in keys for t in tasks]
        return mean[at].reshape(len(keys), len(tasks)) * self._share(keys)[:, None]

    def lookahead(self, key: str, tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """One more run of a key on each of some tasks, all together."""
        return self._after(key, [(key, t) for t in tasks])

    def lookahead_pairs(self, pairs: Sequence[Pair]) -> tuple[np.ndarray, np.ndarray]:
        """The same for single runs."""
        each = [self._after(key, [(key, task)]) for key, task in pairs]
        shape = (len(pairs), len(self.keys))
        return np.array([s for s, _ in each]).reshape(shape), np.array([v for _, v in each]).reshape(shape)

    def _after(self, key: str, pairs: Sequence[Pair]) -> tuple[np.ndarray, np.ndarray]:
        held, weights = self._quality(self.keys, None, pairs)
        moved, s = held.moved(weights, pairs), self._at[key]
        size = math.sqrt(max(0.0, moved[s, s]))
        return (moved[:, s] / size if size else np.zeros(len(self.keys))), \
            np.diag(self.normal(self.keys)[1]) - np.diag(moved)

    def lookahead_block(self, pairs: Sequence[Pair], keys: Sequence[str]) -> np.ndarray:
        """The covariance of the keys' mean quality after one run on every pair of a block, together."""
        held, weights = self._quality(keys, None, pairs)
        _, cov = self.normal(keys)
        return cov - held.moved(weights, pairs) if pairs else cov

    def effects(self) -> list[dict[str, Any]]:
        """Each part's effect on quality, all else equal: that of its value, less the mean of those of the other listed
        keys. A part that every listed key has the same has none, and neither has one that the design merged with
        another part (`notes`)."""
        held, keys = self.design.parts, [k for k in self.keys if k in self.design.listed]
        merged = {p for some in merged_parts(self.design) for p in some}
        out = []
        for part in sorted({p for k in keys for p in held.get(k) or ()} - merged):
            nodes = {k: part_node(part, held[k][part]) if part in (held.get(k) or ()) else "" for k in keys}
            if len(set(nodes.values())) > 1:
                out += self._effects_of(part, nodes)
        return out

    def _effects_of(self, part: str, nodes: Mapping[str, str]) -> list[dict[str, Any]]:
        """The effects of a part's values, by the node that each listed key has of it, or none. They are read with the
        other parts of every key that has some, each on its own score and its own tasks, as the differences of qualities
        that are drawn together. Keys that are alike in all of that are read once, and nothing depends on what a key is
        called, nor on the ids of its runs: the groups of alike keys, which take the draws in their order, are in the
        order of what makes them alike, then of their runs, then of the runs of every key of their flow by its part
        values (`_runs_of`), since the flow's fit reads those too, and only then of their flow, which for the keys of an
        experiment is its name."""
        reads, held = self._reads(), self.design.parts
        rest = {k: tuple(sorted(part_node(p, v) for p, v in held[k].items() if p != part))
                for k in nodes if held.get(k)}
        alike: dict[tuple[str, str], list[str]] = {}
        for key, some in rest.items():
            subject, tasks = reads.subjects[key], [(self._weight(key, t), reads.task_of(key, t))
                                                   for t in self._tasks_of(key)]
            same = (some, subject.head, subject.config.id, subject.factors,
                    [(w, reads.state.task_terms(t), reads.state.effort_for(t)) for w, t in tasks])
            alike.setdefault((repr(same), subject.flow or ""), []).append(key)
        runs, flows = self._runs_of(), {}
        for key, subject in reads.subjects.items():
            values = tuple(sorted(part_node(p, v) for p, v in (held.get(key) or {}).items()))
            flows.setdefault(subject.flow or "", []).append((values, runs.get(key, [])))
        order = {name: (name[0], sorted(r for k in keys for r in runs.get(k, [])), sorted(flows.get(name[1], [])),
                        name[1]) for name, keys in alike.items()}
        like = [alike[name] for name in sorted(alike, key=order.__getitem__)]
        asked = [(i, n) for i in range(len(like)) for n in sorted(set(nodes.values()))]
        as_if = Reads(reads.state, {(i, n): replace(reads.subjects[like[i][0]],
                                                    nodes=tuple(sorted({*rest[like[i][0]], n} - {""})))
                                    for i, n in asked}, lambda name, task: reads.task_of(like[name[0]][0], task))
        found, weights = self._quality(asked, None, reads=as_if, owner=lambda name: like[name[0]][0])
        mean, drawn = weights @ found.mean, found.draws(weights, DRAWS, np.random.default_rng(0), True)
        out = []
        for node in sorted(set(nodes.values()) - {""}):
            value = next(held[k][part] for k, n in nodes.items() if n == node)
            against = [n for n in nodes.values() if n != node]
            by = np.array([len(like[i]) / len(rest) * (1.0 if n == node else -against.count(n) / len(against))
                           for i, n in asked])
            effect, each = float(by @ mean), drawn @ by
            lo, hi = (float(x) for x in np.quantile(each, [(1 - LEVEL) / 2, (1 + LEVEL) / 2]))
            out.append({"part": part, "value": value if isinstance(value, str) else canonical(value),
                        "effect": effect, "sd": float(each.std()), "lo": min(lo, effect), "hi": max(hi, effect)})
        return out

    def _runs_of(self) -> dict[str, list[tuple[Any, ...]]]:
        """The runs of each key, each by what the fit is told of it but its key and id, in that order."""
        out: dict[str, list[tuple[Any, ...]]] = {}
        for row in self._rows.values():
            out.setdefault(row.key, []).append(told(row)[1:-1])
        return {key: sorted(some) for key, some in out.items()}


class Everything(MainEngine):
    """The belief of everything in a log. Its keys are the candidates of every experiment, as `<experiment>/<key>`, and
    the configurations of the runs of no experiment, by their ids. The quality of a key is meant over the search tasks
    of its experiment, and that of a configuration over the tasks it was run on."""

    def __init__(self, reads: Reads, experiment: Experiment, design: Design, rows: Sequence[RunRow],
                 own_tasks: Mapping[str, Sequence[str]], weights: Mapping[Pair, float], notes: Sequence[str] = (),
                 fit_kind: str = "quick") -> None:
        super().__init__(experiment, design)
        self._held, self._own, self._by_pair, self._said = reads, own_tasks, weights, list(notes)
        self._rows = {r.run: r for r in rows}
        self.fit_kind = fit_kind

    def add(self, rows: Sequence[RunRow]) -> None:
        """It is of the whole log already."""
        raise ValueError("the belief of everything takes no more runs: it is made of the whole log")

    def _tasks_of(self, key: str) -> Sequence[str]:
        return self._own[key]

    def _weight(self, key: str, task: str) -> float:
        return self._by_pair.get((key, task), 1.0)

    def notes(self) -> list[str]:
        """What the fit has to say."""
        return list(self._said)


def told(row: RunRow) -> tuple[Any, ...]:
    """The place of a run in the fit: by what the fit is told of it, its key, its task, its quality and its dollars,
    and by its id only last. The fit sums in that order, and a sum in floats depends on its order a little. Runs that
    are the same in what the fit is told make the same document, so their ids cannot move the fit. Nothing else of a
    row is read here: a block name or a member of `chosen` may hold a run id."""
    return row.key, row.task, number(row.quality), number(row.usd), row.run


def number(value: Any) -> tuple[bool, float]:
    """A number to order by. None and NaN, which compare with nothing, are after every number and alike."""
    known = isinstance(value, (int, float)) and not math.isnan(value)
    return not known, float(value) if known else 0.0


def said_of(goal: Any, quality: float | None) -> RunQuality:
    """What the fit is told of a run's quality. Under `cost_per_accepted` it is 1 for a run that is accepted and 0 for
    one that is not, and no score."""
    if goal.kind == "cost_per_accepted":
        return RunQuality(goal.score, None, None if quality is None else quality >= 0.5)
    accepted = None if quality is None or goal.accept_at is None else quality >= goal.accept_at - 1e-12
    return RunQuality(goal.score, quality, accepted)


def fitted(documents: Sequence[tuple[str, dict]], quality: Mapping[str, RunQuality],
           candidates: Mapping[str, tuple[str, ...]], *, now: datetime | None,
           config: Mapping[str, Any] | None = None) -> FitState:
    """The state of the belief of some documents, each with its source. With nothing to fit it stands at its priors."""
    try:
        return assemble(documents, fit_id="main", config=config, now=now or datetime.fromisoformat(START),
                        quality=quality, candidates=candidates).state()
    except NothingToFit:
        return empty_state(config)


def merged_parts(design: Design) -> list[tuple[str, ...]]:
    """The parts that a design has in one column as they always change together, group by group."""
    parts = sorted({p for held in design.parts.values() for p in held}, key=lambda p: (-len(p), p))
    plain = {f"{p}={v if isinstance(v, str) else canonical(v)}"
             for held in design.parts.values() for p, v in held.items()}
    said = [tuple(term) for column in getattr(design, "terms", ()) for term in column]  # a newer design says it
    for one in design.merged:
        labels = [x.removeprefix("not ") for x in one["parts"] if " & " not in x or x.removeprefix("not ") in plain]
        named = [next((p for p in parts if x == p or x.startswith(f"{p}=")), None) for x in labels]
        said.append(tuple(dict.fromkeys(p for p in named if p is not None)))
    return list(dict.fromkeys(some for some in said if len(some) > 1))


def not_fitted(design: Design) -> list[str]:
    """The columns of a design that this belief does not fit, as notes: the interactions, and what the design merged."""
    out, keys = [], [k for k in dict.fromkeys(design.keys.values()) if k in design.rows]
    nodes = {k: candidate_nodes(k, design.parts.get(k)) for k in keys}
    every = sorted({n for some in nodes.values() for n in some})
    mine = np.array([[1.0, *(float(n in nodes[k]) for n in every)] for k in keys])
    theirs = np.array([design.rows[k] for k in keys], float).reshape(len(keys), len(design.columns))
    if theirs.size:
        left = theirs - mine @ np.linalg.lstsq(mine, theirs, rcond=None)[0]
        names = [name for name, some in zip(design.columns, left.T) if np.max(np.abs(some)) > 1e-8]
        if names:
            out.append("this belief has a node for each part and no interactions, so it does not fit these columns of "
                       f"the design: {', '.join(names)}")
    for one in design.merged:
        out.append(f"{' and '.join(one['parts'])} are one column of the design ({one['why']}), which this belief does "
                   "not fit: it has a node for each part")
    for some in merged_parts(design):
        out.append(f"the design has {' and '.join(some)} in one column, so this belief says no effect of any of them")
    return out
