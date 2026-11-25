"""Today's main belief (`loopmath.belief`) behind the `Engine` interface.

`MainEngine` is the belief of one experiment, and its own factory. It makes an OCP document of every row it is given, by
the one conversion of `contracts.project`, and fits them by today's fit. A run's quality is the scorer's; no judge fit
is made here. A candidate is in the fit by its nodes: one per part, or one of its own name when it has no parts (D3).

`Everything` is the same belief of everything in the log (`main_fit.everything`), for `describe` with no experiment.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime
from statistics import NormalDist
from typing import Any, Mapping, Sequence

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
from .main_reads import Cost, Pair, Quality, Reads, Rows, Subject, empty_state, root

USER = "user"  # the source of the store's documents
LEVEL = 0.9  # of the interval of a part's effect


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
            self._held = self._fit([self._rows[run] for run in sorted(self._rows)])
        return self._held

    def _document(self, run: str, key: str, task: str, usd: float | None) -> dict[str, Any]:
        """The document of a run of a key, as far as a row tells."""
        line: dict[str, Any] = {"schema": ROW_SCHEMA, "id": run, "experiment": self.experiment.id, "task_id": task,
                                "arm": next(iter(self.design.names_of(key)), key)}
        if usd is not None:
            line["cost"] = {"usd": usd}
        return project_run(line, self.experiment, (), self.prices)

    def _fit(self, rows: Sequence[RunRow]) -> Reads:
        nodes = {k: candidate_nodes(k, self.design.parts.get(k)) for k in self.keys}
        goal = self.experiment.goal
        passes = goal.kind == "cost_per_accepted"  # each quality is 0 or 1, and means accepted
        like = {t: parse_run(self._document("run", self.keys[0], t, None), origin=USER) for t in self.tasks} \
            if self.keys else {}
        subjects = {k: Subject(pr.config, nodes[k], None if passes else goal.score, pr.factors, pr.flow)
                    for k in self.keys for pr in list(like.values())[:1]}
        documents, quality, candidates = [], {}, {}
        for row in rows:
            document = self._document(row.run, row.key, row.task, row.usd)
            ident = document["run"]["id"]
            documents.append((USER, document))
            candidates[ident] = nodes[row.key]
            quality[ident] = said_of(goal, row.quality)
        state = fitted(documents, quality, candidates, now=instant(self.experiment.at))
        return Reads(state, subjects, lambda key, task: like[task].task)

    # The thin part: quality.

    def _weights(self, keys: Sequence[str], tasks: Sequence[str] | None) -> tuple[list[Pair], np.ndarray]:
        """Pairs of a key and a task, and the weights (K, pairs) with which they make the mean quality of each key."""
        pairs: dict[Pair, int] = {}
        entries = []
        for i, key in enumerate(keys):
            some = self._tasks_of(key) if tasks is None else list(tasks)
            weights = [self._weight(key, t) for t in some]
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

    def _quality(self, keys: Sequence[str], tasks: Sequence[str] | None, also: Sequence[Pair] = ()
                 ) -> tuple[Quality, np.ndarray]:
        """The quality of the pairs that some keys' mean qualities are made of, and of some more, with the weights."""
        pairs, weights = self._weights(keys, tasks)
        held = self._reads().quality([*pairs, *also])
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
        cov = sum((a @ a.T for a in held.select(weights)), np.zeros((len(keys), len(keys))))
        return weights @ held.mean, (cov + cov.T) / 2

    def by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The quality of each key on each task."""
        held = self._reads().quality([(k, t) for k in keys for t in tasks])
        sd, shape = held.sd(), (len(keys), len(tasks))
        at = [held.at[k, t] for k in keys for t in tasks]
        return held.mean[at].reshape(shape), sd[at].reshape(shape)

    def draws(self, keys: Sequence[str], n: int, rng: Any,
              tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Joint draws of quality and of the mean cost of a run."""
        mean, cov = self.normal(keys, tasks)
        q = mean + rng.standard_normal((n, len(keys))) @ root(cov).T
        held, weights = self._cost(keys, tasks)
        return q, held.draws(weights, n, rng) * self._share(keys)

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

    def plan_price(self, keys: Sequence[str]) -> list[float | None]:
        """What a run of each key is planned to cost."""
        known: dict[str, float] = {}
        for key, mean in zip(self.keys, self.c(self.keys)):
            hints = [self.design.cost_hints[n] for n in (key, *self.design.names_of(key))
                     if n in self.design.cost_hints]
            if not math.isnan(mean):
                known[key] = float(mean)
            elif hints:
                known[key] = float(hints[0])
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
        return out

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
        before = sum((np.sum(a * a, axis=1) for a in held.select(weights)), np.zeros(len(self.keys)))
        moved, s = held.moved(weights, pairs), self._at[key]
        size = math.sqrt(max(0.0, moved[s, s]))
        return (moved[:, s] / size if size else np.zeros(len(self.keys))), before - np.diag(moved)

    def lookahead_block(self, pairs: Sequence[Pair], keys: Sequence[str]) -> np.ndarray:
        """The covariance of the keys' mean quality after one run on every pair of a block, together."""
        held, weights = self._quality(keys, None, pairs)
        _, cov = self.normal(keys)
        return cov - held.moved(weights, pairs) if pairs else cov

    def effects(self) -> list[dict[str, Any]]:
        """Each part's effect on quality, all else equal: that of its value, less the mean of those of the other listed
        keys. A part that every listed key has the same has none."""
        keys = [k for k in self.keys if k in self.design.listed]
        parts = {k: dict(self.design.parts.get(k) or {}) for k in keys}
        if not any(parts.values()):
            return []
        held, weights = self._quality(keys, None)
        slope = float(np.mean(weights @ held.slope))
        heads = Counter(self._reads().subjects[k].head for k in keys)
        head = self._reads().head(max(sorted(heads), key=heads.__getitem__))
        z, out = NormalDist().inv_cdf((1 + LEVEL) / 2), []
        for part, value in _values(parts):
            own = part_node(part, value)
            theirs = [part_node(part, parts[k][part]) if part in parts[k] else None for k in keys]
            others = [n for n in theirs if n != own]
            if not others:
                continue
            terms = [(own, None, 1.0), *((n, None, -1.0 / len(others)) for n in others if n is not None)]
            mean, sd = _of_row(head, terms)
            effect, sd = slope * mean, abs(slope) * sd
            out.append({"part": part, "value": value if isinstance(value, str) else canonical(value), "effect": effect,
                        "sd": sd, "lo": effect - z * sd, "hi": effect + z * sd})
        return out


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


def _values(parts: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, Any]]:
    """Every part with each of its values, in order, once."""
    found = {part_node(p, v): (p, v) for held in parts.values() for p, v in held.items()}
    return [found[n] for n in sorted(found)]


def _of_row(head: Any, terms: Sequence[tuple]) -> tuple[float, float]:
    """The mean and the sd of a sum of nodes of a head."""
    row = Rows(head, [list(terms)])
    return float(row.mean[0]), math.sqrt(float(row.variance()[0]))
