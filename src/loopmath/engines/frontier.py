"""The engine for experiments: today's frontier model behind the `Engine` interface (D17).

The quality of a key on a task is expit(a_t (ability of the key - difficulty of the task)), as `frontier.belief` fits
it. `parts` says what the candidates' parts are to its prior. Dollars are log normal, as `frontier.cost` fits them, around
what the model of a key costs by the price table, or around the typical dollars of the experiment. A run that was free
says nothing of that: the share of a key's runs that cost something is kept beside it, and their product is its cost.

A selected direct pass or fail counts as one run. A judged score counts as 0.25 / (v + sd^2) runs, where v is the
spread of a run around its candidate mean. Each candidate blends the binary variance of 0.25 with the spread learned
by `AdaptiveBelief.run_spreads`, using the share of its evidence declared as direct outcomes.

The belief is made from all runs at once, with a full refit at the end, in an order made from what the runs hold and
never from their ids (`content`). So it depends on which runs there are, and not on the order they came in or on what
they are called: the same evidence under other ids gives the same belief to the bit.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts.canon import canonical
from ..contracts.experiment import Experiment
from ..contracts.interfaces import Design
from ..contracts.state import ON_THE_END, Run, RunRow
from ..contracts.times import instant, order
from ..contracts.values import is_number, same_json
from ..frontier.belief import RUN_VARIANCE, SD_SQUARED, SPREAD_START, AdaptiveBelief, run_weight
from ..frontier.misfit import Monitor
from . import parts

ROUNDS = 10  # at most that many fits to learn the spread of a run ...
CLOSE = 0.01  # ... and no more once it moves by less than that share
FULL_ROUNDS, FULL_CLOSE, FULL_REFITS = 100, 1e-6, 20  # the same of a full fit, and how often it refits at the most
STATED_SD = 1e-4  # the smallest sd of a stated quality: a smaller one says no more, and the fit cannot hold it
RANGE = 1.645  # how many sds an effect's range reaches: it holds nine of ten
ROUNDING = ON_THE_END  # tolerance for placing a declared direct outcome on its endpoint


def content(row: RunRow) -> tuple[Any, ...]:
    """The place of a run in the fit: first by what the fit reads of it (key, task, quality, its sd, dollars and whether it
    is direct), then by the rest of what it holds, and by its id only last. The fit sums in that order, and a sum in floats depends on its
    order a little; a near tie can turn on that. Runs that are the same in what the fit reads are fitted the same either
    way round, so the belief does not depend on run ids, nor on anything else the fit does not read. What comes after
    the fit's fields may hold an id (a block of no pair is named `task@id`, and `chosen` may hold more members), and
    it only tells apart runs the fit reads the same."""
    return (row.key, row.task, row.quality, row.quality_sd, row.usd is not None, row.usd or 0.0, row.direct_outcome,
            row.block is not None, row.block or "", order(row.at, ""), str(row.at or ""), row.asked,
            _text(row.chosen), row.usd_source or "", row.usd_prices or "", row.run)


def _watched_as(row: RunRow) -> tuple[Any, ...]:
    """What the misfit test reads of a run drawn at random: its key, its task, its quality and what was predicted."""
    return row.key, row.task, row.quality, float(row.chosen["predicted"])


def _text(value: Any) -> str:
    """A value as text to order by: its JSON, else what Python shows of it."""
    try:
        return canonical(dict(value) if isinstance(value, Mapping) else value)
    except ValueError:
        return repr(value)


class FrontierEngine:
    """The belief of one experiment. The class is the factory. `prices` is the price table; with None there is no price
    by a model. Everything made from it is made again for every engine, so nothing outlives the table."""

    name = "frontier"
    fit_kind = "quick"

    def __init__(self, experiment: Experiment, design: Design, statements: Sequence[Mapping[str, Any]] = (),
                 prices: Any = None) -> None:
        self.experiment, self.design = experiment, design
        self.keys = list(dict.fromkeys(design.keys.values()))
        self.tasks = [*experiment.tasks, *experiment.held_back]
        self._at = {k: i for i, k in enumerate(self.keys)}
        self._column = {t: i for i, t in enumerate(self.tasks)}
        self._rows: dict[str, RunRow] = {}
        self._terms = parts.read(design, experiment, self.keys)
        self._prior = parts.prior(self._terms)
        self._by_model, self._measured = parts.model_prices(self._terms, prices)
        self._stated: list[tuple[int, int | None, float, float]] = []  # quality: key, against, value, sd
        self._stated_usd: dict[int, tuple[float, float]] = {}  # cost: the log of its mean, and the variance of its log
        self._notes: list[str] = []
        for statement in statements:
            why = self._take(statement)
            if why is not None:
                about = statement.get("candidate") if statement.get("part") is None else statement["part"]
                self._notes.append(f"a stated prior on {about} was not used: {why}")
        self._fitted: AdaptiveBelief | None = None
        self._watched: Monitor | None = None

    def add(self, rows: Sequence[RunRow]) -> None:
        """Take more runs."""
        for row in rows:
            if row.key not in self._at or row.task not in self._column:
                raise ValueError(f"run {row.run!r}: key {row.key!r} or task {row.task!r} is not in the design")
            if not 0.0 <= row.quality <= 1.0:
                raise ValueError(f"run {row.run!r}: a quality of {row.quality!r} is not from 0 to 1")
            if not 0.0 <= row.quality_sd < math.inf:
                raise ValueError(f"run {row.run!r}: {row.quality_sd!r} is no sd of a quality")
            if row.usd is not None and not 0.0 <= row.usd < math.inf:
                raise ValueError(f"run {row.run!r}: {row.usd!r} is no amount of dollars")
        for row in rows:
            self._rows.setdefault(row.run, row)
        self._fitted = self._watched = None

    def _take(self, statement: Mapping[str, Any]) -> str | None:
        """Take a stated prior on a candidate. Why not, when it cannot be taken. A quality is on 0 to 1, as one more look
        at the candidate's mean quality, or at how far it is above another's. A cost is the mean dollars of a run and how
        far that may be off. No statement is a run."""
        name, versus = statement.get("candidate"), statement.get("versus")
        value, sd = float(statement["value"]), float(statement["sd"])
        if statement.get("part") is not None:
            return "this engine takes priors on candidates"
        unknown = [n for n in (name, versus) if n not in self.design.keys and not (n is None and n is versus)]
        if unknown:
            return f"{unknown[0]!r} is no candidate here"
        s = self._at[self.design.key_of(name)]
        r = None if versus is None else self._at[self.design.key_of(versus)]
        if r == s:
            return f"{versus!r} has the same parts"
        if statement["about"] == "quality":
            if not (0.0 if r is None else -1.0) <= value <= 1.0:
                return f"a quality of {value:g} cannot be"
            self._stated.append((s, r, value, max(sd, STATED_SD)))
            return None
        if r is not None:
            return "this engine takes priors on the cost of one candidate"
        if value <= 0:
            return "a cost has to be above 0 dollars"
        anchor, variance = math.log(value), max(math.log1p(min(sd / value, 1e6) ** 2), 1e-12)
        before = self._stated_usd.get(s)
        if before is not None:  # two statements on one key are taken together: the dollars first, then their spread
            both = 1 / (1 / variance + 1 / before[1])
            anchor, variance = both * (anchor / variance + before[0] / before[1]), both
        self._stated_usd[s] = anchor, variance
        return None

    # The fit.

    def refit(self) -> None:
        """A full fit, for `self refit --full`: the same model, with every step of its fit done until nothing moves. From
        here on this engine fits so."""
        self.fit_kind, self._fitted = "full", None

    def _belief(self) -> AdaptiveBelief:
        if self._fitted is None:
            self._fitted = self._fit(sorted(self._rows.values(), key=content))
        return self._fitted

    def _fit(self, rows: list[RunRow]) -> AdaptiveBelief:
        """The belief of some runs. Scores are read with the spreads of a run that their own fit shows."""
        rows = [replace(r, quality=float(r.quality > 0.5))
                if r.direct_outcome and min(r.quality, 1 - r.quality) <= ROUNDING else r for r in rows]
        s, t = np.array([(self._at[r.key], self._column[r.task]) for r in rows], int).reshape(-1, 2).T
        y, sd = np.array([(r.quality, min(r.quality_sd, SD_SQUARED)) for r in rows]).reshape(-1, 2).T
        direct = np.array([r.direct_outcome for r in rows], dtype=bool)
        says = run_weight(sd)
        of, tossed = (np.bincount(s, says * part, len(self.keys)) for part in (1.0, direct))
        toss = np.divide(tossed, of, out=np.ones(len(self.keys)), where=of > 0)  # the share that is pass or fail
        learned = np.full(len(self.keys), SPREAD_START)
        rounds, close = (FULL_ROUNDS, FULL_CLOSE) if self.fit_kind == "full" else (ROUNDS, CLOSE)
        for _ in range(rounds):
            candidate_spread = toss * RUN_VARIANCE + (1 - toss) * learned
            spread = np.where(direct, RUN_VARIANCE, candidate_spread[s])
            weights = np.array([1.0 if r.direct_outcome else run_weight(r.quality_sd, variance)
                                for r, variance in zip(rows, spread)])
            belief = self._fed(rows, weights)
            if np.all(toss == 1):
                break
            learned, before = belief.run_spreads(s, t, y, sd, spread, weights), learned
            if np.all(np.abs(learned / before - 1) < close):
                break
        return belief

    def _fed(self, rows: list[RunRow], weights: np.ndarray) -> AdaptiveBelief:
        belief = AdaptiveBelief(self._prior, self._weights(None), self._cost_head(rows), self._terms.models,
                                stated=self._stated)
        worth = np.zeros((2, len(self.keys)))
        for r, weight in zip(rows, weights):
            s = self._at[r.key]
            belief.add(s, self._column[r.task], r.quality, r.usd or None, weight=weight)
            worth[:, s] += weight, 1.0
        belief.refit()
        for _ in range(FULL_REFITS if rows and self.fit_kind == "full" else 0):
            before = np.vstack([*belief.normal(), belief.c()])
            belief.last_full = -1  # so that it is done once more on the same runs
            belief.refit()
            if np.allclose(np.vstack([*belief.normal(), belief.c()]), before, rtol=1e-6, atol=1e-9):
                break
        # The next run of a key is worth what its runs are on average, or with none what all runs are.
        usual = worth[0].sum() / worth[1].sum() if rows else 1.0
        belief.worth = np.divide(worth[0], worth[1], out=np.full(len(self.keys), usual), where=worth[1] > 0)
        return belief

    def _cost_head(self, rows: list[RunRow]) -> Any:
        """The cost head before any run is read. A key is expected to cost what is stated, what its model costs, or what a
        run of the keys with neither typically does: that is read off their runs, or off all where they have none."""
        known = self._priced_ahead()
        for some in ([r for r in rows if r.usd and math.isnan(known[self._at[r.key]])], [r for r in rows if r.usd]):
            if some:
                typical = math.exp(math.fsum(math.log(r.usd) for r in some) / len(some))
                break
        else:
            typical = 1.0  # never read: no key without a price of its own has cost evidence
        return parts.cost_head(self._terms, np.where(known > 0, known, typical), self._measured,
                               {s: variance for s, (_, variance) in self._stated_usd.items()})

    def _priced_ahead(self) -> np.ndarray:
        """What a run of each key is expected to cost before any run: as stated, or by its model. NaN with neither."""
        out = self._by_model.copy()
        for s, (anchor, _) in self._stated_usd.items():
            out[s] = math.exp(anchor)
        return out

    def _weights(self, tasks: Sequence[str] | None) -> np.ndarray:
        """The weights of some tasks, scaled to sum to 1, for every key: (S, T)."""
        tasks = list(self.experiment.tasks) if tasks is None else list(tasks)
        row = np.zeros(len(self.tasks))
        for task in tasks:
            row[self._column[task]] += self.experiment.weight(task)
        return np.tile(row / row.sum(), (len(self.keys), 1))

    def _index(self, keys: Sequence[str]) -> np.ndarray:
        return np.array([self._at[k] for k in keys], dtype=int)

    # The thin part: quality.

    def q(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> np.ndarray:
        """The mean quality of each key."""
        return self._belief().q(self._weights(tasks))[self._index(keys)]

    def normal(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The joint normal of the keys' mean quality."""
        at = self._index(keys)
        mean, cov = self._belief().normal(self._weights(tasks))
        return mean[at], cov[np.ix_(at, at)]

    def by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The quality of each key on each task."""
        pick = np.ix_(self._index(keys), [self._column[t] for t in tasks])
        return self._belief().p()[pick], self._belief().p_sd()[pick]

    def draws(self, keys: Sequence[str], n: int, rng: Any,
              tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Joint draws of quality and of the mean cost of a run, by the sampler of today's report."""
        at = self._index(keys)
        world = self._belief().worlds(self._weights(tasks))
        q, c = world.to_qc(*world.sample_latent(n, rng))
        return q[:, at], c[:, at] * self._share()[at]

    # The thin part: cost. A key has cost evidence when a run of its own has dollars (contracts 3.6, D7).

    def _share(self) -> np.ndarray:
        """Of each key's runs with dollars, the share that cost something. NaN for a key with no cost evidence."""
        out = np.full(len(self.keys), np.nan)
        for key, i in self._at.items():
            usd = [r.usd for r in self._rows.values() if r.key == key and r.usd is not None]
            if usd and self.support(key)["own_priced_runs"]:
                out[i] = sum(u > 0 for u in usd) / len(usd)
        return out

    def c(self, keys: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key."""
        return (self._belief().c() * self._share())[self._index(keys)]

    def c_interval(self, keys: Sequence[str], level: float) -> tuple[np.ndarray, np.ndarray]:
        """The interval of that mean cost."""
        at, share = self._index(keys), self._share()
        lo, hi = self._belief().c_interval(level)
        return (lo * share)[at], (hi * share)[at]

    def plan_price(self, keys: Sequence[str], *, fallback: bool = True) -> list[float | None]:
        """What a run of each key is planned to cost: its own cost with cost evidence, else its hint, else what is stated
        or its model costs by the price table, else the mean of those that are known."""
        known: dict[str, float] = {}
        ahead, expected = self._priced_ahead(), self._belief().c()
        for i, (key, mean) in enumerate(zip(self.keys, self.c(self.keys))):
            hints = [self.design.cost_hints[n] for n in (key, *self.design.names_of(key))
                     if n in self.design.cost_hints]
            if not math.isnan(mean):
                known[key] = float(mean)
            elif hints:
                known[key] = float(hints[0])
            elif not math.isnan(ahead[i]):  # as the dollars of the others have moved it
                known[key] = float(expected[i]) if ahead[i] > 0 else 0.0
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
        held = parts.filled(self.design, self.experiment, self.keys)
        near = {k for k in self.keys if k != key and any(p in held[key] and same_json(held[key][p], v)
                                                         for p, v in held[k].items())}
        part_runs = sum(r.key in near for r in self._rows.values())
        return {"own_runs": len(own), "own_priced_runs": sum(r.usd is not None for r in own), "part_runs": part_runs,
                "prior_only": not part_runs and not any(r.key == key for r in self._rows.values())}

    def misfit(self, key: str) -> str | None:
        """What of a key's runs does not fit. The test (`frontier.misfit`) reads the runs whose task was drawn at random
        before anything was known of their outcome, against what was predicted of them then. A key with no such run is
        not checked."""
        if not any(self._probe(r) and r.key == key for r in self._rows.values()):
            return "not checked"
        monitor, s, size = self._monitor(), self._at[key], len(self.keys)
        if monitor.on[s]:  # this sets off the other two as well, so it goes first
            return f"its runs score {'higher' if monitor.sum[s] > 0 else 'lower'} than was predicted of them"
        if monitor.on[size + s]:
            return "on some tasks it keeps scoring higher than was predicted, and on others lower"
        if monitor.on[2 * size] and not monitor.on[:size].any():
            return "over all candidates, some tasks keep scoring higher than was predicted, and others lower"
        return None

    @staticmethod
    def _probe(row: RunRow) -> bool:
        """Whether a run was drawn at random, and what was predicted of it is known."""
        chosen = row.chosen or {}
        return chosen.get("by") == "draw" and is_number(chosen.get("p")) and 0 < chosen["p"] <= 1 and \
            is_number(chosen.get("predicted")) and 0 <= chosen["predicted"] <= 1

    def _monitor(self) -> Monitor:
        """The misfit test with every such run. The runs of one block were predicted together, so a block is an epoch.
        The blocks come in the order that they were recorded in: by the earliest time that a run of theirs has
        (`RunRow.at`). Those with no time at all come first, as `order` has it; so do blocks of one time. A block is
        a pair, of any name, on one task: the runs of all candidates under it (`spec/harness-runs.md`). Pairs go in the
        order of their repeats (`#j` at the end of the name; others after those), then by task and name. A run of no
        block, and one whose block the log made of its id because it has no pair (`task@id`, `contracts.state.Run`),
        is a block of its own, after the pairs. Those go by what the test reads of them (`_watched_as`), and so do the
        runs within a block. An id only tells apart runs that the test reads the same, and the order of those changes
        nothing."""
        if self._watched is None:
            blocks: dict[tuple[Any, ...], list[RunRow]] = {}
            for row in self._rows.values():
                if not self._probe(row):
                    continue
                if row.block is None or row.block == Run(row.run, "", row.task, None).key[2]:
                    place: tuple[Any, ...] = (1, _watched_as(row), row.run)
                else:
                    repeat = row.block.rpartition("#")[2]
                    place = (0, int(repeat) if repeat.isdecimal() else math.inf, row.task, row.block)
                blocks.setdefault(place, []).append(row)
            first = {place: min((order(r.at, "") for r in some if instant(getattr(r, "at", None)) is not None),
                                default=()) for place, some in blocks.items()}
            self._watched = Monitor(self._terms.models, len(self.tasks))
            for _, some in sorted(blocks.items(), key=lambda b: (first[b[0]], b[0])):
                for r in sorted(some, key=lambda r: (_watched_as(r), r.run)):
                    self._watched.probe(self._at[r.key], self._column[r.task], r.quality, r.chosen["predicted"])
                self._watched.tick()
        return self._watched

    def notes(self) -> list[str]:
        """What was given and is not used."""
        out = list(self._notes)
        if self._terms.unused:
            out.append(f"the parts {', '.join(self._terms.unused)} of the candidates were not used: the design has no "
                       "columns for them")
        return out

    # The full part.

    def c_by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key on each task. A task has no cost of its own in this model."""
        return np.repeat(self.c(keys)[:, None], len(tasks), axis=1)

    def lookahead(self, key: str, tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """One more run of a key on each of some tasks, all together."""
        return self._belief().lookahead(self._at[key], [self._column[t] for t in tasks])

    def lookahead_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        """The same for single runs."""
        shift, after = np.zeros((2, len(pairs), len(self.keys)))
        for key in dict.fromkeys(k for k, _ in pairs):
            at = [i for i, (k, _) in enumerate(pairs) if k == key]
            shift[at], after[at] = self._belief().lookahead_pairs(self._at[key], [self._column[pairs[i][1]] for i in at])
        return shift, after

    def lookahead_block(self, pairs: Sequence[tuple[str, str]], keys: Sequence[str]) -> np.ndarray:
        """The covariance of the keys' mean quality after one run on every pair of a block, together."""
        at = self._index(keys)
        return self._belief().lookahead_block([(self._at[k], self._column[t]) for k, t in pairs])[np.ix_(at, at)]

    def effects(self) -> list[dict[str, Any]]:
        """How far a part's value moves the mean quality from that of the base's value, over the listed candidates and
        with their other parts held. The design says which values there are: what it fits as one column has one effect,
        with the parts of it joined. Where the design says nothing of its columns, they are the values of the parts, and
        each is set against not having the part where some do not, else against the first value. A candidate with no
        parts says nothing here, unless it is the base. The range holds nine of ten.

        Columns that candidates cannot tell apart each do what the prior expects of them, and share the rest of what
        they do by how much it lets each do, so that an effort of the level of the base's has none of it. The range says
        that part of the split that is the prior's."""
        base = self.design.keys.get(self.experiment.base) if self.experiment.base is not None else None
        held = parts.filled(self.design, self.experiment, self.keys)
        keys = [k for k in self.design.listed if held[k] or k == base]
        keys.sort(key=lambda k: k != base)  # the base first: its values are those the others are set against
        columns = self._columns(keys, held)
        if not columns:
            return []
        mean, cov = self.normal(keys)
        x = np.array([has for _, has, _ in columns], float).T
        x -= x.mean(0)
        scale = np.sqrt([far for *_, far in columns])  # how far a column can go by the prior, the sd
        read = scale[:, None] * np.linalg.pinv(x * scale)
        untold = np.eye(len(columns)) - read @ x  # what of each column the candidates do not tell
        unknown = np.maximum(np.diag(untold), 0.0) * (scale * np.mean(mean * (1 - mean))) ** 2
        ahead = np.zeros(len(columns))
        if not np.allclose(untold, 0.0, atol=1e-9):
            ahead = np.array([self._ahead(term, keys, has) for term, has, _ in columns])
        out = []
        for (term, *_), w, own, more in zip(columns, read, untold, unknown):
            effect, sd = float(w @ mean + own @ ahead), math.sqrt(max(0.0, float(w @ cov @ w)) + more)
            out.append({"part": " + ".join(term), "value": " + ".join(parts.text(v) for v in term.values()),
                        "effect": effect, "sd": sd, "lo": effect - RANGE * sd, "hi": effect + RANGE * sd})
        return out

    def _columns(self, keys: Sequence[str], held: Mapping[str, Mapping[str, Any]]) -> list[tuple[Any, ...]]:
        """The main effects there are: the parts and their values, which keys have them, and the prior variance of how
        far they can move the ability. Two values of one level of the prior are no difference, and not among them."""
        out = []
        at = self._at[keys[0]] if keys else 0  # the one the others are set against
        if self.design.terms:
            rows = [tuple(self.design.rows.get(k) or (0.0,) * len(self.design.columns)) for k in keys]
            for j, terms in enumerate(self.design.terms):
                if len(terms) == 1:
                    has = [row[j] == 1.0 for row in rows]
                    out.append((terms[0], has, self._far(terms[0], at)))
        else:
            values = {k: {p: canonical(v) for p, v in held[k].items()} for k in keys}
            for part in dict.fromkeys(p for k in keys for p in values[k]):
                each = list(dict.fromkeys(values[k].get(part) for k in keys))
                against = None if None in each else each[0]  # not to have the part at all, where some do not
                for v in each:
                    if v != against:
                        has = [values[k].get(part) == v for k in keys]
                        term = {part: held[keys[has.index(True)]][part]}
                        out.append((term, has, self._far(term, at)))
        return [c for c in out if c[2] > 0 and any(c[1]) and not all(c[1])]

    def _far(self, term: Mapping[str, Any], at: int) -> float:
        """The prior variance of what a term of the design does to the ability, against what key `at` has."""
        known = [(p, v) for p, v in term.items() if parts.is_tuned(p, v)] if len(term) == 1 else []
        if not known:
            return parts.SPREAD ** 2
        (part, value), model, level = known[0], self._terms.models[at], int(self._terms.effort[at])
        fitted = (getattr(self._belief().post, "step_spread", None) or {}).get("q")
        own = parts.own_steps(self._terms, self._prior, fitted)
        if part == parts.MODEL:
            return parts.gap((model, parts.text(value)), (level, level), fitted, own)
        return parts.gap((model, model), (level, parts.LEVELS[value]), fitted, own)

    def _ahead(self, term: Mapping[str, Any], keys: Sequence[str], has: Sequence[bool]) -> float:
        """What a term of the design does to the mean quality before any run: with it against with what the first key
        has, over these keys, each with what else it has. It is what the means of the tuned prior say, 0 for a term of
        other parts."""
        if not {parts.MODEL, parts.EFFORT} & set(term):
            return 0.0

        def quality(of: int) -> np.ndarray:
            model, effort = [self._terms.models[of]] * len(self.keys), np.full(len(self.keys), self._terms.effort[of])
            terms = replace(self._terms, models=model if parts.MODEL in term else self._terms.models,
                            effort=effort if parts.EFFORT in term else self._terms.effort)
            return AdaptiveBelief(parts.prior(terms), self._weights(None), None, terms.models).q()[self._index(keys)]

        return float(np.mean(quality(self._at[keys[has.index(True)]]) - quality(self._at[keys[0]])))
