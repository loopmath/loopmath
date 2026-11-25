"""The engine for experiments: today's frontier model behind the `Engine` interface (D17).

The quality of a key on a task is expit(a_t (ability of the key - difficulty of the task)), as `frontier.belief` fits
it. The candidates here have only a name, so in the tuned prior each is one setting of an unknown model of its own.
Dollars are log normal, as `frontier.cost` fits them, around the typical dollars of the experiment.

A run of pass or fail counts as today, and as 0.25 / (0.25 + sd^2) of a run where its score has an sd. A score from 0 to
1 counts as 0.25 / (v + sd^2) runs, where v is the spread of a run around its mean. Scores show their own spread, so v
is learned (`AdaptiveBelief.run_spreads`); a fixed 0.25 would read a steady score as a coin toss. Each candidate has a v
of its own, and all its runs have the same: by the share of its evidence that is exactly 0 or 1, v is the 0.25 of a pass
or fail run, and by the rest the one that is learned.

The belief is made from all runs at once, in the order of their ids, with a full refit at the end. So it depends on
which runs there are, and not on the order they came in.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import numpy as np

from .. import frontier
from ..contracts.experiment import Experiment
from ..contracts.interfaces import Design, NotBuilt
from ..contracts.state import RunRow
from ..contracts.values import same_json
from ..frontier.belief import RUN_VARIANCE, SD_SQUARED, SPREAD_START, AdaptiveBelief, run_weight
from ..frontier.cost import FrontierCost
from ..frontier.model import N_EFFORT, ModelConfig, build_prior, family

ROUNDS = 10  # at most that many fits to learn the spread of a run ...
CLOSE = 0.01  # ... and no more once it moves by less than that share


@cache
def _prior(size: int) -> dict[str, Any]:
    """The tuned prior of some candidates with a name only: each is one setting of an unknown model of its own."""
    import pandas as pd

    tb = pd.read_csv(Path(frontier.__file__).with_name("tb_prior.csv"), dtype={"bench": str},
                     float_precision="round_trip")
    models = [f"candidate {i:03d}" for i in range(size)]  # no name of the user: it might be a model the prior knows
    pool = SimpleNamespace(S=size, model=models, fam=[family(m) for m in models], effort=np.full(size, N_EFFORT - 1))
    return build_prior(pool, tb, ModelConfig(effort_prior="learned"))


def _cost_head(size: int, anchor: float) -> FrontierCost:
    """Today's cost head for settings that each have a model of their own with no measured cost, at one effort. `anchor`
    is what a run is expected to cost before its own dollars are read."""
    own, shared, steps = np.eye(size), np.ones((size, size)), N_EFFORT - 1
    return FrontierCost(np.full(size, anchor), components={
        "level": shared * 0.25, "transfer": own * 1.2 ** 2, "setting": own * 0.09, "steps": shared * steps * 0.04})


class FrontierEngine:
    """The belief of one experiment. The class is the factory."""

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
        self._statements = list(statements)
        self._fitted: AdaptiveBelief | None = None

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
        self._fitted = None

    # The fit.

    def _belief(self) -> AdaptiveBelief:
        if self._fitted is None:
            self._fitted = self._fit([self._rows[run] for run in sorted(self._rows)])
        return self._fitted

    def _fit(self, rows: list[RunRow]) -> AdaptiveBelief:
        """The belief of some runs. Scores are read with the spreads of a run that their own fit shows."""
        s, t = np.array([(self._at[r.key], self._column[r.task]) for r in rows], int).reshape(-1, 2).T
        y, sd = np.array([(r.quality, min(r.quality_sd, SD_SQUARED)) for r in rows]).reshape(-1, 2).T
        says, ends = run_weight(sd), (y == 0) | (y == 1)
        of, tossed = (np.bincount(s, says * part, len(self.keys)) for part in (1.0, ends))
        toss = np.divide(tossed, of, out=np.ones(len(self.keys)), where=of > 0)  # the share that is pass or fail
        learned = np.full(len(self.keys), SPREAD_START)
        for _ in range(ROUNDS):
            spread = toss * RUN_VARIANCE + (1 - toss) * learned
            belief = self._fed(rows, spread)
            if np.all(toss == 1):
                break
            learned, before = belief.run_spreads(s, t, y, sd, spread), learned
            if np.all(np.abs(learned / before - 1) < CLOSE):
                break
        return belief

    def _fed(self, rows: list[RunRow], spread: np.ndarray) -> AdaptiveBelief:
        paid = [r.usd for r in rows if r.usd]
        anchor = math.exp(math.fsum(map(math.log, paid)) / len(paid)) if paid else 1.0  # 1.0 is never read: no evidence
        size = len(self.keys)
        belief = AdaptiveBelief(_prior(size), self._weights(None), _cost_head(size, anchor), self.keys)
        for r in rows:
            s = self._at[r.key]
            weight = float(run_weight(r.quality_sd, spread[s]))  # of one number: an array's square can be a bit off
            belief.add(s, self._column[r.task], r.quality, r.usd or None, weight=weight)
        belief.refit()
        return belief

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
        """The misfit test is not fed yet."""
        return "not checked"

    def notes(self) -> list[str]:
        """What was given and is not used yet."""
        out = []
        if self._statements:
            out.append(f"{len(self._statements)} stated priors were not used: this engine does not take them yet")
        if any(self.design.parts.get(k) for k in self.design.listed):
            out.append("the parts of the candidates were not used: this engine knows a candidate by its name only")
        return out

    # The full part comes in stage 3.

    def c_by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key on each task."""
        raise NotBuilt("the frontier engine has no cost by task yet")

    def lookahead(self, key: str, tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """One more run of a key on each of some tasks, all together."""
        raise NotBuilt("the frontier engine has no lookahead yet")

    def lookahead_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        """The same for single runs."""
        raise NotBuilt("the frontier engine has no lookahead yet")

    def lookahead_block(self, pairs: Sequence[tuple[str, str]], keys: Sequence[str]) -> np.ndarray:
        """The covariance of the keys' mean quality after one run on every pair of a block, together."""
        raise NotBuilt("the frontier engine has no lookahead yet")

    def effects(self) -> list[dict[str, Any]]:
        """Each part's effect on quality."""
        raise NotBuilt("the frontier engine has no effects of parts yet")
