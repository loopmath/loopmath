"""What a block of runs is worth, by goal (`9-decide-n.md`, section 3).

The engine says how the joint normal of the candidates' mean quality moves when the runs of a block are in. Every
candidate is picked again under each move, and the gain is how much better that pick is, by the moved belief, than the
pick of now. Every block of an answer is valued with the same normals.

- `best_under_cost`: the rise of the mean quality of the best candidate under the cap, in points. Whether one is under
  the cap is judged by the optimistic end of its cost, as today, and one with no cost evidence is always eligible. One run
  moves the belief in one direction, and there `block_gains` is exact, as it is for any block when two keys are eligible:
  then all that counts is the difference of the two. The runs of several keys move three or more in several directions.
- `cheapest_within_margin`: the rise of what the pick saves. A pick that breaks the margin saves nothing, so a candidate
  is worth its saving times the chance that it is inside. With no base the margin is below the best of the others.
- `cost_per_accepted`: the fall of the pick's cost for each accepted result, as a verdict has it. One that accepts
  nothing has no such cost. So that a gain is a number, it counts as dear as the dearest one that accepts something, and
  as `DEAR` times the best one of now at least.

The cost of a candidate is its own where there is evidence, and else the price that is planned. It is not moved.
"""

from __future__ import annotations

from functools import cached_property, lru_cache
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np

from ..frontier.blocks import POLICY_DEFAULTS
from ..frontier.value import block_gains
from .strategy import Seen

RANK, LAST = 12, 16  # the draws to compare blocks with, and to state what one is worth, as powers of two
NESTED = {RANK: 8, LAST: 10}  # the same, where the qualities under each draw of the belief are drawn too
DEAR = 20.0

Pairs = Sequence[tuple[str, str]]


@lru_cache(maxsize=8)
def normals(k: int, power: int, seed: int = 0) -> np.ndarray:
    """Draws of a standard normal that fill the space evenly."""
    from scipy.stats import norm, qmc

    return norm.ppf(np.clip(qmc.Sobol(k, seed=seed).random_base2(power), 1e-12, 1 - 1e-12))


def root(cov: Any) -> np.ndarray:
    """The symmetric square root of a covariance. Two blocks that move the means in nearly the same way then move them
    nearly the same in every draw."""
    cov = np.asarray(cov, float)
    values, vectors = np.linalg.eigh((cov + cov.T) / 2)
    return (vectors * np.sqrt(np.clip(values, 0, None))) @ vectors.T


class Worth:
    """Values the blocks of one answer. Two names with one key count once."""

    def __init__(self, seen: Seen) -> None:
        self.seen, self.goal = seen, seen.experiment.goal
        self.keys = list(dict.fromkeys(seen.key_of(n) for n in seen.names))
        mean, before = seen.engine.normal(self.keys)
        self.mean, self.before = np.asarray(mean, float), np.asarray(before, float)
        self.planned = seen.pairs(seen.pending)
        self.now = self._look(()) if self.planned else self.before
        self.base = self.keys.index(seen.key_of(seen.base)) if seen.base is not None else None
        self._after: dict[tuple[tuple[str, str], ...], np.ndarray] = {}

    def _look(self, pairs: Pairs) -> np.ndarray:
        return np.asarray(self.seen.engine.lookahead_block([*self.planned, *pairs], self.keys), float)

    def after(self, pairs: Pairs) -> np.ndarray:
        """The covariance after a block, and after the runs that are planned on."""
        at = tuple(pairs)
        if at not in self._after:
            self._after[at] = self._look(at)
        return self._after[at]

    # What the candidates are planned to cost.

    @cached_property
    def cost(self) -> np.ndarray:
        """The cost of a run of each key: its own, else the price that is planned, else NaN."""
        own = np.asarray(self.seen.engine.c(self.keys), float)
        planned = np.array([np.nan if p is None else p for p in self.seen.engine.plan_price(self.keys)], float)
        return np.where(np.isnan(own), planned, own)

    @cached_property
    def lowest(self) -> np.ndarray:
        """The optimistic end of the cost of a run of each key, NaN with no cost evidence."""
        low = np.asarray(self.seen.engine.c_interval(self.keys, 1 - 2 * POLICY_DEFAULTS["q0"])[0], float)
        return np.where(np.isnan(low), np.asarray(self.seen.engine.c(self.keys), float), low)

    @cached_property
    def high(self) -> np.ndarray:
        """The optimistic end of the quality of each key, as far out as that of a cost."""
        quantile = NormalDist().inv_cdf(1 - POLICY_DEFAULTS["q0"])
        return self.mean + quantile * np.sqrt(np.maximum(np.diag(self.now), 0.0))

    @cached_property
    def eligible(self) -> np.ndarray:
        """Whether a key may be under the cap."""
        if self.goal.kind != "best_under_cost" or self.goal.cost_cap_usd is None:
            return np.ones(len(self.keys), bool)
        low = self.lowest
        return np.isnan(low) | (low <= self.goal.cost_cap_usd)

    # The gain of a block.

    def gain(self, pairs: Pairs, power: int = RANK) -> float:
        """What a block is expected to bring: points of quality, or dollars for a goal that is about cost."""
        after = self.after(pairs)
        if self.goal.kind == "best_under_cost" and self.eligible.sum() == 2:
            return self._two(after)
        if self.goal.kind == "best_under_cost" and len(pairs) == 1 and not self.planned:
            return self._one(after)
        size = len(self.keys)
        start = self.mean[None, :]
        if self.goal.kind == "cheapest_within_margin" and self.base is None:
            power = NESTED[power]
        z = normals(2 * size if self.planned else size, power)
        if self.planned:
            start = start + z[:, size:] @ root(self.before - self.now)
        new = start + z[:, :size] @ root(self.now - after)
        return float(self._better(start, new, after, power).mean())

    def _one(self, after: np.ndarray) -> float:
        """One run moves every mean along one line."""
        moved = np.asarray(self.before - after)
        s = int(np.argmax(np.diag(moved)))
        size = float(np.sqrt(max(moved[s, s], 0.0)))
        if not size or not self.eligible.any():
            return 0.0
        one = np.ones(1)  # one budget, and a key is under it when it is eligible
        return float(block_gains(self.mean, np.diag(self.before), moved[:, s][None] / size, np.diag(after)[None],
                                 np.where(self.eligible, 1.0, 2.0), one, one)[0])

    def _two(self, after: np.ndarray) -> float:
        """Only the difference of two keys counts, and any block moves it along one line. What the runs that are planned
        on bring is taken off."""
        one, other = np.flatnonzero(self.eligible)
        step = np.zeros(len(self.keys))
        step[one], step[other] = 1.0, -1.0
        moves = [np.sqrt(max(float(step @ (self.before - cov) @ step), 0.0)) for cov in (after, self.now)]
        with_it, without = block_gains([step @ self.mean, 0.0], np.zeros(2), [[m, 0.0] for m in moves], np.zeros((2, 2)),
                                       np.ones(2), np.ones(1), np.ones(1))
        return max(0.0, float(with_it - without))

    def _better(self, start: np.ndarray, new: np.ndarray, after: np.ndarray, power: int) -> np.ndarray:
        """In each draw, how much better the pick under the new means is than the pick under the old ones."""
        if self.goal.kind == "best_under_cost":
            if not self.eligible.any():
                return np.zeros(len(new))
            old, value = np.where(self.eligible, start, -np.inf), np.where(self.eligible, new, -np.inf)
        elif self.goal.kind == "cost_per_accepted":
            old, value = -self._per_accepted(start), -self._per_accepted(new)
        else:
            old, value = self._saved(start, self.now, power), self._saved(new, after, power)
        pick = np.broadcast_to(old.argmax(axis=1), len(value))
        return value.max(axis=1) - value[np.arange(len(value)), pick]

    def _known_cost(self) -> np.ndarray:
        """The costs. With no price at all every run counts the same."""
        cost = self.cost
        return np.where(np.isnan(cost), 1.0, cost)

    def _per_accepted(self, quality: np.ndarray) -> np.ndarray:
        """What each key costs for each accepted result, as a verdict has it, row by row. One that accepts nothing is as
        dear as the dearest of its row, and as `DEAR` times the best one of now at least, by the optimistic end of the
        qualities when no mean is above zero."""
        cost = self._known_cost()

        def per(at: np.ndarray) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(at > 0, cost / at, np.inf)

        found = per(quality)
        best = next((b for b in (per(self.mean).min(), per(self.high).min()) if np.isfinite(b)), 0.0)
        dearest = np.where(np.isinf(found), DEAR * best, found).max(axis=1, keepdims=True)
        return np.where(np.isinf(found), dearest, found)

    def _saved(self, mean: np.ndarray, cov: np.ndarray, power: int) -> np.ndarray:
        """What each key saves as a pick, for each row of means."""
        from scipy.special import ndtr

        cost, margin = self._known_cost(), self.goal.margin
        if self.base is not None:
            b = self.base
            sd = np.sqrt(np.maximum(np.diag(cov) + cov[b, b] - 2 * cov[:, b], 1e-24))
            inside = ndtr((mean - mean[:, [b]] + margin) / sd)
            return (cost[b] - cost) * np.where(np.arange(len(cost)) == b, 1.0, inside)
        inside = np.ones((len(mean), len(cost)))
        worlds = normals(len(cost), power, seed=1) @ root(cov)  # of all qualities, round their means
        for k in range(len(cost)) if len(cost) > 1 else ():  # its own quality is exact, given those of the others
            rest = np.arange(len(cost)) != k
            slope = np.linalg.pinv(cov[np.ix_(rest, rest)], hermitian=True) @ cov[rest, k]
            sd = np.sqrt(max(cov[k, k] - slope @ cov[rest, k], 1e-24))
            best = (mean[:, None, rest] + worlds[None][:, :, rest]).max(axis=2)
            inside[:, k] = ndtr((mean[:, [k]] + worlds[:, rest] @ slope + self.goal.margin - best) / sd).mean(axis=1)
        return (cost.max() - cost) * inside

    def hopeful(self) -> list[str]:
        """The keys other than the base, the most hopeful first: those that may be in by the optimistic end of their
        quality and cost, the best first. A key with no cost evidence has the most hopeful cost there is."""
        high, low = self.high, np.nan_to_num(self.lowest, nan=0.0)
        if self.goal.kind == "best_under_cost":
            rank = [(not e, -h) for e, h in zip(self.eligible, high)]
        elif self.goal.kind == "cost_per_accepted":
            rank = [(False, c / h if h > 0 else np.inf) for c, h in zip(low, high)]
        else:
            target = (self.mean[self.base] if self.base is not None else self.mean.max()) - self.goal.margin
            rank = [(h < target, c) for c, h in zip(low, high)]
        order = sorted(range(len(self.keys)), key=lambda i: (*rank[i], i))
        return [self.keys[i] for i in order if i != self.base]
