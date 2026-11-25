"""Quality and cost, as plain normals, read from a state of the main belief (`belief.state`).

A run's quality is read as `belief.state` predicts it: on the logit scale it is the row's linear predictor, and for a
score also the noise of a run, which is integrated out. Its derivative by the linear predictor is taken where the belief
stands, so the mean quality of some keys is one joint normal, and what one more run would tell is the exact update of
that normal. Dollars are read as the cost head's log normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.special import expit

from ..belief import design as rows_of
from ..belief.lookahead import _info
from ..belief.state import _GW, _GX, FitState, HeadState
from ..types import Configuration, Task

Pair = tuple[str, str]  # (key, task)
CHUNK = 512  # the most rows whose variances are worked out at once
SUCCESS = "success"


@dataclass(frozen=True)
class Subject:
    """What a key is in the belief: the configuration of its runs, the nodes of its candidate and the score its quality
    is read from. With no score, its quality is the chance that a run is accepted."""

    config: Configuration
    nodes: tuple[str, ...] = ()
    score: str | None = None
    factors: tuple[str, ...] = ()
    flow: str | None = None

    @property
    def head(self) -> str:
        """The name of the head its quality is read from."""
        return SUCCESS if self.score is None else f"score:{self.score}"


def empty_state(config: Mapping[str, Any] | None = None) -> FitState:
    """The belief before any run: every head at its prior."""
    return FitState(Path("main"), heads={}, design={}, meta={
        "fit": "main", "model_options": {rows_of.SEAT_KEY: rows_of.seat_rule(config)}})


class Rows:
    """Rows of one head: the nodes it has fitted, by the factor of their covariance, and every node it has not seen as a
    normal of its own."""

    def __init__(self, head: HeadState, rows: Sequence[Sequence[tuple]]) -> None:
        self.head, self.size = head, len(rows)
        known, unseen, _, sd = head.matrices(rows)
        self.known = known
        self.unseen = sparse.csr_matrix(unseen @ sparse.diags(sd)) if len(sd) else unseen
        self.mean = np.asarray(known @ head.mean).ravel() if head.nodes else np.zeros(len(rows))

    def factor(self, weights: sparse.csr_matrix) -> np.ndarray:
        """A, with A A' the covariance of some sums of the rows."""
        parts = [np.asarray((weights @ self.known) @ self.head.U)] if self.head.nodes else []
        parts += [(weights @ self.unseen).toarray()]
        return np.hstack(parts)

    def variance(self) -> np.ndarray:
        """The variance of each row."""
        out = np.zeros(self.size)
        every = sparse.identity(self.size, format="csr")
        for lo in range(0, self.size, CHUNK):
            out[lo:lo + CHUNK] = np.sum(self.factor(every[lo:lo + CHUNK]) ** 2, axis=1)
        return out


@dataclass
class Quality:
    """The quality of some pairs: the mean of each, its derivative by the linear predictor, and the variance one more
    run of it has there. `parts` are the rows by head, with the pairs each of them holds."""

    at: dict[Pair, int]
    mean: np.ndarray
    slope: np.ndarray
    noise: np.ndarray
    parts: list[tuple[np.ndarray, Rows]]

    def select(self, weights: np.ndarray) -> list[np.ndarray]:
        """The factor of the covariance of some weighted sums of qualities, by head."""
        return [rows.factor(sparse.csr_matrix(weights[:, held] * self.slope[held])) for held, rows in self.parts]

    def sd(self) -> np.ndarray:
        """The sd of the quality of each pair."""
        out = np.zeros(len(self.mean))
        for held, rows in self.parts:
            out[held] = np.abs(self.slope[held]) * np.sqrt(rows.variance())
        return out

    def moved(self, weights: np.ndarray, pairs: Sequence[Pair]) -> np.ndarray:
        """By how much one run on every pair, all together, lowers the covariance of some weighted sums."""
        out = np.zeros((len(weights), len(weights)))
        where = [self.at[p] for p in pairs]
        for held, rows in self.parts:
            place = {int(i): n for n, i in enumerate(held)}
            seen = [i for i in where if i in place]
            if not seen:
                continue
            pick = sparse.csr_matrix((np.ones(len(seen)), (np.arange(len(seen)), [place[i] for i in seen])),
                                     shape=(len(seen), len(held)))
            run = rows.factor(pick)
            between = rows.factor(sparse.csr_matrix(weights[:, held] * self.slope[held])) @ run.T
            out += between @ np.linalg.solve(run @ run.T + np.diag(self.noise[seen]), between.T)
        return (out + out.T) / 2


@dataclass
class Cost:
    """The dollars of some pairs, each a sum of log normals: `share` (pairs, rows) times exp of each row."""

    at: dict[Pair, int]
    share: sparse.csr_matrix
    rows: Rows
    noise: np.ndarray
    _cov: np.ndarray | None = None

    def mean(self) -> np.ndarray:
        """The mean dollars of each pair."""
        return np.asarray(self.share @ np.exp(self.rows.mean + (np.diag(self.covariance()) + self.noise) / 2)).ravel()

    def covariance(self) -> np.ndarray:
        """Of the rows, (R, R)."""
        if self._cov is None:
            factor = self.rows.factor(sparse.identity(self.rows.size, format="csr"))
            self._cov = factor @ factor.T
        return self._cov

    def spread(self, weights: np.ndarray) -> np.ndarray:
        """The sd of the log of each weighted sum of the pairs' dollars, for a log normal with its mean and variance."""
        cov, at = self.covariance(), np.exp(self.rows.mean + (np.diag(self.covariance()) + self.noise) / 2)
        out = np.zeros(len(weights))
        for i, row in enumerate(np.asarray(weights @ self.share)):
            held = np.flatnonzero(row)
            dollars = row[held] * at[held]
            total = math.fsum(dollars)
            if total > 0:
                more = dollars @ np.expm1(cov[np.ix_(held, held)]) @ dollars / total ** 2
                out[i] = math.sqrt(math.log1p(max(0.0, more)))
        return out

    def draws(self, weights: np.ndarray, n: int, rng: Any) -> np.ndarray:
        """Joint draws of the weighted sums of the pairs' mean dollars, (n, K)."""
        eta = self.rows.mean + rng.standard_normal((n, self.rows.size)) @ root(self.covariance()).T
        return np.exp(eta + self.noise / 2) @ np.asarray(weights @ self.share).T


def root(cov: np.ndarray) -> np.ndarray:
    """R, with R R' a covariance."""
    values, vectors = np.linalg.eigh(cov)
    return vectors * np.sqrt(np.clip(values, 0.0, None))


@dataclass
class Reads:
    """A state, and what each key and each task is in it."""

    state: FitState
    subjects: Mapping[str, Subject]
    task_of: Callable[[str, str], Task]
    _heads: dict[str, HeadState] = field(default_factory=dict, repr=False)
    _plans: dict[Any, dict] = field(default_factory=dict, repr=False)
    _quality: dict[frozenset[Pair], Quality] = field(default_factory=dict, repr=False)
    _cost: dict[tuple[Pair, ...], Cost] = field(default_factory=dict, repr=False)

    def head(self, name: str) -> HeadState:
        """A head of the state; one that was not fitted stands at its prior."""
        if name in self.state.heads:
            return self.state.heads[name]
        if name not in self._heads:
            self._heads[name] = HeadState(name, {}, [], None, self.state.fit_id, seed_key=self.state.seed_key)
        return self._heads[name]

    def plan(self, key: str, task: Task) -> dict:
        """The rows of a key, without the task part."""
        subject, effort = self.subjects[key], self.state.effort_for(task)
        if (key, effort) not in self._plans:
            self._plans[key, effort] = self.state._plan(subject.config, effort, subject.factors, subject.flow,
                                                        subject.nodes)
        return self._plans[key, effort]

    def quality(self, pairs: Sequence[Pair]) -> Quality:
        """The quality of some pairs."""
        which = frozenset(pairs)
        if which not in self._quality:
            if len(self._quality) > 8:
                self._quality.clear()
            self._quality[which] = self._read_quality(sorted(which))
        return self._quality[which]

    def _read_quality(self, pairs: Sequence[Pair]) -> Quality:
        at = {p: i for i, p in enumerate(pairs)}
        mean, slope, noise = np.zeros(len(pairs)), np.zeros(len(pairs)), np.ones(len(pairs))
        by_head: dict[str, list[Pair]] = {}
        for pair in pairs:
            by_head.setdefault(self.subjects[pair[0]].head, []).append(pair)
        parts = []
        for name, some in sorted(by_head.items()):
            head, held = self.head(name), np.array([at[p] for p in some])
            rows = []
            for key, task in some:
                found = self.task_of(key, task)
                rows.append([*self.state.task_terms(found), *self.plan(key, found)["run"]])
            made = Rows(head, rows)
            var = made.variance()
            if name == SUCCESS:
                at_logit, v, by = made.mean, var, 1.0
                noise[held] = [1.0 / _info(x) for x in made.mean]
            else:
                at_logit, v, by = head.center + head.scale * made.mean, head.scale ** 2 * (var + head.sigma ** 2), \
                    head.scale
                noise[held] = head.sigma ** 2
            p = expit(at_logit[:, None] + np.sqrt(v)[:, None] * _GX)
            mean[held], slope[held] = p @ _GW, by * ((p * (1 - p)) @ _GW)
            parts.append((held, made))
        return Quality(at, mean, slope, noise, parts)

    def cost(self, pairs: Sequence[Pair]) -> Cost:
        """The dollars of some pairs."""
        which = tuple(sorted(set(pairs)))
        if which not in self._cost:
            if len(self._cost) > 8:
                self._cost.clear()
            self._cost[which] = self._read_cost(which)
        return self._cost[which]

    def _read_cost(self, pairs: Sequence[Pair]) -> Cost:
        head = self.state.heads["cost"]
        index: dict[tuple, int] = {}
        which, row, share = [], [], []
        for i, (key, name) in enumerate(pairs):
            task = self.task_of(key, name)
            plan, reach = self.plan(key, task), self._reach(key, task)
            for (piece, k), rest in plan["cost"].items():
                terms = tuple(head.row_terms([*self.state.task_terms(task), *rest]))
                which.append(i)
                row.append(index.setdefault(terms, len(index)))
                share.append(plan["st"].widths[piece] * reach.get((piece, k), 1.0))
        rows = [list(terms) for terms in index]
        return Cost({p: i for i, p in enumerate(pairs)},
                    sparse.csr_matrix((share, (which, row)), shape=(len(pairs), len(rows))), Rows(head, rows),
                    np.array([head.noise_variance(terms) for terms in rows]))

    def _reach(self, key: str, task: Task) -> Mapping[Any, float]:
        """How often each piece is run in each round; 1 without gates."""
        if not self.plan(key, task)["st"].gates:
            return {}
        subject = self.subjects[key]
        return self.state._predict_many(task, [subject.config], None, None, subject.factors)[0][1]["reach"]
