"""Quality and cost, read from a state of the main belief (`belief.state`).

A run's quality is read as `belief.state` predicts it: on the logit scale it is the row's linear predictor, and for a
score also the noise of a run, which is integrated out. The mean quality of some keys is the mean over tasks of that,
for the joint posterior of their rows: one normal, or the draws of a head that was sampled. What one more run would tell
is the best linear update of it. Dollars are read as the cost head's log normal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numpy.polynomial.hermite_e import hermevander
from scipy import sparse
from scipy.special import expit

from ..belief import design as rows_of
from ..belief.forest import scale_group
from ..belief.lookahead import _info
from ..belief.state import _GW, _GX, N_DRAWS, FitState, HeadState, _seed, normal_mean
from ..types import Configuration, Task

Pair = tuple[str, str]  # (key, task)
CHUNK = 512  # the most rows whose covariances are worked out at once
SUCCESS = "success"
ORDERS = len(_GX)
# The Hermite polynomials at the nodes of the rule, scaled so that each has a mean square of 1.
HERMITE = hermevander(_GX, ORDERS - 1) / np.sqrt([math.factorial(k) for k in range(ORDERS)])
COPIES = 8  # how many draws of what a sampled head has not seen go with each of its draws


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
        self.head, self.size, self.terms = head, len(rows), rows
        known, unseen, _, sd = head.matrices(rows)
        self.known = known
        self.unseen = sparse.csr_matrix(unseen @ sparse.diags(sd)) if len(sd) else unseen
        self.mean = np.asarray(known @ head.mean).ravel() if head.nodes else np.zeros(len(rows))

    def factor(self, weights: sparse.csr_matrix) -> np.ndarray:
        """A, with A A' the covariance of some sums of the rows."""
        parts = [np.asarray((weights @ self.known) @ self.head.U)] if self.head.nodes else []
        parts += [(weights @ self.unseen).toarray()]
        return np.hstack(parts)


@dataclass
class Part:
    """The rows of one head behind the quality of some pairs. A pair's linear predictor is the sum of the rows that
    `pick` (pairs, rows) names, and `of` is the quality there, with the noise of a run integrated out."""

    held: np.ndarray  # the places of the pairs
    rows: Rows
    pick: sparse.csr_matrix
    noise: float = 0.0  # the variance of a run's score, on the scale of the linear predictor
    center: float = 0.0
    scale: float = 1.0

    def of(self, eta: np.ndarray) -> np.ndarray:
        """The quality where the linear predictor is `eta`."""
        if not self.noise:
            return expit(self.center + self.scale * eta)
        sd = math.sqrt(self.noise)
        return sum(w * expit(self.center + self.scale * (eta + sd * x)) for x, w in zip(_GX, _GW))


class Normal(Part):
    """Those of a head whose posterior is a normal. `coef` has the quality in Hermite polynomials of the standardized
    linear predictor, so the covariance of two qualities is a sum over the orders."""

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """The mean and the sd of the quality of each pair."""
        at, var = np.asarray(self.pick @ self.rows.mean), np.zeros(len(self.held))
        for lo in range(0, len(var), CHUNK):
            var[lo:lo + CHUNK] = np.sum(self.rows.factor(self.pick[lo:lo + CHUNK]) ** 2, axis=1)
        self.sd = np.sqrt(np.maximum(var, 1e-24))
        q = self.of(at[:, None] + self.sd[:, None] * _GX)
        self.coef = (q * _GW) @ HERMITE
        return q @ _GW, np.sqrt(np.sum(self.coef[:, 1:] ** 2, axis=1))

    @cached_property
    def factor(self) -> np.ndarray:
        """F, with F F' the covariance of the pairs' linear predictors."""
        return self.rows.factor(self.pick)

    def covariance(self, weights: sparse.csr_matrix) -> np.ndarray:
        """Of some weighted sums of the qualities."""
        terms = [weights @ sparse.diags(self.coef[:, k]) for k in range(1, ORDERS)]
        out, scaled = np.zeros((weights.shape[0],) * 2), self.factor / self.sd[:, None]
        for lo in range(0, len(scaled), CHUNK):
            same = scaled[lo:lo + CHUNK] @ scaled.T
            power = np.ones_like(same)
            for term in terms:
                power *= same
                out += (term[:, lo:lo + CHUNK] @ (term @ power.T).T)
        return out

    def sums(self, weights: sparse.csr_matrix) -> np.ndarray:
        """A, with A B' the covariance of some weighted sums of the qualities and some pairs' linear predictors, where B
        is `linear` of the pairs."""
        return weights @ sparse.diags(self.coef[:, 1] / self.sd) @ self.factor

    def linear(self, places: Sequence[int]) -> np.ndarray:
        """B, with B B' the covariance of some pairs' linear predictors."""
        return self.factor[list(places)]

    def draws(self, n: int, rng: Any, same: bool = False) -> np.ndarray:
        """Joint draws of the rows, (n, rows). With `same`, they do not depend on the order of the head's nodes."""
        some = self.rows.factor(sparse.identity(self.rows.size, format="csr"))
        some = root(some @ some.T) if some.shape[1] > some.shape[0] else some
        if same:
            vectors, values, _ = np.linalg.svd(some, full_matrices=False)
            return self.rows.mean + ((rng.standard_normal((n, self.rows.size)) @ vectors) * values) @ vectors.T
        return self.rows.mean + rng.standard_normal((n, some.shape[1])) @ some.T


class Sampled(Part):
    """Those of a head that was sampled. Its posterior is its draws, each with some draws of every node that it has not
    seen at that draw's scales. The mean is worked out over those nodes, as `belief.state` does it."""

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        """The mean and the sd of the quality of each pair."""
        known, unseen, names, _ = self.rows.head.matrices(self.rows.terms)
        at = np.asarray(known @ self.rows.head.draws) if self.rows.head.nodes else np.zeros((self.rows.size, N_DRAWS))
        scales = np.array([self.rows.head.scale_draws(scale_group(v)) for v in names]).reshape(len(names), N_DRAWS)
        self.atoms, mine = at, self.pick @ unseen
        if names:
            z = np.array([np.random.default_rng(_seed(self.rows.head.seed_key, self.rows.head.name, v))
                          .standard_normal((COPIES // 2, N_DRAWS)) for v in names])
            z = np.concatenate([z, -z], axis=1) * scales[:, None, :]
            self.atoms = np.tile(at, COPIES) + np.asarray(unseen @ z.reshape(len(names), -1))
        eta, s2 = np.asarray(self.pick @ at), np.asarray(mine.multiply(mine) @ scales ** 2)
        mean = np.array([normal_mean(expit, e, v).mean() for e, v in zip(eta, s2)])
        return mean, np.array([np.std(self._at(i)) for i in range(self.pick.shape[0])])

    def _at(self, place: int) -> np.ndarray:
        return self.of(np.asarray(self.pick[place] @ self.atoms).ravel())

    def covariance(self, weights: sparse.csr_matrix) -> np.ndarray:
        """Of some weighted sums of the qualities."""
        some = self.sums(weights)
        return some @ some.T

    def sums(self, weights: sparse.csr_matrix) -> np.ndarray:
        """A, with A B' the covariance of some weighted sums of the qualities and some pairs' linear predictors, where B
        is `linear` of the pairs."""
        out = np.zeros((weights.shape[0], self.atoms.shape[1]))
        for i, row in enumerate(weights):
            for place, w in zip(row.indices, row.data):
                out[i] += w * self._at(place)
        return (out - out.mean(axis=1, keepdims=True)) / math.sqrt(out.shape[1])

    def linear(self, places: Sequence[int]) -> np.ndarray:
        """B, with B B' the covariance of some pairs' linear predictors."""
        out = np.asarray(self.pick[list(places)] @ self.atoms)
        return (out - out.mean(axis=1, keepdims=True)) / math.sqrt(out.shape[1])

    def draws(self, n: int, rng: Any, same: bool = False) -> np.ndarray:
        """Joint draws of the rows, (n, rows): some of those that the posterior is, with `same` or without."""
        return self.atoms[:, rng.integers(self.atoms.shape[1], size=n)].T


@dataclass
class Quality:
    """The quality of some pairs: the mean and the sd of each, and the variance that one more run of it has at the
    linear predictor. `parts` are the rows by head."""

    at: dict[Pair, int]
    mean: np.ndarray
    sd: np.ndarray
    noise: np.ndarray
    parts: list[Normal | Sampled]
    _cov: dict[bytes, np.ndarray] = field(default_factory=dict, repr=False)

    def covariance(self, weights: np.ndarray) -> np.ndarray:
        """Of some weighted sums of the qualities."""
        which = weights.tobytes()
        if which not in self._cov:
            out = np.zeros((len(weights), len(weights)))
            for part in self.parts:
                out += part.covariance(sparse.csr_matrix(weights[:, part.held]))
            self._cov[which] = (out + out.T) / 2
        return self._cov[which].copy()

    def draws(self, weights: np.ndarray, n: int, rng: Any, same: bool = False) -> np.ndarray:
        """Joint draws of some weighted sums of the qualities, (n, K). With `same`, they do not depend on the order of
        a head's nodes."""
        out = np.zeros((n, len(weights)))
        for part in self.parts:
            some = part.draws(n, rng, same).T
            for i, row in enumerate(sparse.csr_matrix(weights[:, part.held])):
                out[:, i] += row.data @ part.of(np.asarray(part.pick[row.indices] @ some)) if row.nnz else 0.0
        return out

    def moved(self, weights: np.ndarray, pairs: Sequence[Pair]) -> np.ndarray:
        """By how much one run on every pair, all together, lowers the covariance of some weighted sums."""
        out = np.zeros((len(weights), len(weights)))
        where = [self.at[p] for p in pairs]
        for part in self.parts:
            place = {int(i): n for n, i in enumerate(part.held)}
            seen = [i for i in where if i in place]
            if not seen:
                continue
            run = part.linear([place[i] for i in seen])
            between = part.sums(sparse.csr_matrix(weights[:, part.held])) @ run.T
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
        mean, sd, noise = np.zeros(len(pairs)), np.zeros(len(pairs)), np.ones(len(pairs))
        by_head: dict[str, list[int]] = {}
        for i, (key, _) in enumerate(pairs):
            by_head.setdefault(self.subjects[key].head, []).append(i)
        parts = []
        for name, held in sorted(by_head.items()):
            head = self.head(name)
            index: dict[tuple, int] = {}  # the rows: one for each task and one for each key, which a pair sums
            for i in held:
                for terms in self._terms(*pairs[i]):
                    index.setdefault(terms, len(index))
            at = [index[terms] for i in held for terms in self._terms(*pairs[i])]
            pick = sparse.csr_matrix((np.ones(len(at)), at, np.arange(0, len(at) + 1, 2)),
                                     shape=(len(held), len(index)))
            made = Rows(head, [list(terms) for terms in index])
            here, where = np.array(held), np.asarray(pick @ made.mean)
            if name == SUCCESS:
                part = (Normal if head.scale_rows is None else Sampled)(here, made, pick)
                noise[here] = [1.0 / _info(x) for x in where]
            else:
                part = Normal(here, made, pick, head.sigma ** 2, head.center, head.scale)
                noise[here] = head.sigma ** 2
            mean[here], sd[here] = part.read()
            parts.append(part)
        return Quality({p: i for i, p in enumerate(pairs)}, mean, sd, noise, parts)

    def _terms(self, key: str, name: str) -> tuple[tuple, tuple]:
        """The two rows of a pair: that of its task and that of its key."""
        task = self.task_of(key, name)
        return tuple(self.state.task_terms(task)), tuple(self.plan(key, task)["run"])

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
