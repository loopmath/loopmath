"""A fake of every interface: small, correct and slow. They run the whole loop in tests, and `FakeEngine` is the engine
to fall back on and the yardstick for the real one.

Nothing here is kept on disk: a fake log or store that is given a folder keeps what it holds for the life of the process,
under that folder's name, so that one command sees what the one before it wrote.
"""

from __future__ import annotations

import math
import threading
from statistics import NormalDist
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import answers, goals, lines, state as st
from . import prices as price_tables
from .canon import sha256
from .experiment import Candidate, Experiment
from .fold import Folded, fold
from .interfaces import Design, NotBuilt, ScoreInput, ScoreResult
from .lines import AppendReport, Line, Snapshot
from .readings import scoring_evidence
from .state import LoopState, Overview, RunRow
from .values import same_json

# The log and the store.


class FakeLog:
    """Lines in memory, with the append and read rules of `lines`. It writes to the first folder and reads the others;
    with no folder it is a log of its own that nobody else sees. Writers of one folder wait for each other.

    A log with a folder is shared by folder for the life of the process, as a folder on disk is: two applications
    built on one home see one log, and its lines stay in memory until the process ends. Who plays many experiments
    in one process builds each application with no home, so that each has a log of its own."""

    _kept: dict[str, tuple[dict[str, bytes], dict[str, bytes], Any]] = {}

    def __init__(self, folders: Sequence[Any] = (), *, writer: str = "fake", others: "Sequence[FakeLog]" = ()) -> None:
        self.writer = writer
        self.files: dict[str, bytes] = {}
        self.docs: dict[str, bytes] = {}
        self.lock = threading.RLock()
        self.others = list(others)
        if folders:
            self.files, self.docs, self.lock = FakeLog._kept.setdefault(str(folders[0]), ({}, {}, self.lock))
            self.others += [FakeLog([x]) for x in folders[1:]]

    def _all(self) -> list[tuple[str, bytes]]:
        out = sorted(self.files.items())
        for other in self.others:
            out += other._all()
        return out

    def snapshot(self) -> Snapshot:
        """Everything read at one moment."""
        with self.lock:
            return lines.read(self._all(), self.attached)

    def read(self, kinds: Iterable[str] | None = None) -> list[Line]:
        """The lines that can be used."""
        return self.snapshot().of(kinds)

    def stamp(self) -> str:
        """The digest of the snapshot."""
        return self.snapshot().stamp

    def diagnostics(self) -> list[dict[str, Any]]:
        """What reading found."""
        return self.snapshot().problems

    def append(self, new: Sequence[Line], expect: str | None = None) -> AppendReport:
        """Append lines."""
        with self.lock:
            return self._append(new, expect)

    def _append(self, new: Sequence[Line], expect: str | None) -> AppendReport:
        before = self.snapshot()
        if expect is not None and expect != before.stamp:
            return AppendReport(moved=True, stamp=before.stamp)
        write, items = lines.plan_append(before, new, self.attached)
        name = f"{self.writer}.jsonl"
        data = self.files.get(name, b"")
        if data and write and not data.endswith(b"\n"):
            data += b"\n"  # what was torn is a line of its own from here on, and is refused by itself
        if write:
            self.files[name] = data + b"".join(lines.to_bytes(line) for line in write)
        return AppendReport(items, False, self.stamp())

    def repair(self) -> list[str]:
        """Cut a torn last line of this log's own file."""
        name = f"{self.writer}.jsonl"
        with self.lock:
            data = self.files.get(name, b"")
            rest = lines.split(data)[1]
            if not rest:
                return []
            self.files[name] = data[:len(data) - len(rest)]
        return [name]

    def attach(self, data: bytes) -> str:
        """Keep a file."""
        sha = sha256(data)
        with self.lock:  # it is part of the snapshot of every line that names it
            self.docs[sha] = data
        return sha

    def attached(self, sha: str) -> bytes | None:
        """The bytes of an attached file."""
        for held in (self, *self.others):
            data = held.docs.get(sha) if held is self else held.attached(sha)
            if data is not None:
                return data
        return None


class FakeStore:
    """Documents in memory, made by `fold`."""

    _kept: dict[str, "FakeStore"] = {}

    def __init__(self, home: Any = None) -> None:
        self.folds = 0  # how often the log was folded, for tests
        self._folded = Folded({})
        self._answers: dict[str, dict[str, Any]] = {}
        self._by_id: dict[str, dict[str, Any]] = {}
        if home is not None:
            self.__dict__ = FakeStore._kept.setdefault(str(home), self).__dict__

    @property
    def as_of(self) -> dict[str, Any]:
        """What the last refresh gave."""
        return dict(self._folded.as_of)

    def refresh(self, log: Any, prices: Any) -> dict[str, Any]:
        """Fold the log again when it or the price table changed."""
        snapshot = log.snapshot()
        now = (snapshot.stamp, price_tables.digest(prices))
        if now != (self._folded.as_of.get("log"), self._folded.as_of.get("prices")):
            self._folded = fold(snapshot, log.attached, prices)
            self.folds += 1
        return self.as_of

    def rebuild(self, log: Any, prices: Any) -> dict[str, Any]:
        """Throw away what was folded and fold again. The answers stay."""
        self._folded = Folded({})
        return self.refresh(log, prices)

    def experiment(self, id: str) -> Experiment:
        """One experiment."""
        return self._folded.experiments[id]

    def experiments(self) -> list[Experiment]:
        """Every experiment, by id."""
        return [e for _, e in sorted(self._folded.experiments.items())]

    def runs(self, experiment: str | None) -> list[Mapping[str, Any]]:
        """The documents of an experiment's runs, or of every run."""
        held = self._folded.documents
        return list(held.values()) if experiment is None else [held[r] for r in self._folded.of.get(experiment, ())]

    def run(self, id: str) -> Mapping[str, Any]:
        """The document of a run."""
        return self._folded.documents[id]

    def decisions(self, experiment: str | None) -> list[Line]:
        """The decision lines of an experiment, or all."""
        return [d for d in self._folded.decisions if experiment is None or d.get("experiment") == experiment]

    def setup_lines(self, experiment: str | None) -> list[Line]:
        """The experiment lines of an experiment with those that name none."""
        return [s for s in self._folded.setup if s.get("experiment") in (None, experiment)]

    def cached(self, key: str) -> dict[str, Any] | None:
        """The answer under a key."""
        return self._answers.get(key)

    def cache(self, key: str, answer: Mapping[str, Any]) -> None:
        """Cache an answer."""
        self._answers[key] = self._by_id[answer["id"]] = dict(answer)

    def answer(self, id: str) -> dict[str, Any] | None:
        """An answer that was cached, by its id."""
        return self._by_id.get(id)

    def report(self) -> list[dict[str, Any]]:
        """What was refused and what waits."""
        return list(self._folded.report)


# The stations.

SCORER_SD = 0.05  # the sd of a quality that rests on one reading with no sd of its own


class FakeObservedRunScorer:
    """Use the observed outcome where available. Estimate other qualities from the mean and spread of judge readings."""

    def score(self, given: ScoreInput) -> ScoreResult:
        """Score runs."""
        by_run: dict[str, list[Mapping[str, Any]]] = {}
        by_judge: dict[str, int] = {}
        direct, judged = scoring_evidence(given.readings)
        for reading in judged:
            if reading["run"] not in direct:
                by_run.setdefault(reading["run"], []).append(reading)
            by_judge[reading["judge"]] = by_judge.get(reading["judge"], 0) + 1
        quality, cut = dict(direct), []
        for run, several in sorted(by_run.items()):
            values = [r["value"] for r in several]
            mean = math.fsum(values) / len(values)
            if len(values) > 1:
                spread = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
                sd = max(spread, SCORER_SD) / math.sqrt(len(values))
            else:
                sd = several[0]["sd"] if several[0].get("sd") is not None else SCORER_SD
            inside = min(1.0, max(0.0, mean))
            if inside != mean:
                cut.append(run)
            quality[run] = (inside, sd)
        judges = {j: {"bias": 0.0, "noise": SCORER_SD, "readings": n} for j, n in sorted(by_judge.items())}
        return ScoreResult(quality, tuple(cut), tuple(given.skipped), judges)


FakeScorer = FakeOutcomeScorer = FakeObservedRunScorer


class FakeDesigner:
    """One key per name, and no columns."""

    def design(self, experiment: Experiment, observed: Sequence[str]) -> Design:
        """The design of an experiment."""
        names = list(dict.fromkeys([*experiment.names, *sorted(observed)]))
        return Design(keys={n: n for n in names}, listed=tuple(experiment.names),
                      parts={c.name: dict(c.parts) for c in experiment.candidates},
                      cost_hints={c.name: c.cost_hint_usd for c in experiment.candidates
                                  if c.cost_hint_usd is not None})


class FakeEngine:
    """An exact normal model. The quality of a run is its key's mean plus its task's shift plus normal noise of known
    size; a key's mean and a task's shift have normal priors. The dollars of a run are log normal around its key's own
    level, with a known spread and no prior; a run that cost nothing counts as free."""

    name = "fake"

    def __init__(self, experiment: Experiment, design: Design, statements: Sequence[Mapping[str, Any]] = (),
                 prices: Any = None, *, noise: float | None = None, mean: float = 0.5, mean_sd: float = 0.3,
                 task_sd: float = 0.2, cost_sd: float = 0.5) -> None:
        self.experiment, self.design, self.fit_kind = experiment, design, "quick"
        self.noise = noise if noise is not None else (0.5 if experiment.goal.kind == "cost_per_accepted" else 0.1)
        self.cost_sd = cost_sd
        self.keys = list(dict.fromkeys(design.keys.values()))
        self.tasks = [*experiment.tasks, *experiment.held_back]
        self._row = {k: i for i, k in enumerate(self.keys)}
        self._column = {t: len(self.keys) + i for i, t in enumerate(self.tasks)}
        self._rows: dict[str, RunRow] = {}
        size = len(self.keys) + len(self.tasks)
        self._prior = np.zeros((size, size))
        self._prior[np.diag_indices(size)] = [1 / mean_sd ** 2] * len(self.keys) + [1 / task_sd ** 2] * len(self.tasks)
        self._pull = np.zeros(size)
        self._pull[:len(self.keys)] = mean / mean_sd ** 2
        self._notes: list[str] = []
        self._cost_said: dict[str, list[tuple[float, float]]] = {}
        for statement in statements:
            self._state(statement)
        self._fitted: tuple[np.ndarray, np.ndarray] | None = None

    def _state(self, statement: Mapping[str, Any]) -> None:
        """Take a stated prior on a candidate, or on a candidate against another, as one more observation."""
        name, versus = statement.get("candidate"), statement.get("versus")
        if statement["about"] != "quality" or name not in self.design.keys or \
                (versus is not None and versus not in self.design.keys) or statement.get("part") is not None:
            self._notes.append("a stated prior on "
                               f"{name if statement.get('part') is None else statement['part']} was not used: this "
                               "engine takes priors on the quality of a candidate")
            return
        x = np.zeros(len(self._pull))
        x[self._row[self.design.key_of(name)]] = 1.0
        if versus is not None:
            x[self._row[self.design.key_of(versus)]] -= 1.0
        self._prior += np.outer(x, x) / statement["sd"] ** 2
        self._pull += x * statement["value"] / statement["sd"] ** 2

    def add(self, rows: Sequence[RunRow]) -> None:
        """Take more runs."""
        for row in rows:
            if row.key not in self._row or row.task not in self._column:
                raise ValueError(f"run {row.run!r}: key {row.key!r} or task {row.task!r} is not in the design")
            self._rows.setdefault(row.run, row)
        self._fitted = None

    # The posterior of the key means and the task shifts together.

    def _x(self, key: str, task: str) -> np.ndarray:
        x = np.zeros(len(self._pull))
        x[self._row[key]] = x[self._column[task]] = 1.0
        return x

    def _posterior(self) -> tuple[np.ndarray, np.ndarray]:
        if self._fitted is None:
            precision, pull = self._prior.copy(), self._pull.copy()
            for _, row in sorted(self._rows.items()):
                x, w = self._x(row.key, row.task), 1 / (self.noise ** 2 + row.quality_sd ** 2)
                precision += w * np.outer(x, x)
                pull += w * row.quality * x
            cov = np.linalg.inv(precision)
            cov = (cov + cov.T) / 2
            self._fitted = cov @ pull, cov
        return self._fitted

    def _reads(self, keys: Sequence[str], tasks: Sequence[str] | None) -> np.ndarray:
        """One row per key: its mean quality on some tasks as a sum of the parameters."""
        tasks = list(self.experiment.tasks) if tasks is None else list(tasks)
        weights = np.array([self.experiment.weight(t) for t in tasks], float)
        out = np.zeros((len(keys), len(self._pull)))
        for i, key in enumerate(keys):
            out[i, self._row[key]] = 1.0
            for task, weight in zip(tasks, weights / weights.sum()):
                out[i, self._column[task]] += weight
        return out

    # The thin part.

    def normal(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The joint normal of the keys' mean quality."""
        mean, cov = self._posterior()
        a = self._reads(keys, tasks)
        return a @ mean, a @ cov @ a.T

    def q(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> np.ndarray:
        """The mean quality of each key."""
        return self.normal(keys, tasks)[0]

    def by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """The quality of each key on each task."""
        each = [self.normal(keys, [t]) for t in tasks]
        mean = np.array([m for m, _ in each]).T.reshape(len(keys), len(tasks))
        sd = np.array([np.sqrt(np.diag(c)) for _, c in each]).T.reshape(len(keys), len(tasks))
        return mean, sd

    def draws(self, keys: Sequence[str], n: int, rng: Any,
              tasks: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Joint draws of quality and of the mean cost of a run."""
        mean, cov = self.normal(keys, tasks)
        values, vectors = np.linalg.eigh(cov)
        root = vectors * np.sqrt(np.clip(values, 0, None))
        q = mean + rng.standard_normal((n, len(keys))) @ root.T
        z = rng.standard_normal((n, len(keys)))
        c = np.full((n, len(keys)), np.nan)
        for i, key in enumerate(keys):
            found = self._cost(key)
            if found is not None:
                share, at, sd = found
                c[:, i] = share * np.exp(at + sd * z[:, i] + self.cost_sd ** 2 / 2)
        return q, c

    def _cost(self, key: str) -> tuple[float, float, float] | None:
        """The share of a key's runs that cost something, and the mean and sd of the level of their log dollars. None
        with no cost evidence."""
        if not self.support(key)["own_priced_runs"]:
            return None
        usd = [r.usd for _, r in sorted(self._rows.items()) if r.key == key and r.usd is not None]
        logs = [math.log(u) for u in usd if u > 0]
        if not logs:
            return (0.0, 0.0, 0.0)
        return len(logs) / len(usd), math.fsum(logs) / len(logs), self.cost_sd / math.sqrt(len(logs))

    def c(self, keys: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key."""
        found = [self._cost(k) for k in keys]
        return np.array([np.nan if f is None else f[0] * math.exp(f[1] + (f[2] ** 2 + self.cost_sd ** 2) / 2)
                         for f in found])

    def c_interval(self, keys: Sequence[str], level: float) -> tuple[np.ndarray, np.ndarray]:
        """The interval of that mean cost."""
        z = NormalDist().inv_cdf((1 + level) / 2)
        ends = []
        for found in (self._cost(k) for k in keys):
            ends.append((np.nan, np.nan) if found is None else
                        tuple(found[0] * math.exp(found[1] + s * z * found[2] + self.cost_sd ** 2 / 2)
                              for s in (-1, 1)))
        lo, hi = np.array(ends, float).reshape(len(keys), 2).T
        return lo, hi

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
        """This engine does not check."""
        return "not checked"

    def notes(self) -> list[str]:
        """The stated priors that were not used."""
        return list(self._notes)

    # The full part.

    def c_by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> np.ndarray:
        """The mean cost of a run of each key, the same on every task."""
        return np.repeat(self.c(keys)[:, None], len(tasks), axis=1)

    def _planned_noise(self) -> float:
        """The variance of one more scored run: the noise of a run and, on average, of its score."""
        sds = [r.quality_sd ** 2 for r in self._rows.values()]
        return self.noise ** 2 + (math.fsum(sorted(sds)) / len(sds) if sds else 0.0)

    def _after(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """The covariance of the parameters after one run on every pair."""
        _, cov = self._posterior()
        if not pairs:
            return cov
        x = np.array([self._x(k, t) for k, t in pairs])
        gain = np.linalg.solve(x @ cov @ x.T + self._planned_noise() * np.eye(len(pairs)), x @ cov)
        return cov - (x @ cov).T @ gain

    def lookahead_block(self, pairs: Sequence[tuple[str, str]], keys: Sequence[str]) -> np.ndarray:
        """The covariance of the keys' mean quality after one run on every pair of a block, together."""
        a = self._reads(keys, None)
        out = a @ self._after(pairs) @ a.T
        return (out + out.T) / 2

    def lookahead(self, key: str, tasks: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """One more run of a key on each of some tasks, all together."""
        _, before = self.normal(self.keys)
        after = self.lookahead_block([(key, t) for t in tasks], self.keys)
        moved, s = before - after, self._row[key]
        size = math.sqrt(max(0.0, moved[s, s]))
        return (moved[:, s] / size if size else np.zeros(len(self.keys))), np.diag(after).copy()

    def lookahead_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        """The same for single runs."""
        each = [self.lookahead(key, [task]) for key, task in pairs]
        shape = (len(pairs), len(self.keys))
        return np.array([s for s, _ in each]).reshape(shape), np.array([v for _, v in each]).reshape(shape)

    def effects(self) -> list[dict[str, Any]]:
        """Each part's effect: the mean quality of the listed keys that have it, less that of those that do not."""
        out = []
        keys = [k for k in self.design.listed]
        mean, cov = self.normal(keys)
        values = sorted({(p, str(v), _freeze(v)) for k in keys for p, v in (self.design.parts.get(k) or {}).items()})
        for part, shown, frozen in values:
            has = np.array([_freeze((self.design.parts.get(k) or {}).get(part)) == frozen for k in keys])
            if has.all() or not has.any():
                continue
            w = has / has.sum() - ~has / (~has).sum()
            effect, sd = float(w @ mean), float(math.sqrt(max(0.0, w @ cov @ w)))
            out.append({"part": part, "value": shown, "effect": effect, "sd": sd, "lo": effect - 1.645 * sd,
                        "hi": effect + 1.645 * sd})
        return out


def _freeze(value: Any) -> str:
    return repr(value)


LOOKS = goals.Looks(1, 1)  # this policy plans one look at the verdict


class FakePolicy:
    """Runs every candidate on every task `n` times, block by block; then the held back tasks, when a candidate wins on
    the search tasks; then it stops with what `goals.verdict` gives."""

    def __init__(self, n: int = 4, batch: int = 8) -> None:
        self.n, self.batch = n, batch

    def next(self, experiment: Experiment, engine: Any, state: LoopState) -> dict[str, Any]:
        """What to do next."""
        made = answers.decided(experiment, engine, state)
        if made is not None:
            return made
        for purpose, blocks in self._work(experiment, engine, state):
            runs: list[dict[str, Any]] = []
            for block in blocks:
                names = [run["arm"] for run in runs] + [key[0] for key in block]
                if not goals.fits(engine, experiment, state, names):
                    break
                runs += [st.hand_out(experiment, state, key, purpose=purpose) for key in block]
            if runs:
                return answers.next_answer(experiment, engine, state, action="run", runs=runs)
            waiting, taken = state.waiting(), state.outstanding()
            if waiting or taken:
                reason = "runs wait for their score" if waiting else "runs that were taken are not here yet"
                blocking = waiting or ["/".join(key) for key in taken]
                return answers.next_answer(experiment, engine, state, action="wait",
                                           wait={"reason": reason, "blocking": blocking})
        found = goals.verdict(engine, experiment, state, ended="every planned run is made", looks=LOOKS)
        return answers.next_answer(experiment, engine, state, action="stop", stop=found)

    def _work(self, experiment: Experiment, engine: Any, state: LoopState) -> Iterable[tuple[str, list[list[st.Key]]]]:
        yield "search", st.open_blocks(experiment, state, experiment.tasks, self.n)[:self.batch]
        winner = goals.wants_held_back(engine, experiment, state, looks=LOOKS)
        if winner is not None:
            names = [n for n in experiment.names if n in (winner, experiment.base)]
            yield "held_back", st.open_blocks(experiment, state, experiment.held_back, 1, names)[:self.batch]


def no_everything(app: Any) -> None:
    """The fake of the application's `everything`: no engine of everything in the log. A report on everything is whole
    without one."""
    return None


class FakeLiveBelief:
    """Counts: the share of accepted runs of a configuration, and their mean dollars. Runs are `{task, config, accepted,
    usd}`."""

    def __init__(self, runs: Sequence[Mapping[str, Any]] = ()) -> None:
        self.held = [dict(r) for r in runs]

    def _own(self, config: Any) -> list[dict[str, Any]]:
        return [r for r in self.held if r["config"] == config.id]

    def predict(self, task: Any, config: Any, rule: Any = None, *, rescue_usd: float | None = None,
                factors: Sequence[str] = ()) -> Any:
        """The prediction of one configuration."""
        return self.predict_with_draws(task, [config], rule, rescue_usd=rescue_usd, factors=factors)[0][0]

    def predict_many(self, task: Any, configs: Sequence[Any], rule: Any = None, *, rescue_usd: float | None = None,
                     factors: Sequence[str] = ()) -> list[Any]:
        """The predictions of several."""
        return [p for p, _ in self.predict_with_draws(task, configs, rule, rescue_usd=rescue_usd, factors=factors)]

    def predict_with_draws(self, task: Any, configs: Sequence[Any], rule: Any = None, *,
                           rescue_usd: float | None = None, factors: Sequence[str] = ()) -> list[tuple[Any, dict]]:
        """Each prediction with its joint draws."""
        from ..types import Interval, Money, Prediction

        out = []
        for config in configs:
            own = self._own(config)
            a, b = 1.0 + sum(bool(r["accepted"]) for r in own), 1.0 + sum(not r["accepted"] for r in own)
            g = np.sort(np.random.default_rng(goals.SEED).beta(a, b, 400))
            usd = [r["usd"] for r in own if r.get("usd") is not None]
            mean = math.fsum(usd) / len(usd) if usd else 0.0
            ell = mean + (1 - g) * float(rescue_usd or 0.0)
            zero = Interval(0.0, 0.0, 0.0)
            out.append((Prediction(config=config.id, p_success=_interval(g, a / (a + b)),
                                   cost=Money(usd=Interval(mean, mean, mean), tokens=zero),
                                   ell=Money(usd=_interval(ell, float(ell.mean())), tokens=zero),
                                   rounds=Interval(1.0, 1.0, 1.0), per_piece={}, support=len(own)),
                        {"g": g, "ell": ell}))
        return out

    def lookahead(self, task: Any, explore: Any, goal: Any, candidates: Sequence[Any], rule: Any = None, *,
                  rescue_usd: float | None = None) -> Any:
        """What one more run would tell: how often the explored configuration is the better one, and no gain."""
        from ..types import LookaheadResult

        ours, best = (d["g"] for _, d in self.predict_with_draws(task, [explore, goal], rule, rescue_usd=rescue_usd))
        return LookaheadResult(gain_per_run={"usd": None, "success_pp": None, "cost_pct": None, "score": None},
                               p_beats_goal=float(np.mean(ours > best)))

    def conditioned(self, task: Any, config: Any, rule: Any = None, rescue_usd: float | None = None) -> "FakeLiveBelief":
        """The belief after one more run. This fake does not move."""
        return FakeLiveBelief(self.held)

    def support(self, task: Any) -> dict[str, int]:
        """Runs behind a task."""
        return {"task": sum(r["task"] == task.id for r in self.held), "all": len(self.held)}

    def resolve_task(self, task: Any) -> tuple[Any, dict]:
        """The task as given."""
        return task, {"horizon": {"seconds": None, "from": "open", "used": False}, "inherited": {}}

    def task_notes(self, task: Any) -> list[str]:
        """No notes."""
        return []


def _interval(draws: np.ndarray, mean: float) -> Any:
    from ..types import Interval

    lo, hi = np.quantile(draws, [0.1, 0.9])
    return Interval(mean=float(mean), lo=float(lo), hi=float(hi))


class FakeDescriber:
    """The numbers of the belief, and where each candidate lost most to the base."""

    def describe(self, experiment: Experiment | None, engine: Any, state: LoopState | Overview) -> dict[str, Any]:
        """The report."""
        if experiment is None:
            held = [{"id": e.id, "goal": goals.describe_goal(e), "runs": len(state.states[e.id].runs)}
                    for e in state.experiments]
            return answers.describe_answer(None, None, state, numbers={"experiments": held, "runs": len(state.others)})
        observed = sorted({r.arm for i, r in state.runs.items() if st.UNDECLARED in state.counted[i].counts and
                           state.counted[i].used and r.arm in engine.design.keys})
        return answers.describe_answer(
            experiment, engine, state,
            candidates=[answers.candidate_entry(experiment, engine, state, n) for n in (*experiment.names, *observed)],
            tasks=self._tasks(experiment, engine), criteria=answers.criteria_means(experiment, state),
            lost_where=self._lost(experiment, engine), parts=self._parts(engine))

    def _parts(self, engine: Any) -> list[dict[str, Any]]:
        try:
            return engine.effects()
        except NotBuilt:  # a thin engine
            return []

    def _tasks(self, experiment: Experiment, engine: Any) -> list[dict[str, Any]]:
        names, tasks = list(experiment.names), [*experiment.tasks, *experiment.held_back]
        mean, _ = engine.by_task([engine.design.key_of(n) for n in names], tasks)
        return [{"task": t, "means": {n: float(mean[i, j]) for i, n in enumerate(names)}}
                for j, t in enumerate(tasks)]

    def _lost(self, experiment: Experiment, engine: Any, most: int = 3) -> list[dict[str, Any]]:
        base = experiment.base
        if base is None:
            return []
        out = []
        tasks = list(experiment.tasks)
        for name in experiment.names:
            if name == base:
                continue
            mean, _ = engine.by_task([engine.design.key_of(base), engine.design.key_of(name)], tasks)
            lost = sorted(((float(mean[0, j] - mean[1, j]), t) for j, t in enumerate(tasks)), key=lambda x: (-x[0], x[1]))
            out += [{"candidate": name, "by": "task", "where": t, "lost": v} for v, t in lost[:most] if v > 0]
        return out


class FakeGenerator:
    """Proposes the base with one part changed: to a value that the part may take, or to another candidate's."""

    def propose(self, experiment: Experiment, report: Mapping[str, Any], options: Mapping[str, Any]) -> list[Candidate]:
        """Candidates that could join."""
        base = experiment.candidate(experiment.base) if experiment.base is not None else None
        if base is None:
            return []
        changes = [(p, v) for p, values in sorted((options.get("parts") or {}).items()) for v in values]
        changes += [item for other in experiment.candidates for item in sorted(other.parts.items())]
        known = [dict(c.parts) for c in experiment.candidates]
        out: list[Candidate] = []
        for part, value in changes:
            parts = {**base.parts, part: value}
            if not any(same_json(parts, held) for held in known):
                known.append(parts)
                out.append(Candidate(name=f"{base.name}+{part}={value}", parts=parts))
        return out[:int(options.get("count", 5))]


class FakePriorSource:
    """The priors that the lines of the log state for an experiment. The log is there for attached files, which this
    fake does not read."""

    def __init__(self, log: Any = None, home: Any = None) -> None:
        self.log = log

    def statements(self, experiment: Experiment) -> list[dict[str, Any]]:
        """The statements."""
        return [dict(p["statement"]) for p in experiment.priors if p["event"] == "prior"]

    def shared(self, experiment: Experiment | None = None) -> list[Any]:
        """None: a shared prior is an attached file."""
        return []

    def documents(self, experiment: Experiment | None = None) -> list[tuple[str, dict[str, Any]]]:
        """None."""
        return []


class FakePluginHost:
    """Keeps what a plugin adds."""

    def __init__(self) -> None:
        self.added: dict[tuple[str, ...], Any] = {}

    def _put(self, name: tuple[str, ...], what: Any) -> None:
        if name in self.added:
            raise ValueError(f"{' '.join(name)} is there already")
        self.added[name] = what

    def add_command(self, group: str, name: str, add: Any) -> None:
        """A command."""
        self._put(("command", group, name), add)

    def add_generator(self, name: str, factory: Any) -> None:
        """A generator."""
        self._put(("generator", name), factory)

    def add_adapter(self, name: str, factory: Any) -> None:
        """An adapter."""
        self._put(("adapter", name), factory)
