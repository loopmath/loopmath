"""The interfaces between stations. A station implements one, passes its test class in `testing`, and is put in place
by `loopmath.app`. Everything a station gives or takes is a plain value defined in this package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from .experiment import Candidate, Experiment
from .lines import AppendReport, Line, Snapshot
from .state import LoopState, Overview, RunRow

NextAnswer = dict[str, Any]  # `loopmath.next/1`, made by `answers.next_answer`
Report = dict[str, Any]  # `loopmath.describe/1`, made by `answers.describe_answer`
Document = Mapping[str, Any]  # an OCP run document
Statement = Mapping[str, Any]  # a stated prior: `{about, candidate, versus, part, value, sd}`; units: `PriorSource`


class NotBuilt(NotImplementedError):
    """A part of an interface that this module does not have yet."""


# What stations hand to each other.


@dataclass(frozen=True)
class ScoreInput:
    """What a scorer takes. Each run is `{id, arm, task, block}`; each reading is one that `readings.select` used, and
    each of `skipped` is one that it left out, `{id, run, judge, name, why}`, of any run of the experiment."""

    experiment: Experiment
    runs: tuple[Mapping[str, Any], ...]
    readings: tuple[Mapping[str, Any], ...]
    skipped: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ScoreResult:
    """What a scorer gives: each scored run's quality on 0 to 1 with its sd, the runs whose quality was cut to that
    range, the `skipped` of its input, each judge's `{bias, noise, readings}`, and the scorer's own warnings. A
    judge's bias and noise are None when the scorer refused the fit and so learned nothing about the judge."""

    quality: Mapping[str, tuple[float, float]]
    cut: tuple[str, ...] = ()
    skipped: tuple[Mapping[str, Any], ...] = ()
    judges: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    warnings: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class Design:
    """How candidates become model columns. `keys` maps every name, a listed candidate's or an observed arm's, to its
    key; names with identical parts share one. `listed` are the keys of listed candidates, which alone can win.

    `terms` says what each column marks, in the order of `columns`. An entry is the terms that the column is the
    product of, and a term is `{part: value}`, with the value as a candidate states it. A column of one part has one
    term with one part. Parts that always change together and are fitted as one are one term with several parts. An
    interaction has two terms. A key has 1 in a column when its parts have every value of every term, and 0 otherwise.
    A column that stands for more than one thing says the first here and the others in `merged`."""

    keys: Mapping[str, str]
    listed: tuple[str, ...]
    parts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)  # by key
    columns: tuple[str, ...] = ()
    rows: Mapping[str, tuple[float, ...]] = field(default_factory=dict)  # by key: 1 or 0 for each column
    terms: tuple[tuple[Mapping[str, Any], ...], ...] = ()  # by column: the terms it is the product of
    merged: tuple[Mapping[str, Any], ...] = ()  # {parts, why}
    known_spread: tuple[str, ...] = ()  # the parts whose spread a prior knows
    cost_hints: Mapping[str, float] = field(default_factory=dict)  # by key
    warnings: tuple[Mapping[str, Any], ...] = ()

    def key_of(self, name: str) -> str:
        """The key of a candidate's or an observed arm's name."""
        return self.keys[name]

    def names_of(self, key: str) -> tuple[str, ...]:
        """The names that share a key."""
        return tuple(n for n, k in self.keys.items() if k == key)

    def part_of(self, column: int) -> tuple[str, Any] | None:
        """The part and the value that a column alone is for. None for a column of more than one part: parts that
        change together, or an interaction. None also for a design made by hand that states no terms."""
        terms = self.terms[column] if column < len(self.terms) else ()
        return next(iter(terms[0].items())) if len(terms) == 1 and len(terms[0]) == 1 else None


# The log and the store.


@runtime_checkable
class Log(Protocol):
    """The truth. Files of lines and attached files; nothing in it is ever changed or deleted."""

    writer: str  # the name of this machine's file, without `.jsonl`

    def append(self, lines: Sequence[Line], expect: str | None = None) -> AppendReport:
        """Append lines by `lines.plan_append`, under one lock. With `expect` and another stamp, write nothing."""

    def snapshot(self) -> Snapshot:
        """Everything read at one moment by `lines.read`: the lines, the stamp and what was found."""

    def read(self, kinds: Iterable[str] | None = None) -> list[Line]:
        """The lines of `snapshot` that can be used, of the kinds asked for."""

    def diagnostics(self) -> list[dict[str, Any]]:
        """What reading found, as warnings."""

    def repair(self) -> list[str]:
        """Cut a torn last line of this machine's file. The names of the files that were cut."""

    def attach(self, data: bytes) -> str:
        """Keep a file, and give its sha256. The same bytes twice are one file. It takes the lock of `append`, since
        a file that a line names is part of the stamp."""

    def attached(self, sha256: str) -> bytes | None:
        """The bytes of an attached file, or None."""

    def stamp(self) -> str:
        """The digest of `snapshot`."""


@runtime_checkable
class Store(Protocol):
    """The cache: documents made from the log by `fold.fold`. Losing it loses nothing."""

    as_of: dict[str, Any]  # what the last refresh gave

    def refresh(self, log: Log, prices: Any) -> dict[str, Any]:
        """Fold the log again when its stamp or the price table's digest changed. Gives `as_of`."""

    def rebuild(self, log: Log, prices: Any) -> dict[str, Any]:
        """Throw away what was folded and fold the log again, whatever the stamps say. The kept answers stay. Gives
        `as_of`. It is what `self rebuild` calls."""

    def experiment(self, id: str) -> Experiment:
        """One experiment. KeyError when the log has none of that id."""

    def experiments(self) -> list[Experiment]:
        """Every experiment, by id."""

    def runs(self, experiment: str | None) -> list[Document]:
        """The documents of an experiment's runs, or of every run, by time then id."""

    def run(self, id: str) -> Document:
        """The document of a run, by the id of its line. KeyError when there is none."""

    def decisions(self, experiment: str | None) -> list[Line]:
        """The decision lines of an experiment, or all of them, by time then id."""

    def setup_lines(self, experiment: str | None) -> list[Line]:
        """The experiment lines of an experiment with those that name none; with None, the ones that name none."""

    def cached(self, key: str) -> dict[str, Any] | None:
        """The answer cached under a key of `answers.key`."""

    def cache(self, key: str, answer: Mapping[str, Any]) -> None:
        """Cache an answer."""

    def answer(self, id: str) -> dict[str, Any] | None:
        """An answer that was cached, by its own id."""

    def report(self) -> list[dict[str, Any]]:
        """What was refused and what waits, as warnings."""


# The stations.


@runtime_checkable
class Scorer(Protocol):
    """Readings to quality."""

    def score(self, given: ScoreInput) -> ScoreResult:
        """A quality on 0 to 1, with its sd, for every run with at least one reading.

        The sd is how far the quality may be from what the run was worth, by the judges alone. The spread between runs
        of one candidate is not in it: the engine learns that itself, from what is left after the sd. A scorer cannot
        always tell the two apart. With one judge per run only their sum is in the readings, and the sd then holds a
        part of both. The engine's learned spread takes up the rest, so the sum is right, and an engine that is told
        the spread between runs must not add such an sd to it."""


@runtime_checkable
class Designer(Protocol):
    """Candidates to model columns."""

    def design(self, experiment: Experiment, observed: Sequence[str]) -> Design:
        """The design of an experiment whose runs name the observed arms."""


class Engine(Protocol):
    """The belief of one experiment. A key is one fitted candidate, after pooling; an undeclared arm has a key too.

    `tasks=None` means the search tasks under the experiment's task weights. A list means those tasks, with their weights
    scaled to sum to 1. Quality is on 0 to 1; cost is in USD per run.

    An engine may have a full fit beside its quick one. Its name is `refit()`: after it `fit_kind` is `full`, and the
    engine answers as before on the same runs. `self refit --full` calls it where it is there.
    """

    name: str
    keys: list[str]
    fit_kind: str  # "quick" or "full"
    design: Design

    def add(self, rows: Sequence[RunRow]) -> None:
        """Take more runs. Adding runs in one call or in several gives the same belief, and a run id counts once."""

    # The thin part.

    def q(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> Any:
        """The mean quality of each key, (K,)."""

    def normal(self, keys: Sequence[str], tasks: Sequence[str] | None = None) -> tuple[Any, Any]:
        """The joint normal of the keys' mean quality: mean (K,), covariance (K, K)."""

    def by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> tuple[Any, Any]:
        """The quality of each key on each task: mean (K, T), sd (K, T)."""

    def draws(self, keys: Sequence[str], n: int, rng: Any, tasks: Sequence[str] | None = None) -> tuple[Any, Any]:
        """Joint draws of quality (n, K) and of the mean cost of a run (n, K), NaN for a key with no cost evidence."""

    def c(self, keys: Sequence[str]) -> Any:
        """The mean cost of a run of each key, (K,), NaN with no cost evidence."""

    def c_interval(self, keys: Sequence[str], level: float) -> tuple[Any, Any]:
        """The interval of that mean cost, at a level such as 0.9: lower (K,), upper (K,)."""

    def plan_price(self, keys: Sequence[str], *, fallback: bool = True) -> list[float | None]:
        """What a run of each key is planned to cost: its own cost with cost evidence, else its cost hint, else a cost
        that is stated for it, else what its model costs by the price table, else the mean of the planned prices that
        are known, else None. With fallback=False a key without a price of its own returns None.
        Never an input of a verdict."""

    def runs(self, key: str, task: str) -> int:
        """How many runs of a key are on a task: a plain count."""

    def support(self, key: str) -> dict[str, Any]:
        """`own_runs`: runs that fill a block. `own_priced_runs`: those with dollars. `part_runs`: runs of other keys
        that share a part. `prior_only`: no run says anything about the key."""

    def misfit(self, key: str) -> str | None:
        """None, what does not fit, or "not checked"."""

    def notes(self) -> list[str]:
        """What the engine itself has to say, such as a part it could not fit."""

    # The full part.

    def c_by_task(self, keys: Sequence[str], tasks: Sequence[str]) -> Any:
        """The mean cost of a run of each key on each task, (K, T), NaN with no cost evidence."""

    def lookahead(self, key: str, tasks: Sequence[str]) -> tuple[Any, Any]:
        """One more run of a key on each of some tasks, all together. `shift` (K,): how far the mean quality of each
        key of `keys` moves, in sd of the key's own move. `var_after` (K,): the variances after. The covariance is
        that of `normal(self.keys)`: with D the change of that covariance and s the key, shift is
        D[:, s] / sqrt(D[s, s])."""

    def lookahead_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[Any, Any]:
        """The same for single runs (key, task): shift (n, K), var_after (n, K)."""

    def lookahead_block(self, pairs: Sequence[tuple[str, str]], keys: Sequence[str]) -> Any:
        """The covariance (K, K) of the keys' mean quality after one run on every (key, task) of a block, together."""

    def effects(self) -> list[dict[str, Any]]:
        """Each part's effect on quality: `{part, value, effect, sd, lo, hi}`."""


class EngineFactory(Protocol):
    """Builds an engine with no runs."""

    def __call__(self, experiment: Experiment, design: Design, statements: Sequence[Statement], prices: Any) -> Engine:
        """The engine of an experiment."""


@runtime_checkable
class LiveBelief(Protocol):
    """The belief for live work, in the terms of `loopmath.belief.state` (tasks, configurations, acceptance rules).

    A live belief may have one member more, `state`: the fit that it reads (`belief.state.FitState`). The carried
    search of `route pick` reads more of the fit than these methods give: the candidate grid, the rescue pool, the
    bands and the seed of a question. Such a reader takes `getattr(live, "state", live)`. Where `state` is there, it
    answers these methods as the belief does. A fake has none. To move the search behind these methods is later
    work."""

    def predict(self, task: Any, config: Any, rule: Any = None, *, rescue_usd: float | None = None,
                factors: Sequence[str] = ()) -> Any:
        """The prediction of one configuration on a task."""

    def predict_many(self, task: Any, configs: Sequence[Any], rule: Any = None, *, rescue_usd: float | None = None,
                     factors: Sequence[str] = ()) -> list[Any]:
        """The predictions of several configurations, in order."""

    def predict_with_draws(self, task: Any, configs: Sequence[Any], rule: Any = None, *,
                           rescue_usd: float | None = None, factors: Sequence[str] = ()) -> list[tuple[Any, dict]]:
        """Each prediction with its joint draws."""

    def lookahead(self, task: Any, explore: Any, goal: Any, candidates: Sequence[Any], rule: Any = None, *,
                  rescue_usd: float | None = None) -> Any:
        """What one run of a configuration would tell."""

    def conditioned(self, task: Any, config: Any, rule: Any = None, rescue_usd: float | None = None) -> "LiveBelief":
        """The belief after one more run at its predicted mean."""

    def support(self, task: Any) -> dict[str, int]:
        """How many runs stand behind a task, by level."""

    def resolve_task(self, task: Any) -> tuple[Any, dict]:
        """The task with what the fit recorded for it filled in, and what was filled."""

    def task_notes(self, task: Any) -> list[str]:
        """Plain notes on a task."""


@runtime_checkable
class Policy(Protocol):
    """Decide: what to do next. Pure: the same experiment, belief and state give the same answer."""

    def next(self, experiment: Experiment, engine: Engine, state: LoopState) -> NextAnswer:
        """The answer, made by `answers.next_answer`, with any verdict from `goals.verdict`."""


@runtime_checkable
class Describer(Protocol):
    """Describe."""

    def describe(self, experiment: Experiment | None, engine: Engine | None, state: LoopState | Overview) -> Report:
        """The report on an experiment, or with None on everything, made by `answers.describe_answer`.

        For everything the engine is the application's `everything()`: one engine of all that the log holds, or None
        where the application has none. The report is whole without it.

        The state of an experiment comes from a look, so its `rows` are the scored runs as the engine took them: one
        quality per run, by the scorer, with the key of its candidate. What a run showed is read there, and never
        made again from the readings."""


@runtime_checkable
class Generator(Protocol):
    """Generate."""

    def propose(self, experiment: Experiment, report: Report, options: Mapping[str, Any]) -> list[Candidate]:
        """Candidates that could join. Every generator reads two options: `count`, the most candidates it gives, and
        `parts`, the values a part may take: `{part: [value, ...]}`."""


@runtime_checkable
class PriorSource(Protocol):
    """What is known before a run. It moves a belief and never counts as a run.

    The numbers of a statement are in one set of units, whatever the scale of the experiment's scores. A quality is on
    0 to 1 and higher is better, also where it is a difference from `versus`; it may be exactly 0 or 1. Under the goal
    `cost_per_accepted` it is the share of runs that are accepted. A cost is the dollars of one run. `sd` is in the
    units of `value`. Whoever takes a customer's number converts it at the door.

    A statement is about a candidate. No command of today states one about a `part`, and nothing says yet what such a
    statement or a cost against `versus` means: an engine leaves them unused and says so in what it notes.

    `statements` is what the engine of one experiment takes. `documents` is what an engine over everything takes: the
    runs of the shared priors that are active. `shared` lists those shared priors, for a person."""

    def statements(self, experiment: Experiment) -> list[Statement]:
        """The priors stated for an experiment that hold."""

    def shared(self, experiment: Experiment | None = None) -> list[Any]:
        """The shared priors that are active: for an experiment, or with none, those that hold for every one."""

    def documents(self, experiment: Experiment | None = None) -> list[tuple[str, Document]]:
        """The runs of those shared priors as OCP run documents, each with its source. A run is there once."""


@runtime_checkable
class PluginHost(Protocol):
    """What a plugin may add. `added` holds what was added, under `("command", group, name)`, `("generator", name)` or
    `("adapter", name)`: whoever uses a plugin's generator or adapter reads it there."""

    added: Mapping[tuple[str, ...], Any]

    def add_command(self, group: str, name: str, add: Any) -> None:
        """A command in a group."""

    def add_generator(self, name: str, factory: Any) -> None:
        """A way to propose candidates."""

    def add_adapter(self, name: str, factory: Any) -> None:
        """A reader of another tool's logs."""
