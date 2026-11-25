"""Logs, studies and documents from a planted truth. Everything is seeded and pure: the same truth, plan and seed give the
same bytes.

The draws are those of `flows.simulate`: a run's quality is its candidate's, plus the task's shift, plus normal noise; a
judge reads it with a bias and noise of its own, cut to 0 to 1 and rounded to four digits; dollars are log normal with the
stated mean. Each run draws from a generator of its own, so the order of runs does not matter.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

import numpy as np

from . import LOG_SCHEMA, SOFTWARE
from . import experiment as experiments
from . import prices as price_tables
from .canon import canonical, sha256, short
from .lines import Line
from .state import block_name, handout_id

ROW_SCHEMA = "loopmath.harness-runs/0.1"
START = "2026-11-01T00:00:00+00:00"


@dataclass(frozen=True)
class Arm:
    """The truth of a candidate: its quality on 0 to 1 on a task with no shift, what a run costs on average, its parts,
    and on which tasks it differs from that. `usd` None: its dollars are never known. With `tokens` and `model`, a run
    states tokens and no dollars."""

    quality: float
    usd: float | None = 1.0
    parts: Mapping[str, Any] = field(default_factory=dict)
    base: bool = False
    cost_hint_usd: float | None = None
    tasks: Mapping[str, float] = field(default_factory=dict)
    tokens: Mapping[str, int] | None = None
    model: str | None = None


@dataclass(frozen=True)
class Reader:
    """The truth of a judge: bias, noise, what it is, the share of runs it reads, how often it reads one, and what a
    reading costs. `sd` is what it says of its own uncertainty."""

    bias: float = 0.0
    noise: float = 0.0
    by: str = "model"
    share: float = 1.0
    calls: int = 1
    usd: float | None = None
    minutes: float | None = None
    sd: float | None = None


@dataclass(frozen=True)
class Truth:
    """What is planted. `tasks` gives each task's shift."""

    arms: Mapping[str, Arm]
    tasks: Mapping[str, float]
    judges: Mapping[str, Reader] = field(default_factory=lambda: {"j1": Reader(noise=0.05)})
    run_sd: float = 0.1
    cost_sd: float = 0.3
    no_usd: float = 0.0  # the share of runs whose dollars are not known
    failed: float = 0.0  # the share of runs that give no result
    late: float = 0.0  # the share of readings that come late
    criteria: Mapping[str, float] = field(default_factory=dict)  # each criterion's shift from the total


@dataclass(frozen=True)
class Plan:
    """What is run. `form`: a reading is a score line (`line`), the row's outcome (`outcome`), or pass or fail in place of
    a score (`accepted`)."""

    id: str = "exp-1"
    goal: Mapping[str, Any] = field(default_factory=lambda: {"kind": "best_under_cost"})
    score: str = "quality"
    range: tuple[float, float] | None = None  # None: a fraction
    better: str = "higher"
    held_back: tuple[str, ...] = ()
    blocks: int = 4
    form: str = "line"
    budget: Mapping[str, Any] | None = None
    more: Mapping[str, Any] = field(default_factory=dict)  # further members of the experiment's input
    start: str = START


@dataclass
class Built:
    """What was built: the lines, the late ones apart, and the attached files by their sha256."""

    lines: list[Line] = field(default_factory=list)
    late: list[Line] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)
    input: dict[str, Any] = field(default_factory=dict)

    def put(self, log: Any, late: bool = True) -> Any:
        """Attach the files and append the lines to a log."""
        for _, data in sorted(self.files.items()):
            log.attach(data)
        return log.append(self.lines + (self.late if late else []))


@dataclass
class Drawn:
    """One run that was made: its row, its readings, and the readings that come late."""

    row: Line
    scores: list[Line] = field(default_factory=list)
    late: list[Line] = field(default_factory=list)
    quality: float | None = None

    @property
    def lines(self) -> list[Line]:
        """The row and the readings that are there at once."""
        return [self.row, *self.scores]


def generator(*said: Any) -> np.random.Generator:
    """A generator that depends on what is said alone."""
    return np.random.default_rng(int(sha256(canonical(list(said)).encode())[:16], 16))


def task_shifts(names: Sequence[str], sd: float, seed: int) -> dict[str, float]:
    """Task shifts with a mean of exactly 0, as the simulators draw them."""
    drawn = np.array([generator(seed, "task", n).normal(0.0, sd) for n in names])
    return {n: float(v) for n, v in zip(names, drawn - (drawn.mean() if len(drawn) else 0.0))}


def at_minute(start: str, minute: int) -> str:
    """The time some minutes after the start."""
    return (dt.datetime.fromisoformat(start) + dt.timedelta(minutes=minute)).isoformat()


def experiment_input(truth: Truth, plan: Plan) -> dict[str, Any]:
    """The input file a customer would write for a truth and a plan."""
    scoring: dict[str, Any] = {"name": plan.score, "scale": "linear" if plan.range else "fraction",
                               "better": plan.better}
    if plan.range:
        scoring["range"] = list(plan.range)
    candidates = []
    for name, arm in truth.arms.items():
        held: dict[str, Any] = {"name": name}
        if arm.base:
            held["base"] = True
        if arm.parts:
            held["parts"] = dict(arm.parts)
        if arm.cost_hint_usd is not None:
            held["cost_hint_usd"] = arm.cost_hint_usd
        candidates.append(held)
    out: dict[str, Any] = {
        "id": plan.id, "tasks": {"ids": list(truth.tasks), "held_back": list(plan.held_back)},
        "candidates": candidates, "goal": {"score": plan.score, **plan.goal}, "scoring": [scoring]}
    if plan.form == "line" or set(truth.judges) != {"outcome"}:
        out["judges"] = [{"id": j, "by": r.by, "score": plan.score} for j, r in truth.judges.items()]
    if truth.criteria:
        out["criteria"] = {c: 1.0 for c in truth.criteria}
    if plan.budget is not None:
        out["budget"] = dict(plan.budget)
    return {**out, **plan.more}


def define_line(given: Mapping[str, Any], at: str = START, prices: Any = None) -> tuple[Line, bytes]:
    """The line that defines an experiment, and the document it names. `prices` is a table, the packaged one when none is
    given."""
    data = canonical(experiments.from_input(given)).encode("utf-8")
    table = prices if prices is not None else price_tables.load()
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": "define", "experiment": given["id"],
            "id": short("e_", [given["id"], sha256(data)]), "document": {"sha256": sha256(data)}, "at": at,
            "as_of": {"prices": price_tables.digest(table), "software": SOFTWARE}}, data


def _unit_to_scale(value: float, plan: Plan) -> float:
    value = 1.0 - value if plan.better == "lower" else value
    lo, hi = plan.range or (0.0, 1.0)
    return round(lo + value * (hi - lo), 6)


def draw_run(truth: Truth, plan: Plan, run: Mapping[str, Any], seed: int, minute: int = 0) -> Drawn:
    """Make one run that was handed out, as a customer's runner would: copy its names, draw what it cost, and read it. The
    draws depend on the seed and the run's key and try, and not on its id."""
    arm, name, task = truth.arms[run["arm"]], run["arm"], run["task_id"]
    again = run.get("replaces")
    rng = generator(seed, "run", name, task, run.get("pair"), again is not None)
    quality = arm.quality + arm.tasks.get(task, 0.0) + truth.tasks[task] + rng.normal(0.0, truth.run_sd)
    began, ended = at_minute(plan.start, minute), at_minute(plan.start, minute + 1)
    row: Line = {"schema": ROW_SCHEMA, "id": run["id"], "experiment": run.get("experiment") or plan.id,
                 "task_id": task, "arm": name, "started_at": began, "ended_at": ended}
    if run.get("pair") is not None:
        row["pair"] = run["pair"]
    if run.get("chosen") is not None:
        row["chosen"] = dict(run["chosen"])
    if again is not None:
        row["replaces"] = again
    if arm.model is not None:
        row["model"] = arm.model
    _cost(row, arm, truth, rng)
    if rng.random() < truth.failed and again is None:
        row["status"] = "failed"
        return Drawn(row)
    out = Drawn(row, quality=float(quality))
    readings = _readings(truth, plan, run, quality, seed, minute + 2)
    if plan.form == "line":
        for line, late in readings:
            (out.late if late else out.scores).append(line)
    elif readings:
        first = readings[0][0]
        if plan.form == "accepted":
            needed = plan.goal.get("accept_at", 0.5)
            row["outcome"] = {"accepted": first["value"] >= needed, "by": first["judge"]}
        else:
            row["outcome"] = {"score": first["value"], "name": plan.score, "judge": first["judge"]}
    return out


def _cost(row: Line, arm: Arm, truth: Truth, rng: np.random.Generator) -> None:
    factor = float(np.exp(rng.normal(-truth.cost_sd ** 2 / 2, truth.cost_sd))) if truth.cost_sd else 1.0
    unknown = rng.random() < truth.no_usd
    if arm.tokens is not None:
        row["cost"] = {"tokens": {k: max(1, round(v * factor)) for k, v in arm.tokens.items()}}
    elif arm.usd is not None and not unknown:
        row["cost"] = {"usd": round(arm.usd * factor, 6)}


def _readings(truth: Truth, plan: Plan, run: Mapping[str, Any], quality: float, seed: int,
              minute: int) -> list[tuple[Line, bool]]:
    out = []
    for judge, reader in truth.judges.items():
        pick = generator(seed, "picks", judge, run["arm"], run["task_id"], run.get("pair"))
        if pick.random() >= reader.share:
            continue
        for call in range(1, reader.calls + 1):
            for criterion, shift in (truth.criteria or {None: 0.0}).items():
                rng = generator(seed, "read", judge, call, criterion, run["arm"], run["task_id"], run.get("pair"))
                value = round(min(1.0, max(0.0, quality + shift + reader.bias + rng.normal(0.0, reader.noise))), 4)
                line: Line = {"schema": LOG_SCHEMA, "kind": "score",
                              "id": short("s_", [run["id"], judge, call, criterion]), "run": run["id"],
                              "judge": judge, "by": reader.by, "name": plan.score,
                              "value": _unit_to_scale(value, plan),
                              "scale": "linear" if plan.range else "fraction", "better": plan.better,
                              "call": str(call), "at": at_minute(plan.start, minute)}
                if criterion is not None:
                    line["criterion"] = criterion
                if plan.range:
                    line["range"] = list(plan.range)
                if reader.sd is not None:
                    line["sd"] = reader.sd * ((plan.range[1] - plan.range[0]) if plan.range else 1.0)
                paid = {k: v for k, v in (("usd", reader.usd), ("minutes", reader.minutes)) if v is not None}
                if paid:
                    line["cost"] = paid
                out.append((line, bool(rng.random() < truth.late)))
    return out


def planned(truth: Truth, plan: Plan) -> list[dict[str, Any]]:
    """The runs of a plan, as `next` would hand them out: every candidate on every task, block by block."""
    tasks = [t for t in truth.tasks if t not in plan.held_back]
    return [{"id": handout_id(plan.id, (name, task, block_name(task, j)), 1), "experiment": plan.id, "task_id": task,
             "arm": name, "pair": block_name(task, j), "replaces": None,
             "chosen": {"by": "plan", "p": None, "predicted": None}}
            for j in range(1, plan.blocks + 1) for task in tasks for name in truth.arms]


def build_log(truth: Truth, plan: Plan, seed: int = 0) -> Built:
    """The log of a whole experiment: its definition, every planned run, and every reading."""
    out = Built(input=experiment_input(truth, plan))
    define, data = define_line(out.input, plan.start)
    out.files[sha256(data)] = data
    out.lines.append(define)
    for i, run in enumerate(planned(truth, plan)):
        drawn = draw_run(truth, plan, run, seed, 3 * i + 1)
        out.lines += drawn.lines
        out.late += drawn.late
    return out


def to_documents(built: Built, late: bool = True, prices: Any = None) -> list[dict[str, Any]]:
    """The OCP run documents of what was built, for code whose input is a list of documents."""
    from .fakes import FakeLog, FakeStore

    log, store = FakeLog(), FakeStore()
    report = built.put(log, late)
    if not report.ok:
        raise ValueError("; ".join(f"{i.kind} {i.id}: {i.reason}" for i in report.items if i.status == "refused"))
    store.refresh(log, prices if prices is not None else price_tables.load())
    return [dict(d) for d in store.runs(None)]


# Judge studies.


@dataclass(frozen=True)
class Study:
    """What a judge study plants: the arms, the inputs, the components on 0 to 1 with each arm's quality on them, and its
    judges. A judge with `by` of `person` is the anchor."""

    arms: Mapping[str, Mapping[str, float]]  # arm, then component, then quality
    inputs: Mapping[str, float]  # each input's shift
    judges: Mapping[str, Reader]
    id: str = "study-1"
    rubric: str = "rubric-1"
    version: int = 1
    run_sd: float = 0.1
    runs: int = 1  # runs of each arm on each input
    start: str = START

    @property
    def components(self) -> list[str]:
        """The components, in order."""
        return list(dict.fromkeys(c for held in self.arms.values() for c in held))


def study_definition(study: Study) -> dict[str, Any]:
    """The attached file of a study: its rubric and its judges, in the schemas of `eval.contracts`."""
    return {"rubric": {"schema": "loopmath.eval-rubric/1", "id": study.rubric, "version": str(study.version),
                       "components": [{"id": c, "scale": {"kind": "fraction"}} for c in study.components]},
            "judges": {"schema": "loopmath.eval-judges/1", "anchor": [j for j, r in study.judges.items()
                                                                      if r.by == "person"],
                       "judges": [{"id": j, "kind": "person"} if r.by == "person" else
                                  {"id": j, "kind": "model", "model": {"id": j, "family": j}}
                                  for j, r in study.judges.items()]}}


def build_study(study: Study, seed: int = 0) -> Built:
    """The log of a judge study: its definition, its runs and its readings, each with the study's id."""
    data = canonical(study_definition(study)).encode("utf-8")
    out = Built(files={sha256(data): data})
    out.lines.append({"schema": LOG_SCHEMA, "kind": "experiment", "event": "study", "study": study.id,
                      "id": short("e_", [study.id, sha256(data)]), "document": {"sha256": sha256(data)},
                      "at": study.start})
    minute = 1
    for arm, held in study.arms.items():
        for task, shift in study.inputs.items():
            for j in range(1, study.runs + 1):
                ident = short("run_", [study.id, arm, task, j])
                rng = generator(seed, "study", arm, task, j)
                noise = rng.normal(0.0, study.run_sd)
                out.lines.append({"schema": ROW_SCHEMA, "id": ident, "task_id": task, "arm": arm,
                                  "started_at": at_minute(study.start, minute),
                                  "ended_at": at_minute(study.start, minute + 1)})
                for judge, reader in study.judges.items():
                    out.lines += _study_readings(study, ident, judge, reader, held, shift + noise, seed, minute + 2)
                minute += 3
    return out


def _study_readings(study: Study, run: str, judge: str, reader: Reader, held: Mapping[str, float], shift: float,
                    seed: int, minute: int) -> list[Line]:
    if generator(seed, "study picks", run, judge).random() >= reader.share:
        return []
    out = []
    for component, quality in held.items():
        for call in range(1, reader.calls + 1):
            rng = generator(seed, "study read", run, judge, component, call)
            value = min(1.0, max(0.0, quality + shift + reader.bias + rng.normal(0.0, reader.noise)))
            line: Line = {"schema": LOG_SCHEMA, "kind": "score", "id": short("s_", [run, judge, component, call]),
                          "run": run, "judge": judge, "by": reader.by, "name": component, "value": round(value, 4),
                          "scale": "fraction", "better": "higher", "call": str(call), "study": study.id,
                          "rubric": f"{study.rubric}@{study.version}", "at": at_minute(study.start, minute)}
            paid = {k: v for k, v in (("usd", reader.usd), ("minutes", reader.minutes)) if v is not None}
            if paid:
                line["cost"] = paid
            out.append(line)
    return out


def with_arm(truth: Truth, name: str, **changes: Any) -> Truth:
    """The truth with one candidate changed or added."""
    old = truth.arms.get(name)
    return replace(truth, arms={**truth.arms, name: replace(old, **changes) if old else Arm(**changes)})


def mean_quality(truth: Truth, name: str, tasks: Sequence[str] | None = None) -> float:
    """The true mean quality of a candidate over some tasks."""
    tasks = list(truth.tasks if tasks is None else tasks)
    arm = truth.arms[name]
    return math.fsum(arm.quality + arm.tasks.get(t, 0.0) + truth.tasks[t] for t in tasks) / len(tasks)
