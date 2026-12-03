"""The experiment: from the customer's input file to a flow document, and from that document to an `Experiment`.

`from_input` is the only place where units change: a margin and an `accept_at` in the units of the customer's score
become numbers on 0 to 1, and everything after reads only those. `read` is the only way a station gets an experiment.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ..harness_runs import rows
from ..judge_kinds import ALIAS_NOTE, INPUT_KINDS, SCORE_BY
from ..judge_kinds import STUDY_KIND as JUDGE_KINDS
from ..ocp import conformance
from ..ocp.canonical import flow_digest
from . import LOG_SCHEMA, SOFTWARE, warnings
from . import ext as exts
from . import prices as price_tables
from .canon import canonical, sha256, short
from .lines import Line, candidate_problems
from .readings import OUTCOME
from .times import START
from .values import MAX_AMOUNT, MAX_ID, is_amount, is_name, is_number, near, range_problem, same_json, unknown

EXPERIMENT_KEY = "dev.loopmath.experiment"
KINDS = ("best_under_cost", "cheapest_within_margin", "cost_per_accepted")
HELD_BACK_USE = ("last", "none")
BLOCKS = 30  # the planned size of an experiment that states no number of runs, in blocks
SURE = 0.95
MIN_RUNS = 6

INPUT = ("id", "tasks", "candidates", "goal", "scoring", "judges", "budget", "usd_per_point", "usd_per_minute",
         "sure", "min_runs", "held_back_use", "criteria", "task_weights", "seed", "note")


@dataclass(frozen=True)
class Candidate:
    """One candidate. `joined` when it came after the start."""

    name: str
    parts: dict[str, Any] = field(default_factory=dict)
    base: bool = False
    cost_hint_usd: float | None = None
    joined: bool = False


@dataclass(frozen=True)
class Goal:
    """What the customer wants. Margin and `accept_at` are on 0 to 1."""

    kind: str
    score: str
    cost_cap_usd: float | None = None
    margin: float | None = None
    accept_at: float | None = None
    base: str | None = None

    @property
    def reads_cost(self) -> bool:
        """Whether the goal has cost in it."""
        return self.kind != "best_under_cost" or self.cost_cap_usd is not None


@dataclass(frozen=True)
class Scoring:
    """How one score is measured."""

    name: str
    scale: str
    range: tuple[float, float] | None = None
    better: str = "higher"

    @property
    def bounds(self) -> tuple[float, float]:
        """The least and the most the score can be."""
        return self.range if self.range is not None else (0, 1)


@dataclass(frozen=True)
class Judge:
    """One judge, and the score it gives."""

    id: str
    by: str
    score: str


@dataclass(frozen=True)
class Experiment:
    """One experiment, as every station reads it. `tasks` are the search tasks."""

    id: str
    digest: str
    tasks: tuple[str, ...]
    held_back: tuple[str, ...]
    candidates: tuple[Candidate, ...]
    goal: Goal
    scoring: tuple[Scoring, ...]
    judges: tuple[Judge, ...]
    budget: dict[str, Any]
    acceptance_rule: dict[str, Any]
    sure: float | None = None
    min_runs: int = MIN_RUNS
    held_back_use: str = "none"
    criteria: tuple[tuple[str, float], ...] = ()
    task_weights: tuple[tuple[str, float], ...] = ()
    usd_per_point: float | None = None
    usd_per_minute: float | None = None
    seed: int = 0
    input: dict[str, Any] = field(default_factory=dict)
    at: str = START
    prices: str | None = None  # the price table's digest on the define line
    priors: tuple[dict[str, Any], ...] = ()  # the stated priors still in force, as lines
    problems: tuple[dict[str, Any], ...] = ()
    refused: dict[str, str] = field(default_factory=dict)  # by the id of the setup line

    @property
    def names(self) -> tuple[str, ...]:
        """The candidates' names, in order."""
        return tuple(c.name for c in self.candidates)

    @property
    def base(self) -> str | None:
        """The name of the base candidate, or None."""
        return self.goal.base

    def candidate(self, name: str) -> Candidate | None:
        """The candidate of a name."""
        return next((c for c in self.candidates if c.name == name), None)

    def scoring_of(self, name: str) -> Scoring | None:
        """How a score is measured, or None for a score the experiment does not list."""
        return next((s for s in self.scoring if s.name == name), None)

    def weight(self, task: str) -> float:
        """The weight of a task; 1 when none is stated."""
        return dict(self.task_weights).get(task, 1.0)


class BadInput(ValueError):
    """An input file that cannot be an experiment. `problems` names each member."""

    def __init__(self, problems: Iterable[str]) -> None:
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


# The input file.


def input_problems(given: Any, units: bool = True) -> list[str]:
    """Every problem with an input file, each naming its member. `units` is whether its goal is in the units of the
    score, as a customer writes it, or on 0 to 1, as a document holds it."""
    if not isinstance(given, Mapping):
        return ["the input is a JSON object"]
    out: list[str] = _text_problems(given)
    if out:
        return out

    def members(value: Any, known: tuple[str, ...], where: str) -> bool:
        if not isinstance(value, Mapping):
            out.append(f"{where}: an object")
            return False
        out.extend(f"{where + '.' if where else ''}{m}: unknown member{near(m, known)}" for m in unknown(value, known))
        return True

    members(given, INPUT, "")
    ident = given.get("id")
    if not is_name(ident):
        out.append(f"id: a name of at most {MAX_ID} characters is required")
    elif (why := rows.experiment_problem(ident)):
        out.append(f"id: {why}")
    tasks = given.get("tasks")
    if members(tasks, ("ids", "held_back", "ref"), "tasks"):
        _task_problems(tasks, out)
    names = _candidate_list(given.get("candidates"), out, members)
    scores = _scoring_list(given.get("scoring"), out, members)
    _goal_problems(given.get("goal"), scores if units else dict.fromkeys(scores, {}), out, members)
    _judge_problems(given.get("judges"), scores, out, members)
    budget = given.get("budget")
    if budget is not None and members(budget, ("usd", "runs"), "budget"):
        if budget.get("usd") is not None and not (is_amount(budget["usd"]) and budget["usd"] > 0):
            out.append("budget.usd: a number of dollars above 0")
        if budget.get("runs") is not None and not _count(budget["runs"]):
            out.append("budget.runs: a whole number above 0")
    for member in ("usd_per_point", "usd_per_minute"):
        if given.get(member) is not None and not is_amount(given[member]):
            out.append(f"{member}: a number of dollars not below 0")
    if units:
        _per_point_problems(given, scores, out)
    if given.get("sure") is not None and not (is_number(given["sure"]) and 0.5 < given["sure"] < 1):
        out.append("sure: a number above 0.5 and below 1")
    if given.get("min_runs") is not None and not _count(given["min_runs"]):
        out.append("min_runs: a whole number above 0")
    if given.get("held_back_use") is not None and given["held_back_use"] not in HELD_BACK_USE:
        out.append(f"held_back_use: one of {', '.join(HELD_BACK_USE)}")
    if given.get("seed") is not None and (isinstance(given["seed"], bool) or not isinstance(given["seed"], int)):
        out.append("seed: a whole number")
    _weight_problems(given, out, members, names)
    return out


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _text_problems(given: Any) -> list[str]:
    """The texts of an input that cannot be written as UTF-8, each by its member. JSON can spell half of a character
    (a lone surrogate), and no file can hold it."""
    out, stack = [], [("", given)]

    def bad(text: str) -> bool:
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return True
        return False

    while stack and len(out) < 8:  # no recursion, and no long list of the same mistake
        where, here = stack.pop()
        if isinstance(here, str):
            if bad(here):
                out.append(f"{where or 'the input'}: text that cannot be written as UTF-8")
        elif isinstance(here, Mapping):
            for name, value in here.items():
                if isinstance(name, str) and bad(name):
                    out.append(f"{where or 'the input'}: the name of a member cannot be written as UTF-8")
                else:
                    stack.append((f"{where}.{name}" if where else str(name), value))
        elif isinstance(here, (list, tuple)):
            stack.extend((f"{where}.{i}", value) for i, value in enumerate(here))
    return sorted(out)


def _per_point_problems(given: Mapping[str, Any], scores: dict[str, Any], out: list[str]) -> None:
    """Dollars for a point become dollars for the whole range of the score, and that number has a largest value too."""
    stated, goal = given.get("usd_per_point"), given.get("goal")
    if not is_amount(stated) or not isinstance(goal, Mapping) or goal.get("kind") == "cost_per_accepted":
        return
    score = goal.get("score") or next(iter(scores), None)
    if isinstance(score, str) and score in scores:
        lo, hi = _bounds(scores[score])
        if not is_amount(stated * (hi - lo)):
            out.append(f"usd_per_point: over the range of the score, {lo!r} to {hi!r}, it comes to "
                       f"{stated * (hi - lo):g} dollars, and the most is {MAX_AMOUNT:g}")


def _task_problems(tasks: Mapping[str, Any], out: list[str]) -> None:
    ids, held = tasks.get("ids"), tasks.get("held_back") or []
    for member, value in (("ids", ids), ("held_back", held)):
        if not isinstance(value, list) or not all(is_name(v) for v in value):
            out.append(f"tasks.{member}: a list of task ids")
            return
        twice = sorted({v for v in value if value.count(v) > 1})
        if twice:
            out.append(f"tasks.{member}: {twice[0]!r} is there twice")
    if not ids:
        out.append("tasks.ids: at least one task")
    for task in held:
        if task not in ids:
            out.append(f"tasks.held_back: {task!r} is not in tasks.ids{near(task, ids)}")
    if ids and set(ids) == set(held):
        out.append("tasks.held_back: at least one task is not held back")
    if tasks.get("ref") is not None and not is_name(tasks["ref"]):
        out.append("tasks.ref: a name")


def _candidate_list(value: Any, out: list[str], members: Any) -> list[str]:
    if not isinstance(value, list) or not value:
        out.append("candidates: a list of candidates, at least one")
        return []
    names: list[str] = []
    for i, item in enumerate(value):
        where = f"candidates.{i}"
        if not members(item, ("name", "base", "parts", "cost_hint_usd"), where):
            continue
        plain = {k: v for k, v in item.items() if k in ("name", "parts", "cost_hint_usd")}
        out.extend(candidate_problems(plain, where))
        if item.get("base") is not None and not isinstance(item["base"], bool):
            out.append(f"{where}.base: true or false")
        if item.get("name") in names:
            out.append(f"{where}.name: {item['name']!r} is there twice")
        if isinstance(item.get("name"), str):
            names.append(item["name"])
    if sum(isinstance(c, Mapping) and c.get("base") is True for c in value) > 1:
        out.append("candidates: at most one is the base")
    return names


def _scoring_list(value: Any, out: list[str], members: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list) or not value:
        out.append("scoring: a list that says how each score is measured, at least one")
        return {}
    found: dict[str, dict[str, Any]] = {}
    for i, item in enumerate(value):
        where = f"scoring.{i}"
        if not members(item, ("name", "scale", "range", "better"), where):
            continue
        if not is_name(item.get("name")):
            out.append(f"{where}.name: a name is required")
            continue
        if item["name"] in found:
            out.append(f"{where}.name: {item['name']!r} is there twice")
        if item.get("scale") not in ("fraction", "linear"):
            out.append(f"{where}.scale: fraction or linear is required")
        elif item["scale"] == "linear" and (why := range_problem(item.get("range"))):
            out.append(f"{where}.range: a linear score needs {why}")
        elif item["scale"] == "fraction" and item.get("range") not in (None, [0, 1]):
            out.append(f"{where}.range: a fraction goes from 0 to 1 and needs no range")
        if item.get("better") not in (None, "higher", "lower"):
            out.append(f"{where}.better: higher or lower")
        found[item["name"]] = dict(item)
    return found


def _goal_problems(goal: Any, scores: dict[str, Any], out: list[str], members: Any) -> None:
    if not members(goal, ("kind", "score", "cost_cap_usd", "margin", "accept_at"), "goal"):
        return
    kind, score = goal.get("kind"), goal.get("score")
    if kind not in KINDS:
        hint = ("; for the highest score, use best_under_cost with no cost_cap_usd" if kind in ("best_quality", "best")
                else near(str(kind), KINDS))
        out.append(f"goal.kind: one of {', '.join(KINDS)}, got {kind!r}{hint}")
    if score is None and len(scores) == 1:
        score = next(iter(scores))
    if not isinstance(score, str) or score not in scores:
        out.append(f"goal.score: the name of a score in scoring, got {score!r}{near(str(score), scores)}")
        return
    cap = goal.get("cost_cap_usd")
    if cap is not None and not (is_amount(cap) and cap > 0):
        out.append("goal.cost_cap_usd: a number of dollars above 0")
    for member, only in (("cost_cap_usd", "best_under_cost"), ("margin", "cheapest_within_margin"),
                         ("accept_at", None)):
        if goal.get(member) is not None and only is not None and kind in KINDS and kind != only:
            out.append(f"goal.{member}: only a goal of kind {only} has it")
    if goal.get("margin") is not None and not is_amount(goal["margin"]):
        out.append("goal.margin: a number not below 0, in the units of the score")
    if kind == "cheapest_within_margin" and goal.get("margin") is None:
        out.append("goal.margin: how much quality may be given up, in the units of the score, is required")
    at = goal.get("accept_at")
    if kind == "cost_per_accepted" and at is None:
        out.append("goal.accept_at: the score from which a run is accepted is required (1 for pass or fail)")
    if at is not None:
        lo, hi = _bounds(scores[score])
        if not is_number(at) or not lo <= at <= hi:
            out.append(f"goal.accept_at: a number from {lo!r} to {hi!r}, in the units of the score")


def _bounds(scoring: Mapping[str, Any]) -> tuple[Any, Any]:
    given = scoring.get("range")
    return tuple(given) if scoring.get("scale") == "linear" and range_problem(given) is None else (0, 1)


def _judge_problems(judges: Any, scores: dict[str, Any], out: list[str], members: Any) -> None:
    if judges is None:
        return
    if not isinstance(judges, list) or not judges:
        out.append("judges: a list of judges, at least one, or leave it out")
        return
    seen: set[str] = set()
    for i, item in enumerate(judges):
        where = f"judges.{i}"
        if not members(item, ("id", "by", "score"), where):
            continue
        if not is_name(item.get("id")):
            out.append(f"{where}.id: a name is required")
        elif item["id"] in seen:
            out.append(f"{where}.id: {item['id']!r} is there twice")
        else:
            seen.add(item["id"])
        if item.get("by") not in (None, *INPUT_KINDS):
            out.append(f"{where}.by: one of {', '.join(JUDGE_KINDS)} ({ALIAS_NOTE})")
        score = item.get("score")
        if score is not None and (not isinstance(score, str) or score not in scores):
            out.append(f"{where}.score: the name of a score in scoring{near(str(score), scores)}")


def _weight_problems(given: Mapping[str, Any], out: list[str], members: Any, names: list[str]) -> None:
    criteria = given.get("criteria")
    if criteria is not None:
        if not isinstance(criteria, Mapping) or not criteria or \
                not all(is_name(k) and is_amount(v) for k, v in criteria.items()) or \
                not any(v > 0 for v in criteria.values()):
            out.append("criteria: an object of names with weights not below 0, at least one above 0")
    weights = given.get("task_weights")
    if weights is not None:
        tasks = given.get("tasks")
        ids = tasks.get("ids") if isinstance(tasks, Mapping) and isinstance(tasks.get("ids"), list) else []
        if not isinstance(weights, Mapping) or not all(is_amount(v) and v > 0 for v in weights.values()):
            out.append("task_weights: an object of task ids with weights above 0")
        else:
            out.extend(f"task_weights: {t!r} is not in tasks.ids{near(str(t), ids)}" for t in weights if t not in ids)


# From the input to the flow document.


def from_input(given: Mapping[str, Any]) -> dict[str, Any]:
    """The flow document of an input file. Raises BadInput, naming every problem, the OCP check's own among them."""
    problems = input_problems(given)
    if problems:
        raise BadInput(problems)
    given = copy.deepcopy(dict(given))
    for judge in given.get("judges") or []:
        if judge.get("by") == "command":
            judge["by"] = "program"
    scoring = [{"name": s["name"], "scale": s["scale"],
                "range": list(s["range"]) if s["scale"] == "linear" else None,
                "better": s.get("better") or "higher"} for s in given["scoring"]]
    by_name = {s["name"]: s for s in scoring}
    candidates = [{"name": c["name"], "base": bool(c.get("base")), "parts": c.get("parts") or {},
                   "cost_hint_usd": c.get("cost_hint_usd")} for c in given["candidates"]]
    base = next((c["name"] for c in candidates if c["base"]), None)
    goal = _goal(given["goal"], by_name, base)
    budget = dict(given.get("budget") or {})
    held = list(given["tasks"].get("held_back") or [])
    ext = {"goal": goal, "candidates": candidates, "scoring": scoring,
           "usd_per_point": _per_point(given, goal, by_name), "usd_per_minute": given.get("usd_per_minute"),
           "budget": {"usd": budget.get("usd"), "runs": budget.get("runs") or BLOCKS * len(candidates)},
           "sure": given.get("sure"), "min_runs": given.get("min_runs") or MIN_RUNS,
           "held_back_use": given.get("held_back_use") or ("last" if held else "none"),
           "criteria": [{"name": k, "weight": v} for k, v in (given.get("criteria") or {}).items()],
           "task_weights": dict(given.get("task_weights") or {}), "seed": given.get("seed") or 0, "input": given}
    flow: dict[str, Any] = {
        "id": given["id"], "version": 1, "configuration": _configuration(candidates),
        "inputs": {"ref": given["tasks"].get("ref") or given["id"], "ids": list(given["tasks"]["ids"]),
                   "holdout": held},
        "judges": [_judge(j, by_name, goal["score"]) for j in
                   given.get("judges") or [{"id": OUTCOME, "by": "program", "score": goal["score"]}]],
        "objective": _objective(goal), "acceptance_rule": _acceptance(goal), "ext": {EXPERIMENT_KEY: ext}}
    flow["digest"] = flow_digest(flow)
    doc = {"ocp": "0.4", "kind": "flow",
           "producer": {"name": "loopmath", "version": SOFTWARE,
                        "capabilities": {"flow": True, "configuration": True}},
           "privacy": {"profile": "metadata_only"}, "flow": flow}
    errors = [f"{f.path}: {f.message}" for f in conformance.validate_doc(doc) if f.level == "error"]
    if errors:
        raise BadInput(errors)
    return doc


def define_line(given: Mapping[str, Any], *, at: str, prices: Any) -> tuple[Line, bytes]:
    """The line that defines an experiment, and the bytes of the flow document it names, which are attached to the log
    first. The line's id is made from the experiment's id and the document, so defining the same thing twice is one line.
    `prices` is a price table. Raises BadInput."""
    data = canonical(from_input(given)).encode("utf-8")
    sha = sha256(data)
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": "define", "experiment": given["id"],
            "id": short("e_", [given["id"], sha]), "document": {"sha256": sha}, "at": at,
            "as_of": {"prices": price_tables.digest(prices), "software": SOFTWARE}}, data


def _per_point(given: Mapping[str, Any], goal: Mapping[str, Any], scoring: Mapping[str, Any]) -> float | None:
    """Dollars for a gain of 1 in quality, from the dollars for one point of the customer's score. Under a goal that
    counts accepted results, a point is one accepted result."""
    stated = given.get("usd_per_point")
    if stated is None or goal["kind"] == "cost_per_accepted":
        return stated
    lo, hi = _bounds(scoring[goal["score"]])
    return stated * (hi - lo)


def _goal(given: Mapping[str, Any], scoring: Mapping[str, Any], base: str | None) -> dict[str, Any]:
    score = given.get("score") or next(iter(scoring))
    lo, hi = _bounds(scoring[score])
    margin, at = given.get("margin"), given.get("accept_at")
    if at is not None:
        at = (at - lo) / (hi - lo)
        at = 1.0 - at if scoring[score]["better"] == "lower" else at
    return {"kind": given["kind"], "score": score, "cost_cap_usd": given.get("cost_cap_usd"),
            "margin": None if margin is None else margin / (hi - lo), "accept_at": at, "base": base}


def _objective(goal: Mapping[str, Any]) -> dict[str, Any]:
    kind, score = goal["kind"], goal["score"]
    if kind == "cheapest_within_margin":
        return {"kind": kind, "score": score, "margin": goal["margin"]}
    if kind == "best_under_cost" and goal.get("cost_cap_usd") is None:
        return {"kind": "best_quality", "score": score}
    if kind == "best_under_cost":
        return {"kind": kind, "score": score, "cost_cap_usd": goal["cost_cap_usd"]}
    return {"kind": kind, "score": score}


def _acceptance(goal: Mapping[str, Any]) -> dict[str, Any]:
    if goal["accept_at"] is None:
        return {"name": "scored", "definition": "the run has a score", "requires": []}
    return {"name": "accepted", "definition": f"{goal['score']} of at least {goal['accept_at']:g} on 0 to 1",
            "requires": [], "score": {"name": goal["score"], "target": goal["accept_at"], "better": "higher",
                                      "scale": "fraction"}}


def _judge(judge: Mapping[str, Any], scoring: Mapping[str, Any], score: str) -> dict[str, Any]:
    score = judge.get("score") or score
    known = scoring[score]
    out = {"id": judge["id"], "kind": JUDGE_KINDS[judge.get("by") or "program"], "score": score,
           "scale": known["scale"]}
    if known["range"] is not None:
        out["range"] = list(known["range"])
    return out


def _configuration(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """The configuration of a plain row of the base, else of the first candidate by name: for structure only."""
    from ..harness_runs.ocp import to_ocp

    shown = next((c for c in candidates if c["base"]), None) or min(candidates, key=lambda c: c["name"])
    named = {k: v for k, v in shown["parts"].items() if k in ("agent", "model", "effort") and is_name(v)}
    plain = {"schema": rows.SCHEMA, "id": "plain", "task_id": "task", "arm": shown["name"], **named}
    return to_ocp(plain, observed_default=START)["run"]["configuration"]


# From the flow document to the experiment.


def document_problems(doc: Any) -> list[str]:
    """Why a document is not the flow document of an experiment of ours; empty when it is one that `read` can read."""
    flow = doc.get("flow") if isinstance(doc, dict) else None
    ext = flow.get("ext") if isinstance(flow, dict) else None
    ext = ext.get(EXPERIMENT_KEY) if isinstance(ext, dict) else None
    if not isinstance(ext, dict):
        return [f"the document holds no experiment: flow.ext has no {EXPERIMENT_KEY}"]
    out = [f"{f.path}: {f.message}" for f in conformance.validate_doc(doc) if f.level == "error"]
    out += [f"flow.{m}: missing" for m in ("digest", "inputs", "judges", "objective", "acceptance_rule")
            if not flow.get(m)]
    out += [f"flow.ext.{EXPERIMENT_KEY}: {why}" for why in exts.problems(EXPERIMENT_KEY, ext)]
    if out:
        return out
    out = input_problems(_as_input(flow, ext), units=False)
    base = ext["goal"].get("base")
    if [c["name"] for c in ext["candidates"] if c.get("base")] != ([] if base is None else [base]):
        out.append("goal.base: not the one candidate marked as the base")
    names = [c["name"] for c in ext.get("criteria") or ()]
    return out + [f"criteria: {n!r} is there twice" for n in sorted({n for n in names if names.count(n) > 1})]


def _as_input(flow: Mapping[str, Any], ext: Mapping[str, Any]) -> dict[str, Any]:
    """A document as the input that says the same, but for the goal's numbers: one set of rules holds for both."""
    inputs = flow["inputs"]
    same = ("scoring", "candidates", "budget", "usd_per_point", "usd_per_minute", "sure", "min_runs", "held_back_use",
            "seed", "task_weights")
    return {**{m: ext.get(m) for m in same}, "id": flow.get("id"),
            "tasks": {"ids": inputs.get("ids"), "held_back": inputs.get("holdout"), "ref": inputs.get("ref")},
            "goal": {m: v for m, v in ext["goal"].items() if m != "base"},
            "judges": [{"id": j.get("id"), "score": j.get("score")} for j in flow["judges"]],
            "criteria": {c["name"]: c["weight"] for c in ext.get("criteria") or ()} or None}


def read(doc: Mapping[str, Any], lines: Iterable[Mapping[str, Any]] = ()) -> Experiment:
    """The experiment of a flow document and the experiment lines that name it. Raises ValueError for a document that
    holds no experiment of ours. A line that cannot hold is in `refused`, by its id."""
    wrong = document_problems(doc)
    if wrong:
        raise ValueError("; ".join(wrong))
    flow, ext = doc["flow"], doc["flow"]["ext"][EXPERIMENT_KEY]
    ident = flow["id"]
    candidates = [Candidate(c["name"], dict(c.get("parts") or {}), bool(c.get("base")), c.get("cost_hint_usd"))
                  for c in ext["candidates"]]
    refused: dict[str, str] = {}
    problems: list[dict[str, Any]] = []
    priors: dict[str, dict[str, Any]] = {}
    define: Mapping[str, Any] = {}
    for line in lines:  # by time then id
        event = line["event"]
        if event == "define" and not define:
            define = line
        elif event == "candidate":
            why = _join(candidates, line["candidate"])
            if why is not None:
                refused[line["id"]] = why
                problems.append(warnings.make("candidate_refused", experiment=ident, why=why))
        elif event in ("prior", "prior_import"):
            priors[line["id"]] = dict(line)
        elif event == "prior_remove":
            priors.pop(line["target"], None)
    goal = Goal(**{k: ext["goal"].get(k) for k in ("kind", "score", "cost_cap_usd", "margin", "accept_at", "base")})
    if _objective(dict(ext["goal"])) != {k: v for k, v in flow["objective"].items() if k != "ext"}:
        problems.append(warnings.make("goal_disagrees", experiment=ident))
    held = tuple(flow["inputs"].get("holdout") or ())
    return Experiment(
        id=ident, digest=flow["digest"], tasks=tuple(t for t in flow["inputs"].get("ids") or () if t not in held),
        held_back=held, candidates=tuple(candidates), goal=goal,
        scoring=tuple(Scoring(s["name"], s["scale"], tuple(s["range"]) if s.get("range") else None,
                              s.get("better") or "higher") for s in ext["scoring"]),
        judges=tuple(Judge(j["id"], SCORE_BY.get(j["kind"], "program"), j.get("score") or goal.score)
                     for j in flow.get("judges") or ()),
        budget=dict(ext["budget"]), acceptance_rule=copy.deepcopy(dict(flow["acceptance_rule"])),
        sure=ext.get("sure"), min_runs=ext.get("min_runs") or MIN_RUNS,
        held_back_use=ext.get("held_back_use") or "none",
        criteria=tuple((c["name"], float(c["weight"])) for c in ext.get("criteria") or ()),
        task_weights=tuple(sorted((ext.get("task_weights") or {}).items())),
        usd_per_point=ext.get("usd_per_point"), usd_per_minute=ext.get("usd_per_minute"), seed=ext.get("seed") or 0,
        input=copy.deepcopy(dict(ext.get("input") or {})), at=define.get("at") or START,
        prices=(define.get("as_of") or {}).get("prices"), priors=tuple(priors.values()),
        problems=tuple(problems), refused=refused)


def _join(candidates: list[Candidate], given: Mapping[str, Any]) -> str | None:
    """Add a candidate that joins; why it cannot, or None."""
    name, parts = given["name"], dict(given.get("parts") or {})
    known = next((c for c in candidates if c.name == name), None)
    if known is None:
        candidates.append(Candidate(name, parts, False, given.get("cost_hint_usd"), joined=True))
        return None
    if same_json(known.parts, parts):
        return None
    return f"candidate {name!r} has parts {known.parts!r} and a candidate never changes its parts"
