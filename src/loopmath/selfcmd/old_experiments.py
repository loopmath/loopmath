"""What 0.4.6 kept of an experiment, as an input of `experiment define` and the members of its run lines.

Nothing here reads a clock: an experiment found twice is the same experiment. Where the data of 0.4.6 does not allow an
experiment, `CannotBe` says why, and its runs are imported on their own.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping

from .. import compare
from ..contracts import experiment as experiments
from ..contracts import readings
from ..contracts.canon import canonical, short
from ..contracts.state import block_name
from ..contracts.times import START, instant, order
from ..contracts.values import MAX_ID, is_amount, is_name, is_number
from ..ocp.canonical import model_key
from ..screen import design
from .old_home import OldRun

ACCEPTED = "accepted"  # the name of the pass or fail score of an experiment that had no score with a name
ACCEPTED_SCORE = {"name": ACCEPTED, "scale": "fraction"}
PLANNED = {"by": "plan", "p": None, "predicted": None}
JUDGE_BY = {"model": "model", "person": "person", "command": "program"}
AS_BASE = "as in the base"


class CannotBe(ValueError):
    """What 0.4.6 kept is not enough for an experiment."""


@dataclass
class OldExperiment:
    """An experiment of 0.4.6. `runs` are the members of each run's line, by run id. `left` names runs that are not in
    it, as `{id: why}`, and `missing` work that has no run, as `[(what, id, why)]`."""

    of: str
    id: str
    input: dict[str, Any]
    at: str
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    left: dict[str, str] = field(default_factory=dict)
    missing: list[tuple[str, str, str]] = field(default_factory=list)


def check_input(found: OldExperiment) -> OldExperiment:
    """The experiment, when its input is one that can be defined."""
    try:
        problems = experiments.document_problems(experiments.from_input(found.input))
    except experiments.BadInput as exc:
        problems = exc.problems
    if problems:
        raise CannotBe("; ".join(problems))
    return found


# A frontier.


def frontier(rec: Mapping[str, Any], runs: Mapping[str, OldRun]) -> OldExperiment:
    """A frontier as a new experiment (D24): the parts are model and effort, and its runs come with it. A frontier
    states no goal, so this one looks for the best quality and has no cap."""
    ident = str(rec.get("frontier"))
    settings, tasks = _objects(rec.get("settings"), "settings"), _objects(rec.get("tasks"), "tasks")
    weights = {t.get("id"): t.get("weight", 1.0) for t in tasks}
    used = [t for t, w in weights.items() if is_amount(w) and w > 0]
    candidates = []
    for setting in settings:
        parts = {k: setting[k] for k in ("model", "effort") if setting.get(k)}
        one = {"name": setting.get("name"), "parts": parts}
        candidates.append({**one, "cost_hint_usd": setting["cost_hint"]} if setting.get("cost_hint") else one)
    given: dict[str, Any] = {
        "id": ident, "tasks": {"ids": used}, "candidates": candidates, "scoring": [dict(ACCEPTED_SCORE)],
        "goal": {"kind": "best_under_cost", "score": ACCEPTED},
        "note": f"frontier {ident} of loopmath 0.4, with its runs; it started anew"}
    if len({weights[t] for t in used}) > 1:
        given["task_weights"] = {t: weights[t] for t in used}
    if is_amount(rec.get("budget_usd")) and rec["budget_usd"] > 0:
        given["budget"] = {"usd": rec["budget_usd"]}
    if isinstance(rec.get("seed"), int):
        given["seed"] = rec["seed"]
    out = check_input(OldExperiment("frontier", ident, given, _time(rec.get("created"))))
    nth: dict[tuple[str, str], int] = {}
    for trial in _objects(rec.get("trials") or [], "trials"):
        name = str(trial.get("trial"))
        where = _at(settings, trial.get("setting")), _at(tasks, trial.get("task"))
        arm, task = where[0].get("name"), where[1].get("id")
        if arm is None or task is None:
            out.missing.append(("trial", name, "it names a setting or a task that the frontier does not have"))
            continue
        if trial.get("state") != "recorded":
            out.missing.append(("trial", name, "it was handed out and never recorded"))
            continue
        run = trial.get("run")
        if run not in runs:
            out.missing.append(("trial", name, f"its run {run} is not in that folder as a finished run"))
        elif task not in used:
            out.left[run] = f"its task {task!r} has weight 0 in frontier {ident}, so it is none of the experiment's tasks"
        elif trial.get("passed") not in (0, 1):
            out.left[run] = f"frontier {ident} does not say whether it passed"
        else:
            nth[arm, task] = nth.get((arm, task), 0) + 1
            line = {"arm": arm, "task_id": task, "pair": block_name(task, nth[arm, task]), "chosen": _drawn(trial),
                    "outcome": {"accepted": bool(trial["passed"])}}
            if is_amount(trial.get("usd")):
                line["cost"] = {"usd": trial["usd"]}
            out.runs[run] = line
    return out


def _drawn(trial: Mapping[str, Any]) -> dict[str, Any]:
    p, predicted = trial.get("p_task"), trial.get("p_pred")
    return {"by": "draw" if trial.get("explore") else "plan",
            "p": p if is_number(p) and 0 < p <= 1 else None, "predicted": predicted if is_number(predicted) else None}


# A check, and a screen.


def check(rec: Mapping[str, Any], runs: Mapping[str, OldRun], config: Any) -> OldExperiment:
    """A check: the base against one candidate."""
    ident = str(rec.get("check"))
    arms = {arm: _arm_parts(rec.get(arm)) for arm in ("base", "cand")}
    if arms["base"] == arms["cand"]:  # told apart by nothing but their names
        arms = {arm: {} for arm in arms}
    candidates = [{"name": "base", "base": True, "parts": arms["base"]}, {"name": "cand", "parts": arms["cand"]}]
    said = [f"{arm} is {rec[arm].get('label') or rec[arm].get('path')}" for arm in arms]
    names = [{"base": "base", "cand": "cand"} for _ in _objects(rec.get("pairs"), "pairs")]
    return _paired("check", ident, rec, candidates, names, said, runs, config)


def _arm_parts(arm: Any) -> dict[str, Any]:
    if not isinstance(arm, Mapping):
        raise CannotBe("it does not say what its two arms are")
    parts = {"harness": arm.get("harness") or arm.get("label") or arm.get("path")}
    held = arm.get("set")
    return {**parts, **{f"{piece}.set": spec for piece, spec in held.items()}} if isinstance(held, Mapping) else parts


def screen(rec: Mapping[str, Any], runs: Mapping[str, OldRun], config: Any) -> OldExperiment:
    """A screen: a candidate is a set of edits that one of its pairs has, and a part is an edit that is on or off."""
    ident = str(rec.get("screen"))
    edits = [e.get("name") for e in _objects(rec.get("edits"), "edits")]
    sets: list[dict[str, tuple[str, ...]]] = []
    for pair in _objects(rec.get("pairs"), "pairs"):
        row = pair.get("row")
        if not isinstance(row, list) or len(row) != len(edits) or not all(is_number(x) for x in row):
            raise CannotBe("it does not say which edits each pair had on")
        sets.append({arm: tuple(sorted(on)) for arm, on in zip(("A", "B"), design.arms(row, edits))})
    used = sorted({(), *(on for pair in sets for on in pair.values())}, key=lambda on: (len(on), on))
    name = _set_names(used)
    candidates = [{"name": name[on], "parts": {e: e in on for e in edits}, **({} if on else {"base": True})}
                  for on in used]
    names = [{arm: name[on] for arm, on in pair.items()} for pair in sets]
    return _paired("screen", ident, rec, candidates, names, [f"the edits are {', '.join(edits)}"], runs, config)


def _set_names(used: list[tuple[str, ...]]) -> dict[tuple[str, ...], str]:
    """A name for each set of edits: the edits it has, or a short name where that is too long or names two sets."""
    said = {on: "+".join(on) or "base" for on in used}
    twice = Counter(said.values())
    return {on: text if len(text) <= MAX_ID and (twice[text] == 1 or not on) else short("edits_", list(on))
            for on, text in said.items()}


def _paired(of: str, ident: str, rec: Mapping[str, Any], candidates: list[dict[str, Any]],
            names: list[dict[str, str]], said: list[str], runs: Mapping[str, OldRun], config: Any) -> OldExperiment:
    """`names` is the candidate of each arm, pair by pair."""
    pairs, rule = _objects(rec.get("pairs"), "pairs"), rec.get("rule")
    settings = rec.get("settings") if isinstance(rec.get("settings"), Mapping) else {}
    tasks: list[str] = []
    placed: dict[str, dict[str, Any]] = {}
    out = OldExperiment(of, ident, {}, _time(rec.get("created_at")))
    count: dict[str, int] = {}
    for pair, name in zip(pairs, names):
        task = pair["task"].get("id") if isinstance(pair.get("task"), Mapping) else None
        if not is_name(task):  # a pair takes its task from its first run, so this one has none
            continue
        if task not in tasks:
            tasks.append(task)
        count[task] = count.get(task, 0) + 1
        for arm, run in (pair.get("runs") or {}).items():
            if arm not in name or not run:
                continue
            if run not in runs:
                out.missing.append(("run", run, f"{of} {ident} names it, and it is not there as a finished run"))
                continue
            placed[run] = {"arm": name[arm], "task_id": task, "pair": block_name(task, count[task]),
                           "chosen": dict(PLANNED)}
    if not tasks:
        raise CannotBe("none of its pairs has a task yet")
    scoring, seen, judges = _scores(rule, placed, runs, config, out)
    given: dict[str, Any] = {
        "id": ident, "tasks": {"ids": tasks}, "candidates": candidates, "scoring": [scoring],
        "goal": _goal(settings, scoring), "budget": {"runs": sum(len(name) for name in names)},
        "note": f"{of} {ident} of loopmath 0.4, judged by the rule {rule}: {'; '.join(said)}"}
    if judges:
        given["judges"] = judges
    if is_amount(settings.get("budget_usd")) and settings["budget_usd"] > 0:
        given["budget"]["usd"] = settings["budget_usd"]
    if is_number(settings.get("confidence")) and 0.5 < settings["confidence"] < 1:
        given["sure"] = settings["confidence"]
    if isinstance(settings.get("seed"), int) and not isinstance(settings["seed"], bool):
        given["seed"] = settings["seed"]
    out.input = given
    check_input(out)
    out.runs = {run: {**line, **seen[run]} for run, line in placed.items() if run in seen}
    return out


def _scores(rule: Any, placed: Mapping[str, Any], runs: Mapping[str, OldRun], config: Any, out: OldExperiment,
            ) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """How the runs are scored, each run's outcome as 0.4.6 reads it, and the judges when they have names. A run that
    0.4.6 cannot read is left out."""
    try:
        named = compare.score_rule(rule)
        compare.resolve_rule(rule, config)
    except (ValueError, TypeError, AttributeError) as exc:
        raise CannotBe(f"its rule {rule!r} cannot be read: {exc}") from None
    held: dict[str, Any] = {}
    for run in placed:
        try:
            held[run] = compare.observe(runs[run].doc, rule, config=config)
        except (ValueError, TypeError) as exc:
            out.left[run] = f"{out.of} {out.id} cannot read it: {exc}"
    if named is None:
        outcomes = {run: _outcome(runs[run], seen.outcome) for run, seen in held.items()}
        return dict(ACCEPTED_SCORE), outcomes, []
    name, lower = named
    scored = [s for s in held.values() if s.outcome is not None]
    if any(s.scale != "fraction" or not 0 <= s.outcome <= 1 for s in scored) or not scored:
        raise CannotBe(f"its score {name!r} is not known to go from 0 to 1, and an experiment needs the range of a score"
                       if scored else f"none of its runs has the score {name!r}, so its range is not known")
    inside = {run: _judges(runs[run], name) for run in held}
    judges = {ident: by for found in inside.values() for ident, by in found.items()}
    if any(not inside[run] and seen.outcome is not None for run, seen in held.items()):
        judges.setdefault(readings.OUTCOME, "program")
    outcomes = {run: _outcome(runs[run], None if inside[run] else seen.outcome) for run, seen in held.items()}
    return ({"name": name, "scale": "fraction", "better": "lower" if lower else "higher"}, outcomes,
            [{"id": ident, "by": judges[ident], "score": name} for ident in sorted(judges)])


def _judges(run: OldRun, name: str) -> dict[str, str]:
    """Who gave that score in the run's document, where it is then read from."""
    found = (readings.from_signal(signal, run.id) for signal in run.doc["run"].get("signals") or ())
    return {reading["judge"]: "person" if reading.get("by") == "person" else "model" for reading in found
            if reading is not None and reading["name"] == name}


def _outcome(run: OldRun, value: Any) -> dict[str, Any]:
    """The outcome 0.4.6 reads of a run. A failed run of which nothing else is said has none."""
    if value is None or how(run) == "failed":
        return {}
    return {"outcome": {"accepted": value}} if isinstance(value, bool) else {"outcome": {"score": value}}


def how(run: OldRun) -> str:
    """The status of a run's line: failed when its attempts failed and nobody said how it went, else done."""
    return "failed" if compare._failed(run.doc) and not run.doc["run"].get("signals") else "done"


def _goal(settings: Mapping[str, Any], scoring: Mapping[str, Any]) -> dict[str, Any]:
    """Cost per accepted result, or the gain. A screen's third objective, the cost of a run, has no goal of its own."""
    if scoring["name"] == ACCEPTED and settings.get("objective") != "gain":
        return {"kind": "cost_per_accepted", "score": ACCEPTED, "accept_at": 1}
    return {"kind": "best_under_cost", "score": scoring["name"]}


# A flow.


def flow(folder: Any, runs: Mapping[str, OldRun]) -> OldExperiment:
    """A flow folder: the base and the arms of its plan, and the runs recorded for the flow as it is now."""
    flow, ident = folder.flow, folder.flow.id
    mine = {run: old for run, old in runs.items() if _flow_of(old).get("id") == ident}
    current = {run: old for run, old in mine.items() if _flow_of(old).get("digest") == folder.digest}
    out = OldExperiment("flow", ident, {}, _first_time(mine.values()))
    out.left = {run: f"it was recorded for another version of flow {ident} than the one in the folder"
                for run in mine if run not in current}
    arms = [a for a in folder.plan.arms if a.id != "base"] if folder.plan is not None and not folder.plan_stale else []
    ids, held = list(flow.inputs.ids or ()), list(flow.inputs.holdout or ())
    if not ids and not held:
        ids = sorted({t for t in (_task_of(old) for old in current.values()) if t})
    ids += [task for task in held if task not in ids]
    if not ids:
        raise CannotBe("it lists no inputs, and none of its runs names one")
    judges, scoring, goal = _judging(flow)
    given: dict[str, Any] = {
        "id": ident, "tasks": {"ids": ids, "held_back": held, "ref": flow.inputs.ref},
        "candidates": _arms(flow, arms), "scoring": scoring, "goal": goal,
        "note": f"flow {ident} of loopmath 0.4, version {flow.version}"}
    if judges:
        given["judges"] = judges
    if folder.plan is not None and not folder.plan_stale:
        given["seed"] = folder.plan.seed
        if folder.plan.budget_usd:
            given["budget"] = {"usd": folder.plan.budget_usd}
    out.input = given
    check_input(out)
    names = {c["name"] for c in given["candidates"]}
    for run, old in current.items():
        arm, task = _flow_of(old).get("arm") or "base", _task_of(old)
        if arm not in names:
            out.left[run] = f"its arm {arm!r} is none of the arms of flow {ident} in the folder"
        elif task not in ids:
            out.left[run] = f"its input {task!r} is none of those flow {ident} lists"
        else:
            slate = old.doc["run"].get("slate")
            pair = slate.get("id") if isinstance(slate, Mapping) else None
            line = {"arm": arm, "task_id": task, "chosen": dict(PLANNED), **({"pair": pair} if is_name(pair) else {})}
            if not judges:
                line.update(_outcome(old, compare.observe(old.doc, compare.ACCEPT).outcome))
            out.runs[run] = line
    return out


def _judging(flow: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """The judges, the scores they give and the goal. A flow with no judges is judged by its acceptance rule."""
    from ..flows.records import judge_scale, judge_score

    objective = flow.objective
    scoring: dict[str, dict[str, Any]] = {}
    judges = []
    for judge in flow.judges or ():
        name, scale = judge_score(judge, objective), judge_scale(judge)
        one: dict[str, Any] = {"name": name, "scale": scale, **({"range": list(judge.range)} if judge.range else {})}
        if scoring.setdefault(name, one) != one:
            raise CannotBe(f"two of its judges give {name!r} on two scales")
        judges.append({"id": judge.id, "by": JUDGE_BY.get(judge.kind, "program"), "score": name})
    if not judges:
        scoring[ACCEPTED] = dict(ACCEPTED_SCORE)
    score = objective.score if objective.score in scoring else ACCEPTED if not judges else objective.score
    if score not in scoring:
        raise CannotBe(f"none of its judges gives the score {score!r} of its objective")
    rule = flow.acceptance_rule.get("score") if isinstance(flow.acceptance_rule, Mapping) else None
    ruled = rule if isinstance(rule, Mapping) and rule.get("name") == score else {}
    if ruled.get("better") in ("higher", "lower"):
        scoring[score]["better"] = ruled["better"]
    goal: dict[str, Any] = {"kind": objective.kind, "score": score}
    if objective.kind == "cheapest_within_margin":
        low, high = scoring[score].get("range") or (0, 1)  # a flow's margin is on 0 to 1
        goal["margin"] = objective.margin * (high - low) if is_number(objective.margin) else None
    if objective.kind == "best_under_cost" and objective.cost_cap_usd:
        goal["cost_cap_usd"] = objective.cost_cap_usd
    if objective.kind == "cost_per_accepted":
        goal["accept_at"] = ruled["target"] if is_number(ruled.get("target")) else 1
    return judges, list(scoring.values()), goal


def _arms(flow: Any, arms: list[Any]) -> list[dict[str, Any]]:
    """The base and the plan's arms. A part is a place that an edit of some arm changes."""
    base = {_place(edit): _in_base(flow.configuration, edit) for arm in arms for edit in arm.edits}
    out = [{"name": "base", "base": True, "parts": dict(base)}]
    return out + [{"name": arm.id, "parts": {**base, **{_place(e): _value(e) for e in arm.edits}}} for arm in arms]


def _place(edit: Any) -> str:
    if edit.kind in ("check_add", "check_remove", "merge"):
        named = edit.value.get("id") if isinstance(edit.value, Mapping) else edit.value
        return f"{'merge' if edit.kind == 'merge' else 'check'}.{named}"
    return ".".join(x for x in (edit.piece, edit.key or edit.kind) if x)


def _value(edit: Any) -> Any:
    if edit.kind in ("drop", "check_add", "check_remove", "merge"):
        return edit.kind not in ("check_remove",)
    return _plain(model_key(edit.value) if edit.kind == "model" else edit.value)


def _in_base(configuration: Mapping[str, Any], edit: Any) -> Any:
    """What the base has in the place an edit changes."""
    if edit.kind in ("drop", "check_add", "check_remove", "merge"):
        return edit.kind == "check_remove"
    held = configuration.get("settings")
    setting = held.get(edit.piece) if isinstance(held, Mapping) else None
    if not isinstance(setting, Mapping):
        return AS_BASE
    if edit.kind == "model":
        return _plain(model_key(setting.get("model")))
    if edit.kind == "option":
        options = setting.get("options")
        return _plain(options.get(edit.key)) if isinstance(options, Mapping) else AS_BASE
    return _plain(setting.get("effort")) if edit.kind == "effort" else AS_BASE


def _plain(value: Any) -> Any:
    if value is None:
        return AS_BASE
    return value if isinstance(value, (str, int, float, bool)) else canonical(value)


# Small things.


def _flow_of(old: OldRun) -> Mapping[str, Any]:
    held = old.doc["run"].get("flow")
    return held if isinstance(held, Mapping) else {}


def _task_of(old: OldRun) -> str | None:
    task = old.doc["run"].get("task")
    return task.get("id") if isinstance(task, Mapping) and is_name(task.get("id")) else None


def _objects(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list) or not all(isinstance(x, Mapping) for x in value):
        raise CannotBe(f"its {what} cannot be read")
    return value


def _at(items: list[Any], index: Any) -> Mapping[str, Any]:
    return items[index] if isinstance(index, int) and 0 <= index < len(items) else {}


def _time(value: Any) -> str:
    return value if instant(value) is not None else START


def _first_time(runs: Any) -> str:
    times = [r.doc["run"]["started_at"] for r in runs if instant(r.doc["run"].get("started_at")) is not None]
    return min(times, key=lambda t: order(t, ""), default=START)
