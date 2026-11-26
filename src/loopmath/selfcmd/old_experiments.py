"""What 0.4.6 kept of an experiment, as an input of `experiment define` and the members of its run lines.

Nothing here reads a clock: an experiment found twice is the same experiment. Where the data of 0.4.6 does not allow an
experiment, `CannotBe` says why, and its runs are imported on their own.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from .. import compare
from ..contracts import experiment as experiments
from ..contracts import readings
from ..contracts.canon import canonical, sha256, short
from ..contracts.lines import Line
from ..contracts.state import block_name
from ..contracts.times import START, instant, order
from ..contracts.values import MAX_ID, is_amount, is_name, is_number
from ..harness_runs.rows import SCHEMA
from ..ocp.canonical import model_key
from .old_home import OldRun

ACCEPTED = "accepted"  # the name of the pass or fail score of an experiment that had no score with a name
ACCEPTED_SCORE = {"name": ACCEPTED, "scale": "fraction"}
PLANNED = {"by": "plan", "p": None, "predicted": None}
JUDGE_BY = {"model": "model", "person": "person", "command": "program"}
AS_BASE = "as in the base"
AS_READ = "as-read-by-loopmath-0.4"  # the judge of the one value that 0.4.6 made of what a run's judges gave
OF_A_CHECK = ("budget_usd", "objective", "floor", "confidence", "horizon_runs", "value_usd", "min_pairs", "value_stop",
              "pair_price")  # the settings of a check that its comparison took


class CannotBe(ValueError):
    """What 0.4.6 kept is not enough for an experiment."""


@dataclass
class OldExperiment:
    """An experiment of 0.4.6. `runs` are the members of each run's line, by run id, and `was` what 0.4.6 read of each:
    one value in the units of the score, or none. `left` names runs that are not in it, as `{id: why}`, and `missing`
    work that has no run, as `[(what, id, why)]`."""

    of: str
    id: str
    input: dict[str, Any]
    at: str
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    was: dict[str, list[Any]] = field(default_factory=dict)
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


def run_line(run: OldRun, members: Mapping[str, Any] | None = None, experiment: str | None = None) -> Line:
    """The line of a run, with its document."""
    held = run.doc["run"]
    line: Line = {"schema": SCHEMA, "id": run.id, "document": {"sha256": sha256(run.data)}}
    if experiment is not None:
        line["experiment"] = experiment
    line.update(members or {"task_id": _task_of(run) or run.id})
    line.setdefault("status", "failed" if compare._failed(run.doc) else "done")
    for at in ("started_at", "ended_at"):
        if instant(held.get(at)) is not None:
            line[at] = held[at]
    return line


def as_read(found: OldExperiment) -> OldExperiment:
    """The same experiment with the value that 0.4.6 read of a run as the one score of it, by a judge that is named as
    what it is. What the run's own judges gave is in its document alone, so that it does not count a second time."""
    score = found.input["goal"]["score"]
    given = {**found.input, "scoring": [one for one in found.input["scoring"] if one["name"] == score],
             "judges": [{"id": AS_READ, "by": "program", "score": score}],
             "note": f"{found.input['note']}; a run has one score, the value that loopmath 0.4 read of it, and what "
                     "its judges gave is in its document"}
    runs = {}
    for run, members in found.runs.items():
        runs[run] = {name: value for name, value in members.items() if name != "outcome"}
        for value in found.was[run]:
            runs[run]["outcome"] = {"score": float(value), "judge": AS_READ}
    return replace(found, input=given, runs=runs)


def wanted(found: OldExperiment) -> dict[str, float | None]:
    """The quality that each run had in 0.4.6, on 0 to 1, or None for one with no score."""
    scoring = experiments.read(experiments.from_input(found.input)).scoring_of(found.input["goal"]["score"])
    return {run: readings.unit(float(found.was[run][0]), scoring) if found.was[run] else None for run in found.runs}


def _with_status(found: OldExperiment, runs: Mapping[str, OldRun]) -> OldExperiment:
    """The experiment, with the status of each run. A run whose attempts failed and of which 0.4.6 read nothing failed:
    its key is to be had again (C21)."""
    for run, members in found.runs.items():
        members["status"] = "failed" if not found.was[run] and compare._failed(runs[run].doc) else "done"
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
            out.runs[run], out.was[run] = line, [trial["passed"]]
    return _with_status(out, runs)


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
    from ..screen import design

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
    finished: dict[str, str] = {}  # the arm of each run that 0.4.6 read
    out = OldExperiment(of, ident, {}, _time(rec.get("created_at")))
    count: dict[str, int] = {}
    for pair, name in zip(pairs, names):
        task = pair["task"].get("id") if isinstance(pair.get("task"), Mapping) else None
        named_task = is_name(task)
        if named_task:
            tasks += [] if task in tasks else [task]
            count[task] = count.get(task, 0) + 1
        for arm, run in (pair.get("runs") or {}).items():
            if arm not in name or not run:
                continue
            if run in runs:
                finished[run] = arm
            if not named_task:  # a pair takes its task from its first run, and that one has no task, or is not there
                continue
            if run not in runs:
                out.missing.append(("run", run, f"{of} {ident} names it, and it is not there as a finished run"))
                continue
            placed[run] = {"arm": name[arm], "task_id": task, "pair": block_name(task, count[task]),
                           "chosen": dict(PLANNED)}
    named = _named(rule, config)
    goal = _goal(settings, named)
    if not tasks:
        raise CannotBe("none of its pairs has a task yet")
    scoring, out.was = _scores(rule, named, {run: runs[run] for run in placed}, config, out,
                               [runs[run].doc for run in finished])
    if of == "check" and named is None and not settings.get("objective"):
        arms = {arm: [runs[run].doc for run, its in finished.items() if its == arm and
                      (run in out.was or run not in placed)] for arm in ("base", "cand")}
        goal = _goal({"objective": _objective(arms, rule, settings, len(pairs), config)}, named)
    floor = settings.get("floor")
    if is_number(floor):
        said = [*said, f"it looked for an improvement of more than {floor:g}"]
    given: dict[str, Any] = {
        "id": ident, "tasks": {"ids": tasks}, "candidates": candidates, "scoring": [scoring],
        "goal": goal, "budget": {"runs": sum(len(name) for name in names)},
        "note": f"{of} {ident} of loopmath 0.4, judged by the rule {rule}: {'; '.join(said)}"}
    if is_amount(settings.get("budget_usd")) and settings["budget_usd"] > 0:
        given["budget"]["usd"] = settings["budget_usd"]
    if is_number(settings.get("confidence")) and 0.5 < settings["confidence"] < 1:
        given["sure"] = settings["confidence"]
    if isinstance(settings.get("seed"), int) and not isinstance(settings["seed"], bool):
        given["seed"] = settings["seed"]
    judges, inside = _judged({run: runs[run] for run in out.was}, out.was, named[0] if named else None)
    out.input = {**given, "judges": judges} if judges else given
    out.runs = {run: {**placed[run], **({} if run in inside else _outcome(values))} for run, values in out.was.items()}
    return _with_status(check_input(out), runs)


def _named(rule: Any, config: Any) -> tuple[str, bool] | None:
    """The score of a score rule and whether a lower one is better, or None for a rule that accepts a run or not."""
    try:
        named = compare.score_rule(rule)
        compare.resolve_rule(rule, config)
    except (ValueError, TypeError, AttributeError) as exc:
        raise CannotBe(f"its rule {rule!r} cannot be read: {exc}") from None
    return named


def _goal(settings: Mapping[str, Any], named: tuple[str, bool] | None) -> dict[str, Any]:
    """The gain, or the cost per accepted result. What else 0.4.6 could look for is no goal of an experiment (D5)."""
    objective = settings.get("objective") or ("gain" if named else "cpar")
    if objective == "gain":
        return {"kind": "best_under_cost", "score": named[0] if named else ACCEPTED}
    if objective == "cpar" and named is None:
        return {"kind": "cost_per_accepted", "score": ACCEPTED, "accept_at": 1}
    raise CannotBe(f"its objective {objective!r} is none of the goals of an experiment")


def _objective(arms: Mapping[str, list[Any]], rule: Any, settings: Mapping[str, Any], most: int, config: Any) -> str:
    """The objective that a check of 0.4.6 took on its runs when none was named: the cost per accepted result, or the
    gain where a run has no dollars."""
    given = {name: settings[name] for name in OF_A_CHECK if settings.get(name) is not None}
    try:
        return compare.paired(arms["base"], arms["cand"], rule=rule, seed=int(settings.get("seed") or 0),
                              config=config, max_pairs=most, lookahead=False, **given).objective
    except ValueError as exc:
        raise CannotBe(f"loopmath 0.4 gave no answer on its runs: {exc}") from None


def _scores(rule: Any, named: tuple[str, bool] | None, runs: Mapping[str, OldRun], config: Any, out: OldExperiment,
            finished: list[Any]) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """How the runs are scored, and what 0.4.6 reads of each: one value, or none. A run that it cannot read is left
    out. The judges of a flow's runs are fitted once for both arms of a check, on all its finished runs, and for each
    run alone in a screen."""
    quality = compare._flow_quality(finished) if out.of == "check" else None
    held: dict[str, Any] = {}
    for run, old in runs.items():
        try:
            compare.observe(old.doc, rule, config=config)
            [held[run]] = compare._observations([old.doc], rule, None, config, quality=quality)
        except (ValueError, TypeError) as exc:
            out.left[run] = f"{out.of} {out.id} cannot read it: {exc}"
    if named is None:
        return dict(ACCEPTED_SCORE), {run: _accepted(seen.outcome, runs[run].doc, lambda doc: compare._observations(
            [doc], rule, None, config, costs=False, quality=quality)[0].outcome) for run, seen in held.items()}
    name, lower = named
    scored = [s for s in held.values() if s.outcome is not None]
    if any(s.scale != "fraction" or not 0 <= s.outcome <= 1 for s in scored) or not scored:
        raise CannotBe(f"its score {name!r} is not known to go from 0 to 1, and an experiment needs the range of a score"
                       if scored else f"none of its runs has the score {name!r}, so its range is not known")
    return ({"name": name, "scale": "fraction", "better": "lower" if lower else "higher"},
            {run: [] if seen.outcome is None else [seen.outcome] for run, seen in held.items()})


def _accepted(outcome: bool | None, doc: Mapping[str, Any], read: Any) -> list[bool]:
    """What was said of a run. 0.4.6 reads a run that failed, and of which nothing is said, as not accepted."""
    if outcome is False and compare._failed(dict(doc)) and read({**doc, "attempts": []}) is None:
        return []
    return [] if outcome is None else [outcome]


def _judged(runs: Mapping[str, OldRun], was: Mapping[str, list[Any]], name: str | None,
            ) -> tuple[list[dict[str, Any]], set[str]]:
    """The judges with a name whose score 0.4.6 read, and the runs that are read from their documents for it."""
    by: dict[str, str] = {}
    inside = set()
    for run, values in was.items():
        signal = compare.last_score_signal(runs[run].doc, name) if name and values else None
        reading = readings.from_signal(signal, run) if signal else None
        if reading is not None:
            by[reading["judge"]] = "person" if reading.get("by") == "person" else "model"
            inside.add(run)
    if any(values and run not in inside for run, values in was.items()):
        by.setdefault(readings.OUTCOME, "program")
    return [{"id": ident, "by": by[ident], "score": name} for ident in sorted(by)] if inside else [], inside


def _outcome(values: list[Any]) -> dict[str, Any]:
    """The outcome of a row that says what 0.4.6 read of a run."""
    if not values:
        return {}
    [value] = values
    return {"outcome": {"accepted": value}} if isinstance(value, bool) else {"outcome": {"score": value}}


# A flow.


def flow(folder: Any, runs: Mapping[str, OldRun]) -> OldExperiment:
    """A flow folder: the base and the arms of its plan, and the runs recorded for the flow as it is now."""
    from ..flows import plan as flow_plan

    flow, ident = folder.flow, folder.flow.id
    mine = {run: old for run, old in runs.items() if _flow_of(old).get("id") == ident}
    current = flow_plan.flow_runs(folder, [old.doc for old in mine.values()])
    out = OldExperiment("flow", ident, {}, _first_time(mine.values()))
    out.left = {run: f"it was recorded for another version of flow {ident} than the one in the folder"
                for run in mine if run not in current}
    plan = None if folder.plan_stale else folder.plan
    ids, held = list(flow.inputs.ids or ()), list(flow.inputs.holdout or ())
    if not ids and not held:
        ids = sorted({t for t in (_task_of(runs[run]) for run in current) if t})
    ids += [task for task in held if task not in ids]
    if not ids:
        raise CannotBe("it lists no inputs, and none of its runs names one")
    judges, scoring, goal = _judging(flow, plan)
    given: dict[str, Any] = {
        "id": ident, "tasks": {"ids": ids, "held_back": held, "ref": flow.inputs.ref},
        "candidates": _arms(flow, [a for a in plan.arms if a.id != "base"] if plan is not None else []),
        "scoring": scoring, "goal": goal, "note": f"flow {ident} of loopmath 0.4, version {flow.version}"}
    if judges:
        given["judges"] = judges
    if plan is not None:
        given["seed"] = plan.seed
        if plan.budget_usd:
            given["budget"] = {"usd": plan.budget_usd}
    out.input = given
    check_input(out)
    names = {c["name"] for c in given["candidates"]}
    asked = _asked(folder, plan, current)
    for run, doc in current.items():
        arm, task = _flow_of(runs[run]).get("arm") or "base", _task_of(runs[run])
        if arm not in names:
            out.left[run] = f"its arm {arm!r} is none of the arms of flow {ident} in the folder"
        elif task not in ids:
            out.left[run] = f"its input {task!r} is none of those flow {ident} lists"
        else:
            slate = doc["run"].get("slate")
            pair = slate.get("id") if isinstance(slate, Mapping) else None
            out.runs[run] = {"arm": arm, "task_id": task, **({"chosen": dict(PLANNED)} if run in asked else {}),
                             **({"pair": pair} if is_name(pair) else {})}
    was = _flow_reads(flow, current, goal, scoring)
    out.was = {run: was[run] for run in out.runs}
    if not judges:
        for run, line in out.runs.items():
            line.update(_outcome(out.was[run]))
    return _with_status(out, runs)


def _asked(folder: Any, plan: Any, docs: Mapping[str, Any]) -> set[str]:
    """The runs that the plan asked for (D15): it names the run, and the run is what it planned under that name. Of any
    other nobody is known to have asked for it."""
    from ..flows import check as flow_check
    from ..flows import next as flow_next
    from ..flows import plan as flow_plan

    out: set[str] = set()
    made = {arm.id: (arm.configuration or {}).get("id") for arm in plan.arms} if plan is not None else {}
    for experiment in plan.experiments if plan is not None else ():
        split = experiment.split or "train"
        pool = flow_next.input_pool(folder.flow, split)
        for i, (key, *arms) in enumerate(flow_plan.pairs(plan, experiment)):
            members = flow_plan.run_ids(key)
            for run, arm in zip(members, arms):
                planned = {"arm": arm, "split": split, "input": pool[i % len(pool)] if pool else None,
                           "slate": f"slt_{key}", "members": members, "configuration": made.get(arm)}
                if run in docs and docs[run]["run"]["flow"].get("plan") == plan.id and \
                        flow_check._not_planned(docs[run], planned) is None:
                    out.add(run)
    return out


def _judging(flow: Any, plan: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """The judges, the scores they give and the goal. What a run of a flow is accepted by is its rule, which may ask for
    more than a score, so under the cost per accepted result a run has one score: whether it was accepted."""
    from ..flows.records import judge_scale, judge_score

    objective = flow.objective
    if objective.reference not in (None, "base"):
        raise CannotBe(f"it compares with {objective.reference!r}, and an experiment with its base")
    if objective.kind == "cost_per_accepted":
        return [], [dict(ACCEPTED_SCORE)], {"kind": objective.kind, "score": ACCEPTED, "accept_at": 1}
    scoring: dict[str, dict[str, Any]] = {}
    judges = []
    for judge in flow.judges or ():
        name, scale = judge_score(judge, objective), judge_scale(judge)
        one: dict[str, Any] = {"name": name, "scale": scale, **({"range": list(judge.range)} if judge.range else {})}
        if scoring.setdefault(name, one) != one:
            raise CannotBe(f"two of its judges give {name!r} on two scales")
        judges.append({"id": judge.id, "by": JUDGE_BY.get(judge.kind, "program"), "score": name})
    score = objective.score
    if score not in scoring:
        raise CannotBe(f"no judge gives the score {score!r} of its objective")
    rule = flow.acceptance_rule.get("score") if isinstance(flow.acceptance_rule, Mapping) else None
    if isinstance(rule, Mapping) and rule.get("name") == score and rule.get("better") == "lower":
        raise CannotBe(f"a lower {score!r} is better for its rule, and a higher one for its objective")
    goal: dict[str, Any] = {"kind": objective.kind, "score": score}
    if objective.kind == "cheapest_within_margin":
        low, high = scoring[score].get("range") or (0, 1)  # a flow's margin is on 0 to 1
        margin = objective.margin if plan is None else plan.margin
        goal["margin"] = margin * (high - low) if is_number(margin) else None
    if objective.kind == "best_under_cost" and objective.cost_cap_usd:
        goal["cost_cap_usd"] = objective.cost_cap_usd
    return judges, list(scoring.values()), goal


def _flow_reads(flow: Any, docs: Mapping[str, dict[str, Any]], goal: Mapping[str, Any],
                scoring: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """What 0.4.6 reads of each run of a flow: the quality that one fit of all its judges gives, or whether the run was
    accepted."""
    from ..flows import check as flow_check
    from ..flows import plan as flow_plan

    quality, _ = flow_plan.quality_and_fit(flow, docs, None, None)
    if goal["kind"] == "cost_per_accepted":
        accepted = flow_check._acceptance(flow)
        return {run: _accepted(accepted(doc, quality), doc, lambda one: accepted(one, quality))
                for run, doc in docs.items()}
    low, high = next(one for one in scoring if one["name"] == goal["score"]).get("range") or (0.0, 1.0)
    found = {run: flow_check._quality(quality, run) for run in docs}
    return {run: [] if value is None else [low + value * (high - low)] for run, value in found.items()}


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
