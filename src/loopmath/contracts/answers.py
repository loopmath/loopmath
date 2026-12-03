"""The answers of `next` and `describe`, and the lines that act on them.

A policy builds its answer with `next_answer`, which fills what every answer must have. An answer is sealed: its `id`
is a digest of its own bytes, so an answer that was changed is found out.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Iterable, Mapping, Sequence

from . import DESCRIBE_SCHEMA, LOG_SCHEMA, NEXT_SCHEMA, SOFTWARE, goals, warnings
from .canon import short
from .experiment import Experiment
from .lines import Line, check_line, chosen_problems, new_id, overruled
from .state import EXTRA, FAILED, NOT_ASKED, REPLACED, UNDECLARED, UNKNOWN_TASK, LoopState, Overview, handout_id
from .values import is_name, is_number

ACTIONS = ("run", "wait", "stop")
PURPOSES = ("search", "sharpen", "held_back")
NEXT_MEMBERS = ("schema", "id", "experiment", "as_of", "fit", "action", "runs", "value", "price_usd", "wait", "stop",
                "rests_on", "spent", "budget", "warnings", "numbers")
DESCRIBE_MEMBERS = ("schema", "id", "experiment", "as_of", "fit", "goal", "candidates", "tasks", "criteria",
                    "lost_where", "parts", "decisions", "rests_on", "spent", "budget", "warnings", "numbers")
RUN_MEMBERS = ("id", "experiment", "task_id", "arm", "parts", "config", "pair", "purpose", "chosen", "replaces",
               "judges", "person")
STOP_MEMBERS = ("verdict", "candidate", "goal", "sure", "line", "looks", "claim", "grounds", "checked",
                "not_checked")
RESTS_MEMBERS = ("own_runs", "priced_runs", "not_asked_runs", "pooled_with", "prior_only")
RESTS_COUNTS = (UNDECLARED, EXTRA, REPLACED, FAILED, "no score", "not used")
_OPEN_SIZE = 24


def as_of(log: str, prices: str, files: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Which state an answer is of: the log's stamp, the price table's digest, the software, and each log file with its
    count of lines."""
    out: dict[str, Any] = {"log": log, "prices": prices, "software": SOFTWARE}
    out["files"] = sorted(({"name": f["name"], "lines": f["lines"]} for f in files),
                          key=lambda f: (f["name"], f["lines"]))
    return out


STATE = ("log", "prices", "software")  # the members of `as_of` that name a state


def plain_as_of(value: Mapping[str, Any]) -> dict[str, Any]:
    """The three members that name a state, without the list of files."""
    return {k: value[k] for k in STATE}


def seal(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The answer with its `id`: a digest of every other member."""
    out = {k: v for k, v in answer.items() if k != "id"}
    ident = short("ans_", out, _OPEN_SIZE)
    return {"schema": out.get("schema"), "id": ident, **{k: v for k, v in out.items() if k != "schema"}}


def key(command: str, experiment: str | None, options: Mapping[str, Any], fit: Mapping[str, Any],
        as_of: Mapping[str, Any]) -> str:
    """The key of a cached answer: two experiments, two options, two fits or two states never share one."""
    return short("key_", [command, experiment, dict(options), dict(fit), plain_as_of(as_of)], _OPEN_SIZE)


# What every answer has.


def fit_of(engine: Any) -> dict[str, Any]:
    """Which fit an answer came from."""
    return {"engine": getattr(engine, "name", type(engine).__name__), "kind": engine.fit_kind}


def rests_on(experiment: Experiment, engine: Any, state: LoopState) -> dict[str, Any]:
    """What an answer rests on: per listed candidate its own runs under its own name, how many of them have a score and
    dollars and how many were not asked for, the names it is pooled with, and whether it rests on a prior alone; and the
    runs that count in another way."""
    by_key: dict[str, list[str]] = {}
    for name in experiment.names:
        by_key.setdefault(goals.key_of(engine, name), []).append(name)
    per: dict[str, Any] = {}
    for name in experiment.names:
        own = _own(state, name)
        per[name] = {"own_runs": len(own), "priced_runs": _priced(state, own),
                     "not_asked_runs": sum(NOT_ASKED in c.counts and state.runs[r].arm == name
                                           for r, c in state.counted.items()),
                     "pooled_with": [n for n in by_key[goals.key_of(engine, name)] if n != name],
                     "prior_only": bool(engine.support(goals.key_of(engine, name))["prior_only"])}
    return {"candidates": per, **_other_runs(state)}


def rests_on_all(state: Overview) -> dict[str, Any]:
    """What an answer about everything rests on: the counts of every experiment, and their sums."""
    per: dict[str, dict[str, int]] = {}
    for ident, held in state.states.items():
        own = list(held.filler.values())
        per[ident] = {"own_runs": len(own), "priced_runs": _priced(held, own), "not_asked_runs": held.count(NOT_ASKED),
                      **_other_runs(held)}
    words = ("own_runs", "priced_runs", "not_asked_runs", *RESTS_COUNTS)
    return {"candidates": {}, "experiments": per, **{w: sum(counts[w] for counts in per.values()) for w in words}}


def _own(state: LoopState, name: str) -> list[str]:
    """The runs that fill a block under a name."""
    return [r for r in state.filler.values() if state.runs[r].arm == name]


def _priced(state: LoopState, runs: Iterable[str]) -> int:
    """How many of some runs give the belief a cost: those with a score and dollars."""
    return sum(r in state.scored and state.runs[r].usd is not None for r in runs)


def _other_runs(state: LoopState) -> dict[str, int]:
    """The counts of the runs that count in another way."""
    return {UNDECLARED: state.count(UNDECLARED), EXTRA: state.count(EXTRA), REPLACED: state.count(REPLACED),
            FAILED: state.count(FAILED), "no score": len(state.no_score), "not used": state.count(UNKNOWN_TASK)}


def spent_of(state: LoopState) -> dict[str, Any]:
    """What was spent: dollars on runs, dollars on judging, and how many runs have unknown dollars."""
    return {"runs_usd": state.spent.runs_usd, "judging_usd": state.spent.judging_usd, "unknown": state.spent.unknown}


def next_answer(experiment: Experiment, engine: Any, state: LoopState, *, action: str,
                runs: Sequence[Mapping[str, Any]] = (), value: Mapping[str, Any] | None = None,
                wait: Mapping[str, Any] | None = None, stop: "goals.Verdict | Mapping[str, Any] | None" = None,
                warn: Iterable[Mapping[str, Any]] = (), numbers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A sealed answer of `next`. The policy gives the action and what goes with it; the rest is the same for every
    policy."""
    price: dict[str, Any] = {"usd": None, "why": "no runs are handed out"}
    if runs:
        planned = goals.price_of(engine, experiment, state, [r["arm"] for r in runs])
        price = {"usd": planned, "why": None if planned is not None else "no price can be planned for a run"}
    if value is None:
        why = "no runs are handed out" if not runs else \
            ("the experiment states no dollars for a point of quality" if experiment.usd_per_point is None else
             "this policy does not work out what a run is worth")
        value = {"usd": None, "why": why}
    answer = {
        "schema": NEXT_SCHEMA, "experiment": experiment.id, "as_of": dict(state.as_of), "fit": fit_of(engine),
        "action": action, "runs": [dict(r) for r in runs], "value": dict(value), "price_usd": price,
        "wait": dict(wait) if wait is not None else None, "stop": _stop(stop, experiment),
        "rests_on": rests_on(experiment, engine, state), "spent": spent_of(state),
        "budget": goals.left_with_takes(experiment, engine, state),
        "warnings": warnings.unique([dict(w) for w in (*state.warnings, *engine_says(engine, experiment.names),
                                                       *warn)]),
        "numbers": dict(numbers or {})}
    return seal(copy.deepcopy(answer))


def engine_says(engine: Any, names: Iterable[str]) -> list[dict[str, Any]]:
    """What the engine has to say, as warnings: its own notes, and for each of some candidates what does not fit and
    whether it rests on a prior alone. `next` asks it of the listed candidates, `describe` of all the belief holds."""
    out = [warnings.make("engine_note", text=note) for note in engine.notes()]
    for name in names:
        key = goals.key_of(engine, name)
        fits = engine.misfit(key)
        if fits is not None and fits != "not checked":
            out.append(warnings.make("misfit", candidate=name, why=fits))
        if engine.support(key)["prior_only"]:
            out.append(warnings.make("prior_only", candidate=name))
    return out


def _stop(stop: Any, experiment: Experiment) -> dict[str, Any] | None:
    if stop is None:
        return None
    if isinstance(stop, goals.Verdict):
        return {"verdict": stop.verdict, "candidate": stop.candidate, "goal": goals.describe_goal(experiment),
                "sure": stop.sure, "line": stop.line, "looks": _looks(stop.looks), "claim": stop.claim,
                "grounds": stop.grounds, "checked": list(stop.checked), "not_checked": list(stop.not_checked)}
    return dict(stop)


def _looks(looks: goals.Looks | None) -> dict[str, Any] | None:
    return None if looks is None else {"nth": looks.nth, "planned": looks.planned}


def looks_of(stop: Mapping[str, Any]) -> goals.Looks | None:
    """The looks a stop's line was read with, to read the line or the verdict again as the policy did. None when the
    stop states none: then the line is that of a policy that cannot say."""
    said = stop.get("looks")
    return None if said is None else goals.Looks(said["nth"], said["planned"])


def decided(experiment: Experiment, engine: Any, state: LoopState) -> dict[str, Any] | None:
    """The answer when an `adopt` or `keep` line is in force: stop, with that decision. None when there is none. A
    policy asks for it first."""
    line = state.decision
    if line is None:
        return None
    keeps, over = line["did"] == "keep", against(line)
    theirs = (line.get("answer") or {}).get("stop") or {}  # what the answer of that time stopped with, when it did
    said = {} if over else theirs  # an answer says nothing for a decision that went against it; its line stays
    word = "best" if not keeps and experiment.base is None else line["did"]
    stop = {"verdict": word, "candidate": experiment.base if keeps else line["candidate"],
            "goal": goals.describe_goal(experiment), "sure": said.get("sure"),
            "line": theirs.get("line", goals.line_for(experiment)), "looks": theirs.get("looks"),
            "claim": said.get("claim", ""),
            "grounds": f"{line['by']} decided to {line['did']}{' against the answer' if over else ''}, decision "
                       f"{line['id']}; an overrule line opens the experiment again",
            "checked": said.get("checked", []), "not_checked": said.get("not_checked", [])}
    return next_answer(experiment, engine, state, action="stop", stop=stop,
                       numbers={"decision": line["id"], "against": over})


def against(line: Line) -> bool:
    """Whether an adopt or keep line went against the answer it acted on."""
    stop = (line.get("answer") or {}).get("stop") or {}
    if line["did"] == "adopt":
        return stop.get("verdict") not in ("adopt", "best") or stop.get("candidate") != line.get("candidate")
    return line["did"] == "keep" and stop.get("verdict") != "keep"


RANGE = 0.9  # the share of the belief that a range printed by `describe` holds
_Z = 1.6448536269514722


def candidate_entry(experiment: Experiment, engine: Any, state: LoopState, name: str) -> dict[str, Any]:
    """What `describe` says of a candidate, or of an arm the experiment does not list: its quality and cost with a
    range, its runs, how sure the belief is, and what does not fit."""
    found, key = experiment.candidate(name), goals.key_of(engine, name)
    mean, cov = engine.normal([key])
    q, sd = float(mean[0]), float(cov[0][0]) ** 0.5
    cost = None
    if goals.has_cost(engine, name):
        lo, hi = engine.c_interval([key], RANGE)
        cost = {"mean": float(engine.c([key])[0]), "lo": float(lo[0]), "hi": float(hi[0])}
    own = _own(state, name)
    return {"name": name, "parts": dict(found.parts) if found else {}, "base": name == experiment.base,
            "listed": found is not None, "quality": {"mean": q, "lo": q - _Z * sd, "hi": q + _Z * sd},
            "cost_usd": cost, "own_runs": len(own), "priced_runs": _priced(state, own),
            "sure": goals.sure(engine, experiment, name) if found is not None else None,
            "misfit": engine.misfit(key)}


def criteria_means(experiment: Experiment, state: LoopState) -> list[dict[str, Any]]:
    """Each candidate's mean of each criterion, on 0 to 1, over the runs on the search tasks that the belief uses. A run
    that failed or was replaced gives nothing. The listed candidates come in their order, then every other arm with
    such a run, by name."""
    held: dict[str, dict[str, list[float]]] = {}
    for item in state.used:
        run, counted = state.runs.get(item["run"]), state.counted.get(item["run"])
        if run is None or counted is None or not counted.used or run.task not in experiment.tasks:
            continue
        for criterion, value in item["criteria"].items():
            held.setdefault(criterion, {}).setdefault(run.arm, []).append(value)
    listed = set(experiment.names)
    out = []
    for criterion, by in sorted(held.items()):
        names = [n for n in experiment.names if n in by] + sorted(n for n in by if n not in listed)
        out.append({"criterion": criterion, "means": {n: math.fsum(by[n]) / len(by[n]) for n in names}})
    return out


def describe_answer(experiment: Experiment | None, engine: Any, state: Any, *,
                    candidates: Sequence[Mapping[str, Any]] = (), tasks: Sequence[Mapping[str, Any]] = (),
                    criteria: Sequence[Mapping[str, Any]] = (), lost_where: Sequence[Mapping[str, Any]] = (),
                    parts: Sequence[Mapping[str, Any]] = (), warn: Iterable[Mapping[str, Any]] = (),
                    numbers: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A sealed answer of `describe`. The describer gives what it found; the decisions, what the answer rests on, what
    was spent and the warnings are the same for every describer. A held back task never shows numbers.

    With no experiment, `state` is a `state.Overview`."""
    held = set(experiment.held_back) if experiment is not None else set()
    shown = [{**t, "held_back": t["task"] in held, **({"means": None} if t["task"] in held else {})} for t in tasks]
    lost = [w for w in lost_where if not (w.get("by") == "task" and w.get("where") in held)]
    gone = overruled(state.decisions)
    answer = {
        "schema": DESCRIBE_SCHEMA, "experiment": experiment.id if experiment is not None else None,
        "as_of": dict(state.as_of), "fit": fit_of(engine) if engine is not None else None,
        "goal": goals.describe_goal(experiment) if experiment is not None else None,
        "candidates": [dict(c) for c in candidates], "tasks": shown, "criteria": [dict(c) for c in criteria],
        "lost_where": lost, "parts": [dict(p) for p in parts],
        "decisions": [{"id": d["id"], "did": d["did"], "experiment": d.get("experiment"),
                       "candidate": d.get("candidate"), "by": d["by"], "at": d["at"],
                       "against": against(d), "overruled_by": gone.get(d["id"])} for d in state.decisions],
        "rests_on": rests_on(experiment, engine, state) if experiment is not None else rests_on_all(state),
        "spent": spent_of(state),
        "budget": goals.left_with_takes(experiment, engine, state) if experiment is not None else None,
        "warnings": warnings.unique([dict(w) for w in (*state.warnings, *warn)]), "numbers": dict(numbers or {})}
    return seal(copy.deepcopy(answer))


# Checking an answer.


def answer_problems(answer: Any) -> list[str]:
    """Why a value is not an answer that one of our commands printed."""
    if not isinstance(answer, Mapping):
        return ["answer: an object"]
    if answer.get("schema") not in (NEXT_SCHEMA, DESCRIBE_SCHEMA, "loopmath.pick/1"):
        return [f"answer: {answer.get('schema')!r} is not the schema of an answer"]
    try:
        if seal(answer)["id"] != answer.get("id"):
            return ["answer: its bytes do not match its id; give the answer as it was printed"]
    except ValueError as exc:
        return [f"answer: {exc}"]
    return []


def next_problems(answer: Any) -> list[str]:
    """What is wrong with an answer of `next`: its members, and what must go with its action."""
    out = answer_problems(answer)
    if out:
        return out
    if answer["schema"] != NEXT_SCHEMA:
        return [f"answer: {answer['schema']!r} is not an answer of next"]
    out = [f"{m}: missing" for m in NEXT_MEMBERS if m not in answer] + \
          [f"{m}: unknown member" for m in answer if m not in NEXT_MEMBERS]
    if out:
        return out
    if not isinstance(answer["runs"], list) or not all(isinstance(r, Mapping) for r in answer["runs"]):
        out.append("runs: a list of objects")
    out += [f"{m}: an object or null" for m in ("stop", "wait")
            if answer[m] is not None and not isinstance(answer[m], Mapping)]
    if not isinstance(answer["as_of"], Mapping) or any(not is_name(answer["as_of"].get(m), 1000) for m in STATE):
        out.append(f"as_of: an object with {', '.join(STATE)}")
    if out:
        return out
    action = answer["action"]
    if action not in ACTIONS:
        out.append(f"action: one of {', '.join(ACTIONS)}")
    if (action == "run") != bool(answer["runs"]):
        out.append("runs: an answer to run hands out at least one run, and no other answer does")
    if (action == "wait") != (answer["wait"] is not None):
        out.append("wait: only and always in an answer to wait")
    if (action == "stop") != (answer["stop"] is not None):
        out.append("stop: only and always in an answer to stop")
    for i, run in enumerate(answer["runs"]):
        if set(run) not in (set(RUN_MEMBERS), set(RUN_MEMBERS) - {"config"}):  # 0.5.1 handed out no config
            out.append(f"runs.{i}: the members are {', '.join(RUN_MEMBERS)}")
            continue
        if "config" in run and not isinstance(run["config"], Mapping):
            out.append(f"runs.{i}.config: an object")
        if run["purpose"] not in PURPOSES:
            out.append(f"runs.{i}.purpose: one of {', '.join(PURPOSES)}")
        out += [f"runs.{i}.{why}" for why in chosen_problems(run["chosen"])]
    stop = answer["stop"]
    if stop is not None:
        if set(stop) != set(STOP_MEMBERS):
            out.append(f"stop: the members are {', '.join(STOP_MEMBERS)}")
        else:
            out += _stop_problems(stop)
    if answer["wait"] is not None and set(answer["wait"]) != {"reason", "blocking"}:
        out.append("wait: reason and blocking")
    for member in ("value", "price_usd"):
        held = answer[member]
        if not isinstance(held, Mapping) or not {"usd", "why"} <= set(held):
            out.append(f"{member}: an object with usd and why")
        elif held["usd"] is None and not held["why"]:
            out.append(f"{member}.why: why there are no dollars")
        elif held["usd"] is not None and not is_number(held["usd"]):
            out.append(f"{member}.usd: a number or null")
    return out + _rests_problems(answer["rests_on"])


def _stop_problems(stop: Mapping[str, Any]) -> list[str]:
    out = []
    if stop["verdict"] not in goals.VERDICTS:
        out.append(f"stop.verdict: one of {', '.join(goals.VERDICTS)}")
    if stop["candidate"] is not None and not is_name(stop["candidate"]):
        out.append("stop.candidate: a name or null")
    if stop["sure"] is not None and not is_number(stop["sure"]):
        out.append("stop.sure: a number or null")
    if not is_number(stop["line"]):
        out.append("stop.line: a number")
    looks = stop["looks"]
    if looks is not None and not (isinstance(looks, Mapping) and set(looks) == {"nth", "planned"}
                                  and _is_count(looks["nth"]) and (looks["planned"] is None or (
                                      _is_count(looks["planned"]) and looks["nth"] <= looks["planned"]))):
        out.append("stop.looks: null, or an object with nth, a whole number from 1, and planned, null or a whole "
                   "number that is not less")
    out += [f"stop.{m}: text" for m in ("goal", "claim", "grounds") if not isinstance(stop[m], str)]
    return out + [f"stop.{m}: a list of texts" for m in ("checked", "not_checked")
                  if not isinstance(stop[m], list) or not all(isinstance(text, str) for text in stop[m])]


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _rests_problems(rests: Any) -> list[str]:
    if not isinstance(rests, Mapping) or not isinstance(rests.get("candidates"), Mapping):
        return ["rests_on: an object with candidates"]
    out = [f"rests_on.{name}: the members are {', '.join(RESTS_MEMBERS)}" for name, held in rests["candidates"].items()
           if not isinstance(held, Mapping) or set(held) != set(RESTS_MEMBERS)]
    return out + [f"rests_on.{word}: a count" for word in RESTS_COUNTS if not isinstance(rests.get(word), int)]


def describe_problems(report: Any) -> list[str]:
    """What is wrong with an answer of `describe`."""
    out = answer_problems(report)
    if out:
        return out
    if report["schema"] != DESCRIBE_SCHEMA:
        return [f"answer: {report['schema']!r} is not an answer of describe"]
    out = [f"{m}: missing" for m in DESCRIBE_MEMBERS if m not in report] + \
          [f"{m}: unknown member" for m in report if m not in DESCRIBE_MEMBERS]
    return out or _rests_problems(report["rests_on"])


# Acting on an answer.


def act_line(did: str, answer: Mapping[str, Any] | None, *, by: str, at: str, now: Mapping[str, Any],
             experiment: str | None = None, candidate: str | None = None, target: str | None = None,
             why: str | None = None) -> Line:
    """The decision line of an act. `now` is the `as_of` of the moment the line is written. Raises ValueError for an act
    that cannot be."""
    line: Line = {"schema": LOG_SCHEMA, "kind": "decision", "did": did, "by": by, "at": at,
                  "experiment": experiment if experiment is not None else (answer or {}).get("experiment")}
    if candidate is None and did == "adopt":
        candidate = ((answer or {}).get("stop") or {}).get("candidate")
    if candidate is not None:
        line["candidate"] = candidate
    if target is not None:
        line["target"] = target
    if why is not None:
        line["why"] = why
    if answer is not None:
        line["answer"] = copy.deepcopy(dict(answer))
    line["as_of"] = plain_as_of(now)
    return _done(line)


def take_line(answer: Mapping[str, Any], *, by: str, at: str, now: Mapping[str, Any], writer: str) -> Line:
    """The `take` line of an answer to run. The runs it hands out have ids of their own, made from the line's id, so two
    machines that take the same key make two runs and not one run with two contents."""
    line: Line = {"schema": LOG_SCHEMA, "kind": "decision", "did": "take", "by": by, "at": at,
                  "experiment": answer["experiment"], "answer": copy.deepcopy(dict(answer)),
                  "as_of": plain_as_of(now)}
    ident = new_id("d_", {**line, "writer": writer})
    runs = []
    for run in answer["runs"]:
        held = copy.deepcopy(dict(run))
        tries = 1 if run.get("replaces") is None else 2  # any two tries of a key name another run they replace
        held["id"] = handout_id(answer["experiment"], (run["arm"], run["task_id"], run["pair"]), tries,
                                f"{ident}/{run.get('replaces')}")
        runs.append(held)
    return _done({**line, "id": ident, "runs": runs})


def _done(line: Line) -> Line:
    out = {"schema": line["schema"], "kind": line["kind"], "id": line.get("id") or new_id("d_", line),
           **{k: v for k, v in line.items() if k not in ("schema", "kind", "id")}}
    problems = check_line(out)
    if problems:
        raise ValueError("; ".join(problems))
    return out
