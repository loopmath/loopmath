"""Was loopmath right: what the answer of each decision said, beside what later runs showed. It is worked out from the
log, and it is no verdict."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts import answers, goals
from ..contracts import state as st
from ..contracts.experiment import Experiment
from ..contracts.lines import Line
from ..contracts.state import LoopState, Run
from ..contracts.times import order
from ..contracts.values import is_number
from . import shown

HELD_BACK = "held back tasks"  # what a verdict that was read on held back tasks lists as checked


def was_right(experiment: Experiment, engine: Any, state: LoopState) -> list[dict[str, Any]]:
    """One entry for each decision line of an experiment, by time: `{decision, experiment, did, said, now, later, held,
    why}`. `said` holds the numbers of the answer that the line holds. `now` is today's chance of what that answer
    claimed, from the belief, or None with no engine. `later` is what the runs made after the line showed, and `held`
    whether the claim holds in their plain means. It is None when that cannot be said, and `why` says why."""
    held = shown.values(experiment, state)
    out = []
    for line in state.decisions:
        one = nothing(experiment.id, line)
        if line["did"] in ("adopt", "keep"):
            one.update(_verdict(experiment, engine, state, held, line))
        elif line["did"] == "take":
            one.update(_take(experiment, state, held, line))
        out.append(one)
    return out


def nothing(experiment: str | None, line: Line) -> dict[str, Any]:
    """The entry of a decision line with nothing to compare."""
    return {"decision": line["id"], "experiment": experiment, "did": line["did"], "said": None, "now": None,
            "later": None, "held": None, "why": f"a line to {line['did']} has no numbers to compare"}


def summary(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The entries of `was_right` in all: how many claims held; over the takes whose dollars are all known, what they
    were planned to cost and did cost; over the runs with a predicted quality and a score, both means."""
    claims = [e["held"] for e in entries if e["did"] in ("adopt", "keep")]
    takes = [(e["said"], e["later"]) for e in entries if e["did"] == "take" and e["later"] is not None]
    priced = [(s["price_usd"], t["usd"]) for s, t in takes if s["price_usd"] is not None and t["usd"] is not None]
    both = [t for _, t in takes if t["compared"]]
    runs = sum(t["compared"] for t in both)
    return {
        "held": sum(h is True for h in claims), "did_not_hold": sum(h is False for h in claims),
        "not_known": sum(h is None for h in claims), "takes": len(priced),
        "planned_usd": math.fsum(p for p, _ in priced) if priced else None,
        "usd": math.fsum(u for _, u in priced) if priced else None, "runs": runs,
        "predicted": math.fsum(t["predicted"] * t["compared"] for t in both) / runs if runs else None,
        "quality": math.fsum(t["quality"] * t["compared"] for t in both) / runs if runs else None}


# A verdict, and the decision on it.


def _verdict(experiment: Experiment, engine: Any, state: LoopState, held: Mapping[str, float],
             line: Line) -> dict[str, Any]:
    """What the answer of an adopt or keep line claimed. It is the claim of the answer that is compared, also when the
    line went against it."""
    stop = line["answer"]["stop"]
    if stop is None:
        return {"why": f"the answer claimed nothing: it was to {line['answer']['action']}"}
    word, name, masked = stop["verdict"], stop["candidate"], HELD_BACK in stop["checked"]
    said = {"verdict": word, "candidate": name, "sure": None if masked else stop["sure"], "line": stop["line"],
            "held_back": masked, "against": answers.against(line)}
    if word != "keep" and (name is None or experiment.candidate(name) is None):
        return {"said": said, "why": "the answer named no candidate of the experiment"}
    later = _later(experiment, state, held, word, name, order(line["at"], line["id"])[:2])
    found = _held(word, [c["meets"] for c in later])
    return {"said": said, "now": _now(experiment, engine, word, name), "later": later, "held": found,
            "why": _why(word, later, found)}


def _now(experiment: Experiment, engine: Any, word: str, name: str) -> float | None:
    """Today's chance of what a verdict claimed, on the search tasks."""
    if engine is None:
        return None
    return goals.sure_none(engine, experiment) if word == "keep" else goals.sure(engine, experiment, name)


def _later(experiment: Experiment, state: LoopState, held: Mapping[str, float], word: str, name: str,
           after: tuple[Any, ...]) -> list[dict[str, Any]]:
    """The comparisons a claim is about, each on the search tasks where both candidates have a later run: every other
    candidate with the base when the base was kept, else the candidate with the base, and with no base the candidate
    with every other one. One with no such task is left out."""
    runs = [r for r in state.runs.values() if r.id in held and order(r.at, r.id)[:2] > after]
    quality = shown.cells(runs, held, lambda r: r.arm)
    cost = shown.cells(runs, {r.id: r.usd for r in runs}, lambda r: r.arm)
    base, others = experiment.base, [n for n in experiment.names if n != experiment.base]
    if word == "keep":
        pairs = [(n, base) for n in others if base is not None]
    elif base is not None:
        pairs = [(name, base)] if name != base else []
    else:
        pairs = [(name, n) for n in others if n != name]
    out = []
    for one, versus in pairs:
        tasks = [t for t in experiment.tasks if t in quality.get(one, {}) and t in quality.get(versus, {})]
        if tasks:
            out.append(_pair(experiment, state, runs, quality, cost, one, versus, tasks))
    return out


def _pair(experiment: Experiment, state: LoopState, runs: Sequence[Run], quality: shown.Cells, cost: shown.Cells,
          one: str, versus: str, tasks: Sequence[str]) -> dict[str, Any]:
    """Two candidates on some tasks, by the plain means of their runs. A cost is unknown unless each of the tasks has a
    run with dollars."""
    weight, on = shown.weights(experiment), set(tasks)
    mine = [r for r in runs if r.arm in (one, versus) and r.task in on]
    q = [shown.mean(quality[n], tasks, weight) for n in (one, versus)]
    c = [shown.mean(cost.get(n, {}), tasks, weight) for n in (one, versus)]
    return {"candidate": one, "versus": versus, "tasks": len(tasks), "runs": sum(r.arm == one for r in mine),
            "versus_runs": sum(r.arm == versus for r in mine),
            "not_asked_runs": sum(st.NOT_ASKED in state.counted[r.id].counts for r in mine),
            "quality": q[0], "versus_quality": q[1], "gain": q[0] - q[1], "cost_usd": c[0], "versus_cost_usd": c[1],
            "meets": _meets(experiment, q, c)}


def _meets(experiment: Experiment, quality: Sequence[float], cost: Sequence[float | None]) -> bool | None:
    """Whether the first of two meets the goal against the second, by one mean of each; with no base, whether it is the
    best of the two. None when the goal reads cost and a cost is unknown."""
    goal = experiment.goal
    if goal.reads_cost and None in cost:
        return None
    q, c = np.array(quality, float), np.array([math.nan if x is None else x for x in cost], float)
    if goal.base is None:
        return bool(goals.best_of(goal, q[None, :], c[None, :])[0] == 0)
    return bool(goals.meets(goal, q[0], c[0], q[1], c[1]))


def _held(word: str, met: Sequence[bool | None]) -> bool | None:
    """Whether a claim holds in its comparisons. A kept base: no other candidate meets the goal. Else: each one is met."""
    if word == "undecided" or not met:
        return None
    if any(m is (word == "keep") for m in met):
        return False
    return None if None in met else True


def _why(word: str, later: Sequence[Mapping[str, Any]], held: bool | None) -> str | None:
    if not later:
        return "no later run of both candidates on one task"
    if word == "undecided":
        return "the answer was undecided, so it claimed nothing"
    return "the goal reads cost, and some of the later runs have no dollars" if held is None else None


# A take.


def _take(experiment: Experiment, state: LoopState, held: Mapping[str, float], line: Line) -> dict[str, Any]:
    """What the runs of a take were planned to cost and what they cost, with judging, and the quality that was predicted
    for them beside the quality they showed. A run that is not made, or has no dollars, leaves the cost unknown. A take
    with a run on a held back task shows no numbers."""
    runs = line["runs"]
    if any(r["task_id"] in experiment.held_back for r in runs):
        return {"why": "some of its runs are on held back tasks, which show no numbers"}
    made = [r["id"] for r in runs if r["id"] in state.runs]
    spent = st.spent([state.documents[r] for r in made], experiment)
    unknown = spent.unknown + len(runs) - len(made)
    predicted = {r["id"]: _predicted(r) for r in runs}
    given = [p for p in predicted.values() if p is not None]
    pairs = [(predicted[r], held[r]) for r in made if predicted[r] is not None and r in held]
    same = len(line["answer"]["runs"]) == len(runs)
    return {"said": {"runs": len(runs), "price_usd": line["answer"]["price_usd"]["usd"] if same else None,
                     "predicted": math.fsum(given) / len(given) if given else None},
            "later": {"made": len(made), "scored": sum(r in held for r in made), "unknown_usd": unknown,
                      "usd": None if unknown else spent.usd, "compared": len(pairs),
                      "predicted": math.fsum(p for p, _ in pairs) / len(pairs) if pairs else None,
                      "quality": math.fsum(q for _, q in pairs) / len(pairs) if pairs else None},
            "why": None if made else "none of its runs is made yet"}


def _predicted(run: Mapping[str, Any]) -> float | None:
    """The quality that was predicted for a run when it was handed out, or None."""
    chosen = run.get("chosen")
    value = chosen.get("predicted") if isinstance(chosen, Mapping) else None
    return float(value) if is_number(value) else None
