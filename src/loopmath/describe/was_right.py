"""Was loopmath right: what the answer of each decision said, beside what later runs showed. It is worked out from the
log, and it is no verdict."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from ..contracts import answers, goals
from ..contracts import state as st
from ..contracts.experiment import Experiment
from ..contracts.lines import Line
from ..contracts.state import LoopState, Run, RunRow
from ..contracts.times import order
from ..contracts.values import is_number, same_json
from . import shown

HELD_BACK = "held back tasks"  # what a verdict that was read on held back tasks lists as checked
NO_DOLLARS = "the goal reads cost, and some of the later runs have no dollars"


def was_right(experiment: Experiment, engine: Any, state: LoopState) -> list[dict[str, Any]]:
    """One entry for each decision line of an experiment, by time: `{decision, experiment, did, said, now, later, held,
    why}`. `said` holds the numbers of the answer that the line holds. `now` is today's chance of what that answer
    claimed, from the belief, or None with no engine. `later` is what the runs made after the line showed, and `held` whether the claim holds in
    their plain means. It is None when that cannot be said, and `why` says why."""
    held = shown.rows(experiment, state)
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


def _verdict(experiment: Experiment, engine: Any, state: LoopState, held: Mapping[str, RunRow],
             line: Line) -> dict[str, Any]:
    """What the answer of an adopt or keep line claimed. It is the claim of the answer that is compared, also when the
    line went against it, and it is about the candidates of that answer."""
    stop, saved = line["answer"]["stop"], line["answer"]["rests_on"]["candidates"]
    if stop is None:
        return {"why": f"the answer claimed nothing: it was to {line['answer']['action']}"}
    word, name, masked, base = stop["verdict"], stop["candidate"], HELD_BACK in stop["checked"], experiment.base
    said = {"verdict": word, "candidate": name, "sure": None if masked else stop["sure"], "line": stop["line"],
            "held_back": masked, "against": answers.against(line)}
    if word != "keep" and (name not in saved or experiment.candidate(name) is None):
        return {"said": said, "why": "the answer named no candidate of the experiment"}
    groups = _groups(experiment, saved, name)
    runs = _later(state, held, groups, line)
    one, names = groups.get(name), list(dict.fromkeys(groups.values()))
    if word == "keep":
        pairs = [(n, base) for n in names if n != base]
    else:
        pairs = [(one, n) for n in (names if base is None else [base]) if n != one]
    found = [_pair(experiment, state, runs, *pair) for pair in pairs]
    later = [c for c in found if c is not None]
    if state.rows is None:
        says = None, shown.NOT_SCORED
    elif word == "undecided":
        says = None, "the answer was undecided, so it claimed nothing"
    elif masked:
        says = None, "it was read on held back tasks, and the later runs here are on the search tasks"
    elif word != "keep" and _is_best(experiment, runs, [one], one) is False:
        says = False, None  # by itself it is over the cap, or has no accepted run, whatever the others are
    elif base is None:
        says = _best(experiment, runs, names, one)
    elif not later:
        says = None, "no later run of both candidates on one task"
    else:
        says = _met(word, pairs, found)
    return {"said": said, "now": _now(experiment, engine, word, name, saved), "later": later, "held": says[0],
            "why": says[1]}


def _groups(experiment: Experiment, saved: Mapping[str, Any], claimed: str | None) -> dict[str, str]:
    """The candidates of a stored answer in the order of the experiment, each with the name that stands for those that are
    one with it: the base, the claimed one, or else the first of them. They are one by the answer's own pooling map, or
    when it has none by their parts."""
    names = [n for n in experiment.names if n in saved] + sorted(set(saved) - set(experiment.names))
    whole = all(isinstance(has.get("pooled_with"), list) for has in saved.values())
    parts = {c.name: c.parts for c in experiment.candidates}

    def one(a: str, b: str) -> bool:
        if whole:
            return a in saved[b]["pooled_with"] or b in saved[a]["pooled_with"]
        return bool(parts.get(a)) and same_json(parts[a], parts.get(b))

    out: dict[str, str] = {}
    for name in names:
        out[name] = next((first for n, first in out.items() if one(name, n)), name)
    stands = {out[n]: n for n in (claimed, experiment.base) if n in out}
    return {name: stands.get(first, first) for name, first in out.items()}


def _later(state: LoopState, held: Mapping[str, RunRow], groups: Mapping[str, str],
           line: Line) -> dict[str, list[RunRow]]:
    """The scored runs made after a line, by the name that stands for their candidate. A run under a name that the answer
    does not have is a candidate's own when its key is that of a run of the candidate: the design holds the two as one."""
    by_key, out = dict[str, str](), dict[str, list[RunRow]]()
    for row in held.values():
        if state.runs[row.run].arm in groups:
            by_key.setdefault(row.key, groups[state.runs[row.run].arm])
    for row in held.values():
        run = state.runs[row.run]
        stands = groups.get(run.arm, by_key.get(row.key))
        if stands is not None and _after(run, line):
            out.setdefault(stands, []).append(row)
    return out


def _after(run: Run, line: Line) -> bool:
    """Whether a run was made after a line. One with no time was not."""
    return order(run.at, run.id)[:2] > order(line["at"], line["id"])[:2]


def _now(experiment: Experiment, engine: Any, word: str, name: str | None, saved: Mapping[str, Any]) -> float | None:
    """Today's chance of what a verdict claimed of the candidates of its answer, on the search tasks. None with no
    engine."""
    if engine is None:
        return None
    then = replace(experiment, candidates=tuple(c for c in experiment.candidates if c.name in saved))
    return goals.sure_none(engine, then) if word == "keep" else goals.sure(engine, then, name)


def _means(experiment: Experiment, runs: Mapping[str, Sequence[RunRow]],
           names: Sequence[str]) -> tuple[list[str], list[float | None], list[float | None]]:
    """The search tasks on which each of some candidates has runs, and the mean quality and cost of each on those. A mean
    with an unknown value in it is unknown."""
    weight, quality, cost = shown.weights(experiment), shown.cells(runs, "quality"), shown.cells(runs, "usd")
    tasks = [t for t in experiment.tasks if all(t in quality.get(n, {}) for n in names)]
    return (tasks, [shown.mean(quality.get(n, {}), tasks, weight) for n in names],
            [shown.mean(cost.get(n, {}), tasks, weight) for n in names])


def _pair(experiment: Experiment, state: LoopState, runs: Mapping[str, Sequence[RunRow]], one: str,
          versus: str) -> dict[str, Any] | None:
    """Two candidates on the search tasks that both ran, by the plain means of their runs, and with a base whether the
    first meets the goal. None when there is no such task."""
    tasks, q, c = _means(experiment, runs, [one, versus])
    if not tasks:
        return None
    mine = [[r for r in runs[n] if r.task in tasks] for n in (one, versus)]
    goal, met = experiment.goal, None
    if goal.base is not None and not (goal.reads_cost and None in c):
        met = bool(goals.meets(goal, q[0], c[0], q[1], c[1]))
    return {"candidate": one, "versus": versus, "on": "search tasks", "tasks": len(tasks), "runs": len(mine[0]),
            "versus_runs": len(mine[1]),
            "not_asked_runs": sum(st.NOT_ASKED in state.counted[r.run].counts for some in mine for r in some),
            "quality": q[0], "versus_quality": q[1], "gain": q[0] - q[1], "cost_usd": c[0], "versus_cost_usd": c[1],
            "meets": met}


def _met(word: str, pairs: Sequence[tuple[str, str]],
         found: Sequence[Mapping[str, Any] | None]) -> tuple[bool | None, str | None]:
    """Whether a claim against a base holds, and why that cannot be said. A kept base: no other candidate meets the goal.
    Else: the candidate does. One with no comparison leaves a kept base unknown, unless another disproves it."""
    met = [c["meets"] for c in found if c is not None]
    if any(m is (word == "keep") for m in met):
        return False, None
    alone = [pair[0] for pair, c in zip(pairs, found) if c is None]
    if alone:
        return None, f"no later run of {', '.join(alone)} on a task with the base"
    return (None, NO_DOLLARS) if None in met else (True, None)


def _best(experiment: Experiment, runs: Mapping[str, Sequence[RunRow]], names: Sequence[str],
          one: str) -> tuple[bool | None, str | None]:
    """Whether a candidate is the best of all those of a claim, and why that cannot be said. Runs on different tasks say
    nothing of it."""
    if not _means(experiment, runs, names)[0]:
        return None, "no later run of every candidate on one task"
    best = _is_best(experiment, runs, names, one)
    return best, None if best is not None else NO_DOLLARS


def _is_best(experiment: Experiment, runs: Mapping[str, Sequence[RunRow]], names: Sequence[str],
             one: str) -> bool | None:
    """Whether one of some candidates is the best of them by the goal's rule, applied once, on the tasks that all of them
    ran. None when there is no such task, or when an unknown cost decides it."""
    tasks, q, c = _means(experiment, runs, names)
    if not tasks:
        return None
    at = int(goals.best_of(experiment.goal, np.array([q], float), np.array([c], float))[0])
    return None if at < 0 and None in c else at >= 0 and names[at] == one


# A take.


def _take(experiment: Experiment, state: LoopState, held: Mapping[str, RunRow], line: Line) -> dict[str, Any]:
    """What the runs of a take were planned to cost and what they cost, with judging, and the quality that the answer
    predicted for them beside the quality they showed. A run is made when its row is of the candidate, the task and the
    block that were taken, and is later than the take. One that is not made, or has no dollars, leaves the cost unknown.
    A take with a run on a held back task shows no numbers."""
    runs = {r["id"]: _key(r) for r in line["runs"]}
    if any(task in experiment.held_back for _, task, _ in runs.values()):
        return {"why": "some of its runs are on held back tasks, which show no numbers"}
    said = {_key(r): _predicted(r) for r in line["answer"]["runs"]}
    made = [r for r, key in runs.items()
            if r in state.runs and state.runs[r].key == key and _after(state.runs[r], line)]
    spent = st.spent([state.documents[r] for r in made], experiment)
    unknown = spent.unknown + len(runs) - len(made)
    predicted = {r: said.get(key) for r, key in runs.items()}
    given = [p for p in predicted.values() if p is not None]
    pairs = [(predicted[r], held[r].quality) for r in made if predicted[r] is not None and r in held]
    same = sorted(said) == sorted(runs.values())
    return {"said": {"runs": len(runs), "price_usd": line["answer"]["price_usd"]["usd"] if same else None,
                     "predicted": math.fsum(given) / len(given) if given else None},
            "later": {"made": len(made), "scored": sum(r in held for r in made), "unknown_usd": unknown,
                      "usd": None if unknown else spent.usd, "compared": len(pairs),
                      "predicted": math.fsum(p for p, _ in pairs) / len(pairs) if pairs else None,
                      "quality": math.fsum(q for _, q in pairs) / len(pairs) if pairs else None},
            "why": "none of its runs is made yet" if not made else shown.NOT_SCORED if state.rows is None else None}


def _key(run: Mapping[str, Any]) -> tuple[str, str, str]:
    """The candidate, the task and the block of a run that was handed out."""
    return run["arm"], run["task_id"], run["pair"]


def _predicted(run: Mapping[str, Any]) -> float | None:
    """The quality that was predicted for a run when it was handed out, or None."""
    chosen = run.get("chosen")
    value = chosen.get("predicted") if isinstance(chosen, Mapping) else None
    return float(value) if is_number(value) else None
