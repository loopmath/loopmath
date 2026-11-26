"""What the kit checks in one scenario (plans/02-thin-path.md section 6.3, plans/03-widen.md section 6.4): the
checks after every step and the checks at the end. The rates over seeds are in `run.py`.

Every check returns plain sentences, one for each thing that does not hold. An empty list means it holds.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Iterable

from .customer import Customer, extra_run_ids, failed, has_reading
from .frame import ADOPT_AT_LEAST, ADOPT_AT_MOST, COST_GOALS, Frame
from .seam import (DECIDED, KNOWN_EXITS, WON, Seam, Step, Unwired, candidate, core, counted, decision_shown,
                   rests_on, shape_problems, shared_problems, spent_on_runs, verdict_in_text)

Named = list[tuple[str, str]]  # (the check's name, what does not hold)
# The faults that leave no bad line in the log: `record check` finds nothing after them.
CLEAN = ("none", "kill_restart", "same_line_twice", "adapter_twice", "failed_run", "new_price_table", "acts_against",
         "plugin_fails", "store_deleted")
POOLED, MERGED = "identical_parts", ("parts_merged", "parts_split_by_prior")  # the codes of the warnings
__all__ = ["ADOPT_AT_LEAST", "ADOPT_AT_MOST", "Named"]


def _named(name: str, problems: Iterable[str]) -> Named:
    return [(name, text) for text in problems]


# After every answer of `next`, before the customer acts on it

def after_answer(c: Customer, step: Step, injected: int = 0, strays: int = 0) -> Named:
    """Checks 1, 2, 3, 5, 6, 7 and 8 on one answer, and those that stage 3 added. A fault added `strays` rows;
    `injected` of them are runs of listed candidates."""
    answer = step.data
    shape = shape_problems(answer)
    if step.code != 0:
        return _named("exit and schema", [f"`next` exited {step.code}: {step.said}"])
    if shape:
        return _named("exit and schema", shape)
    out = _named("text and JSON agree", agree(c, answer))
    out += _named("verdict and evidence", evidence(c, answer))
    out += _named("same snapshot, same bytes", same_bytes(c, step))
    out += _named("rebuilt store, same answer", rebuilt(c, step))
    out += _named("run ids", run_ids(c.frame, answer))
    out += _named("missing cost", missing_cost(c, answer, strays) + price(c, answer, strays))
    out += _named("rests_on", rests(c, answer, injected))
    out += _named("a verdict rests on runs", on_runs(c, answer))
    return out


def evidence(c: Customer, answer: dict[str, Any]) -> list[str]:
    """Check 1, the part a reader cannot see: the verdict, its candidate and its grounds are what the shared
    rules say on the same evidence, and so is everything in the answer that every policy must fill in alike."""
    seen = c.seam.evidence(c.experiment)
    out = shared_problems(seen, answer)
    listed = [name for name in seen.design.keys if seen.design.keys[name] in seen.design.listed]
    if listed != c.names:
        out.append(f"the design lists {listed}; the experiment lists {c.names}")
    return out + announced(seen.design, c.names, answer, "next")


def announced(design: Any, names: list[str], answer: dict[str, Any], what: str) -> list[str]:
    """Added in stage 3. Candidates that are fitted as one, and parts that are fitted as one term or told apart
    by their priors alone, are always said: in a warning that names them."""
    said = [json.dumps(w) for w in answer.get("warnings") or [] if w.get("code") in (POOLED, *MERGED)]
    out = []
    for key in dict.fromkeys(design.keys.values()):
        shared = [name for name in names if design.keys.get(name) == key]
        if len(shared) > 1 and not any(all(name in text for name in shared) for text in said):
            out.append(f"{', '.join(shared)} are fitted as one candidate, and `{what}` has no warning that names them")
    for parts in merged_parts(design):
        if not any(all(part in text for part in parts) for text in said):
            out.append(f"the parts {', '.join(parts)} are fitted as one term, and `{what}` has no warning that names "
                       f"them")
    for warning in design.warnings:
        if warning.get("code") in (POOLED, *MERGED) and not any(
                w.get("code") == warning["code"] for w in answer.get("warnings") or []):
            out.append(f"the design warns of {warning['code']}, and `{what}` does not")
    return out


def merged_parts(design: Any) -> list[tuple[str, ...]]:
    """The parts that a design fits as one term, by their names. A design that says what its columns mark has a
    column for them whose one term holds several parts (`Design.terms`); a warning that names the parts is enough,
    whatever their values. Columns of two terms that are equal to each other are not parts that were merged: the
    design lists them in `merged`, and no warning is owed. A design made by hand, with no terms, names the parts
    in `merged`."""
    if design.terms:
        found = [tuple(sorted(terms[0])) for terms in design.terms if len(terms) == 1 and len(terms[0]) > 1]
    else:
        found = [tuple(str(part) for part in held.get("parts") or ()) for held in design.merged]
    return list(dict.fromkeys(found))


def on_runs(c: Customer, answer: dict[str, Any]) -> list[str]:
    """Added in stage 3. A prior alone never gives a verdict: the candidate a verdict names has runs of its own,
    and so has the base it is held against."""
    stop = answer["stop"] if answer["action"] == "stop" else None
    if stop is None or stop["verdict"] not in DECIDED or decision_shown(answer):
        return []
    held = [name for name in dict.fromkeys((stop.get("candidate"), c.frame.base)) if name in c.frame.truth.arms]
    out = []
    for name in held:
        rest = rests_on(answer, name)
        if rest.get("prior_only") or not (rest.get("own_runs") or rest.get("pooled_with")):
            out.append(f"verdict {stop['verdict']} {stop.get('candidate')}, and {name} has no run of its own")
    return out


def agree(c: Customer, answer: dict[str, Any]) -> list[str]:
    """Check 1. The text a person reads, the JSON and the grounds say the same."""
    if answer["action"] != "stop":
        return []
    stop, out = answer["stop"], []
    said = verdict_in_text(c.ask(keep=False, as_json=False).out)
    if said != stop["verdict"]:
        out.append(f"the text says {said}, the JSON says {stop['verdict']}")
    decided = stop["verdict"] in DECIDED
    reached = stop["sure"] is not None and stop["line"] is not None and stop["sure"] >= stop["line"]
    if decided and not reached:
        out.append(f"verdict {stop['verdict']} with sure {stop['sure']} under the line {stop['line']}")
    if decided and not stop["grounds"]:
        out.append(f"verdict {stop['verdict']} with no grounds")
    if stop["verdict"] in WON and stop["candidate"] not in c.frame.truth.arms:
        out.append(f"verdict {stop['verdict']} for {stop['candidate']!r}, which the experiment does not list")
    if stop["verdict"] == "keep" and c.frame.base is None:
        out.append("verdict keep in an experiment with no base")
    if stop["verdict"] == "adopt" and c.frame.base is None:
        out.append("verdict adopt in an experiment with no base; the word is best")
    if decided and c.frame.scenario.goal in COST_GOALS and "cost" in json.dumps(stop["not_checked"]):
        out.append(f"verdict {stop['verdict']} under a goal with cost in it, and cost was not checked")
    return out


def same_bytes(c: Customer, step: Step) -> list[str]:
    """Check 2. The same question on the same snapshot gives the same bytes."""
    return [] if c.ask(keep=False).out == step.out else ["`next` asked twice on one snapshot printed other bytes"]


def rebuilt(c: Customer, step: Step, *argv: str) -> list[str]:
    """Check 3. Delete the store, ask again: the same bytes. Three times over. Where the store is: the answer
    it cached is changed first, so a store that is not really thrown away shows. Then the answer is worked out
    with the kept answers passed by, so a store that was built again wrongly cannot hide behind an answer it
    kept. And on a copy of the log with nothing else beside it, so the answer can come from nowhere but the
    log. `argv` is the question, `next` of this experiment when none is given."""
    argv = argv or ("next", "--experiment", c.experiment)
    said, out = f"`{argv[0]}`", []
    if c.seam.can_forget():
        c.seam.poison(argv[0], c.experiment)
        c.seam.forget_store()
        if c.seam.cmd(*argv, keep=False).out != step.out:
            out.append(f"after the store was deleted, {said} printed other bytes")
        try:
            fresh = c.seam.uncached(argv[0], c.experiment)
        except Exception as why:  # the store that was built again cannot be read
            fresh = f"{type(why).__name__}: {why}"
        if fresh != step.data:
            out.append(f"after the store was deleted, {said} worked out with no kept answer is another answer")
    try:
        cold = c.seam.cold()
    except Unwired:
        return out
    try:
        if cold.cmd(*argv, keep=False).out != step.out:
            out.append(f"on a copy of the log with no store, {said} printed other bytes")
    finally:
        cold.drop()
    return out


def run_ids(frame: Frame, answer: dict[str, Any]) -> list[str]:
    """Check 5. A run id never contains a candidate's name, so a runner cannot be told what it runs by its id."""
    return [f"run id {run['id']} holds the candidate name {name}" for run in answer.get("runs") or []
            for name in frame.truth.arms if name in run["id"]]


def missing_cost(c: Customer, answer: dict[str, Any], strays: int) -> list[str]:
    """Check 6, the part every answer shows: a run with no dollars is counted as one with unknown dollars.
    `strays` is how many rows a fault added. The other part is in `at_end`: no cost is shown for a candidate
    whose runs have no dollars."""
    without = sum(v["no_dollars"] for v in c.tally().values())
    unknown = spent_on_runs(answer)[1]
    if unknown - without not in range(0, strays + 1):
        return [f"`spent` counts {unknown} runs with unknown dollars; the customer wrote {without}"]
    return []


def price(c: Customer, answer: dict[str, Any], strays: int) -> list[str]:
    """Check 6, for the price of the runs handed out. With a free fixture, any rows a fault adds must also
    state zero dollars before the kit expects a zero plan price. A candidate that names its model can have a
    plan price from the price table before its first run (plans/03-widen.md section 3.6)."""
    planned = (answer.get("price_usd") or {}).get("usd")
    if answer["action"] != "run" or planned is None:
        return []
    if c.frame.scenario.dollars == "free" and (not strays or _only_free_runs(c)):
        return [] if planned == 0 else [f"every run is free, and `next` plans {planned} dollars for the runs"]
    if planned <= 0:
        return [f"`next` hands out {len(answer['runs'])} runs and plans {planned} dollars for them"]
    by_model = any("model" in arm.parts for arm in c.frame.truth.arms.values())
    if not strays and not by_model and not any("cost" in e["row"] for e in c.entries() if e["recorded"]):
        return [f"no run in the log states a cost, and `next` plans {planned} dollars for the runs it hands out"]
    return []


def _only_free_runs(c: Customer) -> bool:
    """Check the experiment's recorded costs, including rows written by a fault."""
    costs = {(row.get("cost") or {}).get("usd") for row in c.seam.app.log.read(kinds=["run"])
             if row.get("experiment") == c.experiment}
    return costs == {0.0}


def rests(c: Customer, answer: dict[str, Any], injected: int) -> list[str]:
    """Check 7. What the answer says it rests on equals what the customer did."""
    tally, out = c.tally(), []
    names = list(c.frame.truth.arms)
    own = {name: rests_on(answer, name).get("own_runs", 0) for name in names}
    made = {name: tally.get(name, {}).get("used", 0) + tally.get(name, {}).get("no_score", 0) for name in names}
    if sum(own.values()) - sum(made.values()) not in range(0, injected + 1) or any(own[n] < made[n] for n in names):
        out.append(f"`rests_on` own runs are {own}; the customer made {made} and a fault added at most {injected}")
    crashed = sum(v["failed"] for v in tally.values())
    if counted(answer, "failed") + counted(answer, "replaced") != crashed:
        out.append(f"`rests_on` counts {counted(answer, 'failed')} failed and {counted(answer, 'replaced')} replaced "
                   f"runs; {crashed} runs of the customer crashed")
    if counted(answer, "no score"):
        out.append(f"`rests_on` counts {counted(answer, 'no score')} runs that every judge left empty; there is none")
    priced = {name: rests_on(answer, name).get("priced_runs", 0) for name in names}
    if any(priced[name] > own[name] for name in names):
        out.append(f"`rests_on` has more priced runs than own runs: {priced} of {own}")
    paid = {name: tally.get(name, {}).get("priced", 0) for name in names}
    if sum(priced.values()) - sum(paid.values()) not in range(0, injected + 1) or any(priced[n] < paid[n] for n in names):
        out.append(f"`rests_on` priced runs are {priced}; of the scored runs the customer made, {paid} state a cost, "
                   f"and a fault added at most {injected}")
    if answer["action"] == "wait" and not injected:
        entries = c.entries()
        extras = extra_run_ids(entries)
        unscored = sorted(e["row"]["id"] for e in entries if e["recorded"] and not failed(e)
                          and not has_reading(e) and e["row"]["id"] not in extras)
        if sorted(answer["wait"]["blocking"]) != unscored:
            out.append(f"`next` waits for {sorted(answer['wait']['blocking'])}, but the unscored runs that fill "
                       f"a key are {unscored}")
    return out


# After every command

def exits(steps: list[Step]) -> Named:
    """Check 8. Every command exits with a documented code, and where it was asked for JSON it printed JSON."""
    out = [f"`{' '.join(step.argv[:2])}` exited {step.code}" for step in steps if step.code not in KNOWN_EXITS]
    out += [f"`{' '.join(step.argv[:2])}` printed no JSON" for step in steps if step.data is None]
    return _named("exit and schema", out)


def decisions_hold(seam: Seam, before: list[str]) -> Named:
    """Check 4. A decision line never changes: every line that was there is there, byte for byte."""
    now = set(seam.lines("decision"))
    return _named("decision lines", [f"a decision line changed or is gone: {line[:120]}" for line in before if line not in now])


def choice_shown(c: Customer, final: Step, act: Step, again: Step) -> list[str]:
    """After the customer acted: `next` and `describe` show what was chosen, and say whether it went against the
    answer. A choice the answer did not make borrows no number from the belief (plans/01-contracts.md section 3.4)."""
    told, shown, argv = final.data["stop"], again.data.get("stop") or {}, list(act.argv)
    did = argv[argv.index("--did") + 1]
    who = argv[argv.index("--candidate") + 1] if "--candidate" in argv else told["candidate"]
    word = "best" if did == "adopt" and c.frame.base is None else did
    followed = told["verdict"] == "keep" if did == "keep" else told["verdict"] in WON and told["candidate"] == who
    chose, out = f"adopt {who}" if did == "adopt" else "keep the base", []
    if shown.get("verdict") != word or (did == "adopt" and shown.get("candidate") != who):
        out.append(f"the customer chose to {chose}; `next` now says {shown.get('verdict')} {shown.get('candidate')}")
    how = "what the answer said" if followed else "not what the answer said"
    if bool((again.data.get("numbers") or {}).get("against")) == followed:
        out.append(f"the customer did {how}, and `next` says the decision went "
                   f"{'against' if followed else 'with'} its answer")
    if not followed and shown.get("sure") is not None:
        out.append(f"the answer said {told['verdict']} {told['candidate']}; the customer chose to {chose}, and "
                   f"`next` shows that choice with a `sure` of {shown['sure']}, which is no number of this choice")
    described = c.seam.cmd("describe", "--experiment", c.experiment, keep=False)
    if described.code == 0 and isinstance(described.data, dict):
        line = next((d for d in described.data.get("decisions") or [] if d.get("id") == decision_shown(again.data)), None)
        if line is None:
            out.append("`describe` does not list the decision")
            return out
        if bool(line.get("against")) == followed:
            out.append(f"the customer did {how}, and `describe` says the decision went "
                       f"{'against' if followed else 'with'} its answer")
        wrote = next((json.loads(text) for text in c.seam.lines("decision")
                      if json.loads(text).get("id") == line.get("id")), {})
        for member in ("did", "candidate", "by"):
            if line.get(member) != wrote.get(member):
                out.append(f"the decision line has `{member}` {wrote.get(member)!r}; `describe` shows "
                           f"{line.get(member)!r}")
        if wrote.get("did") != did or (did == "adopt" and wrote.get("candidate") != who):
            out.append(f"the customer chose to {chose}; the decision line says {wrote.get('did')} "
                       f"{wrote.get('candidate')}")
    return out


# At the end of a scenario

def at_end(c: Customer, final: Step) -> Named:
    """What must hold in one scenario whatever its seed: the checks of `frame.expects` that are not rates."""
    stop, expects, out = final.data["stop"], c.frame.expects, []
    if expects.get("never") and stop["verdict"] != "undecided":
        out.append(f"verdict {stop['verdict']} under a goal with cost in it and no dollars on any run; nothing "
                   f"can be decided there")
    if "at_least" in expects and stop["verdict"] in WON and stop["candidate"] != c.frame.winner:
        out.append(f"{stop['candidate']} got the verdict {stop['verdict']}; the truth puts {c.frame.winner} ahead "
                   f"of every other candidate by {expects['side']:.2f} or more")
    if expects.get("not_checked") and expects["not_checked"] not in json.dumps(stop["not_checked"]):
        out.append(f"`not_checked` does not name {expects['not_checked']}: {stop['not_checked']}")
    if stop["verdict"] in WON and stop["candidate"] not in c.frame.truth.arms:
        out.append(f"{stop['candidate']!r} got the verdict and is not listed")
    described = c.seam.cmd("describe", "--experiment", c.experiment, keep=False)
    if described.code != 0 and not described.unbuilt:
        out.append(f"`describe` exited {described.code}: {described.said}")
    shape = shape_problems(described.data, "describe") if described.code == 0 else []
    out += [f"`describe`: {text}" for text in shape]
    if described.code == 0 and not shape:  # checks 2 and 3, for what `describe` says
        argv = ("describe", "--experiment", c.experiment)
        if c.seam.cmd(*argv, keep=False).out != described.out:
            out.append("`describe` asked twice on one snapshot printed other bytes")
        out += rebuilt(c, described, *argv)
        design = c.seam.evidence(c.experiment).design
        out += announced(design, c.names, described.data, "describe") + parts_as_planted(c, design)
        out += held_back(c, final, described)
        out += pages(c, described)
    for name in c.frame.truth.arms if described.code == 0 and not shape else ():
        shown = candidate(described.data, name)["cost"]
        if not rests_on(final.data, name).get("priced_runs") and shown is not None:
            out.append(f"no run of {name} has dollars and `describe` shows a cost of {shown}")
    check = c.seam.cmd("record", "check", keep=False)
    if c.frame.scenario.fault in CLEAN and check.code != 0 and not check.unbuilt:
        out.append(f"`record check` exited {check.code} on a log with no bad line: {check.said}")
    return _named("end of scenario", out)


def pages(c: Customer, described: Step) -> list[str]:
    """Added at the merge of lane `ui`. A page shows and never decides. `ui belief`, `ui report` and `ui experiment`
    hold the answer of `describe` itself. `ui runs` holds each run once, every run that the customer recorded and the
    log shows, and no dollars for a run that stated none. A page command writes one file and nothing into the log."""
    out, before = [], sum(1 for _ in c.seam.written())
    for page in ("belief", "report", "experiment", "runs"):
        file = c.seam.scratch / "pages" / f"{page}.html"
        step = c.seam.cmd("ui", page, "--experiment", c.experiment, "--out", str(file), keep=False)
        if step.unbuilt:
            return out
        held = step.data.get("data") if isinstance(step.data, dict) else None
        if step.code != 0 or not isinstance(held, dict):
            out.append(f"`ui {page}` exited {step.code}: {step.said}")
        elif not file.is_file():
            out.append(f"`ui {page} --out` wrote no file")
        elif page == "runs":
            out += _runs_page(c, held)
        elif (held.get("describe") if page == "experiment" else held) != described.data:
            out.append(f"`ui {page}` holds another answer than `describe` gives on the same log")
    if sum(1 for _ in c.seam.written()) != before:
        out.append("a page command wrote into the log")
    return out


def _runs_page(c: Customer, held: dict[str, Any]) -> list[str]:
    shown = {json.loads(line).get("id") for line in c.seam.lines("run")}
    there = Counter(run.get("id") for run in held.get("runs") or [])
    out = [f"`ui runs` shows run {i} {n} times" for i, n in there.items() if n > 1]
    usd = {run.get("id"): run.get("usd") for run in held.get("runs") or []}
    for entry in c.entries():
        row = entry["row"]
        if not entry["recorded"] or row["id"] not in shown:
            continue
        if row["id"] not in there:
            out.append(f"`ui runs` does not show run {row['id']}, which the log shows")
        elif "cost" not in row and usd[row["id"]] is not None:
            out.append(f"run {row['id']} stated no cost and `ui runs` shows {usd[row['id']]} dollars for it")
    return out[:6]


def parts_as_planted(c: Customer, design: Any) -> list[str]:
    """Added in stage 3. Two candidates with the very same parts are one thing and are fitted as one. Two parts
    that always change together cannot be told apart by the runs: they are fitted as one term, or the design says
    that their priors tell them apart."""
    out = []
    twins = [name for name in c.frame.twins if name in design.keys]
    if len(twins) > 1 and len({design.keys[name] for name in twins}) > 1:
        out.append(f"{' and '.join(twins)} have the very same parts and are fitted apart")
    if c.frame.scenario.candidates == "overlapping_parts" and not design.merged and not any(
            w.get("code") == MERGED[1] for w in design.warnings):
        out.append("the prompt and the retrieval always change together, and the design neither fits them as one "
                   "term nor says that their priors tell them apart")
    return out


def held_back(c: Customer, final: Step, described: Step) -> list[str]:
    """Added in stage 3. A held back task never shows per task: no means, no place in `lost_where`, no number in
    the text. And a candidate is named the one to use only after it ran on the held back tasks."""
    held = set(c.frame.plan.held_back)
    if not held:
        return []
    out = []
    for task in described.data.get("tasks") or []:
        if task.get("task") in held and (task.get("means") is not None or not task.get("held_back")):
            out.append(f"`describe` shows the held back task {task['task']} with {json.dumps(task)[:120]}")
    out += [f"`lost_where` of `describe` names the held back task {where['where']}"
            for where in described.data.get("lost_where") or [] if where.get("where") in held]
    text = c.seam.cmd("describe", "--experiment", c.experiment, keep=False, as_json=False).out
    for line in text.splitlines():
        name, _, said = line.partition(":")
        if name.split()[-1:] and name.split()[-1] in held and any(ch.isdigit() for ch in said):
            out.append(f"the text of `describe` shows numbers for a held back task: {line.strip()[:120]}")
    stop = final.data["stop"]
    if stop["verdict"] in WON and not decision_shown(final.data) and "held back" not in json.dumps(
            [stop.get("claim"), stop.get("checked")]):
        out.append(f"verdict {stop['verdict']} {stop['candidate']} in an experiment that holds tasks back, and the "
                   f"verdict was not read on them: it claims {stop.get('claim')!r}")
    return out


HANDED_OUT = re.compile(r"\b(?:run|d)_[0-9a-f]{12}\b")  # the id of a run that a take handed out, or of a take


def _without_ids(answer: dict[str, Any]) -> Any:
    """An answer without what is new in every play whose runs are taken: the ids of the takes and of their runs."""
    return json.loads(HANDED_OUT.sub("id", json.dumps(core(answer), sort_keys=True)))


def same_end(straight: Step, killed: Step, taken: bool = False) -> Named:
    """Check 9. The customer killed between two steps and started again ends in the same answer.

    With `taken` the runs were handed out by `next --take`. A take has the time in its id, and its runs have their
    ids from it, so the two plays are two logs with other ids. There the two ends are held together without the ids.
    All else is the same to the last digit, `sure` too: what an engine believes does not hang on the name of a run."""
    if core(straight.data) == core(killed.data):
        return []
    if taken and _without_ids(straight.data) == _without_ids(killed.data):
        return []
    a, b = straight.data.get("stop") or {}, killed.data.get("stop") or {}
    return [("kill and restart", f"straight: {a.get('verdict')} {a.get('candidate')} sure {a.get('sure')}; "
             f"killed and started again: {b.get('verdict')} {b.get('candidate')} sure {b.get('sure')}")]


def one_line_each(c: Customer) -> Named:
    """Assertion 3 of the integration test, for every scenario, on what is written down in the log's files and
    not on what the log shows of them: every row the customer recorded is there once, with every member it was
    sent with."""
    there: dict[str, list[dict[str, Any]]] = {}
    for _, line in c.seam.written():
        if "id" in line:
            there.setdefault(line["id"], []).append(line)
    out = []
    for entry in c.entries():
        row = entry["row"]
        found = there.get(row["id"], [])
        if entry["recorded"] and len(found) != 1:
            out.append(f"run {row['id']} was recorded once and is written down {len(found)} times in the log's files")
        elif entry["recorded"]:
            lost = sorted(k for k, v in row.items() if found[0].get(k) != v)
            if lost:
                out.append(f"run {row['id']} was sent with {lost}, and the line in the log's file has other values "
                           f"or none")
        sent = [*(entry["now"] if entry["scored"] else []), *(entry["later"] if entry["delivered"] else [])]
        for score in sent:  # a score line carries its own uncertainty from day one (D11): `sd` is a member too
            found = there.get(score["id"], [])
            lost = sorted(k for k, v in score.items() if not found or found[0].get(k) != v)
            if len(found) != 1:
                out.append(f"score line {score['id']} was sent once and is written down {len(found)} times")
            elif lost:
                out.append(f"score line {score['id']} was sent with {lost}, and the line in the log's file has "
                           f"other values or none")
    shown = Counter(json.loads(line).get("id") for line in c.seam.lines("run"))
    out += [f"the log shows run {i} {n} times" for i, n in shown.items() if n > 1]
    return _named("one line for each run", out)


def taken(c: Customer, final: Step | None, added: int = 0) -> Named:
    """Added in stage 3, for two runners that take runs at one time in one log folder: no key is handed to two
    runners. No try of a key is in two takes, no id of a run is handed out twice, and so no run was made on a key
    that had its run already. A fault added `added` runs of listed candidates, which may be such runs."""
    if c.frame.scenario.machines != "two_take":
        return []
    takes = [line for line in map(json.loads, c.seam.lines("decision")) if line.get("did") == "take"]
    held: dict[tuple[Any, ...], list[str]] = {}
    for line in takes:
        for run in line["runs"]:
            held.setdefault((run["arm"], run["task_id"], run.get("pair"), run.get("replaces")), []).append(line["by"])
    out = [f"{key[0]} on {key[1]} (pair {key[2]}, in place of {key[3]}) was handed out {len(by)} times: to "
           f"{', '.join(by)}" for key, by in held.items() if len(by) > 1]
    ids = Counter(run["id"] for line in takes for run in line["runs"])
    out += [f"the run id {ident} was handed out {n} times" for ident, n in ids.items() if n > 1]
    if not takes and any(entry["recorded"] for entry in c.entries()):
        out.append("runs were made, and the log has no take")
    asked = {run["id"] for line in takes for run in line["runs"]}
    out += [f"run {entry['row']['id']} was made and no take handed it out" for entry in c.entries()
            if entry["row"]["id"] not in asked]
    extra = counted(final.data, "extra") if final is not None else 0
    if extra > added:
        out.append(f"`rests_on` counts {extra} runs on a key that had its run already; a fault added at most {added}")
    return _named("no key to two runners", out)


def joined(c: Customer, final: Step | None, added: int = 0) -> Named:
    """Added in stage 3, for two machines with a log of their own each, which took the same keys, and whose logs
    are read together afterwards (plans/01-contracts.md section 3.4): the take with the earlier time holds a key,
    and the other machine's run of it is kept, used, and counted as `extra`. A fault added `added` runs of listed
    candidates, which may be such runs too."""
    if c.frame.scenario.machines != "two_logs":
        return []
    name = "two logs joined"
    if not c.team.get("logs_joined"):
        return _named(name, ["no runs were handed out, so the two machines took none and their logs were not joined"])
    takes = sorted((line for line in map(json.loads, c.seam.lines("decision")) if line.get("did") == "take"),
                   key=lambda line: (line["at"], line["id"]))
    if len(takes) != 2:
        return _named(name, [f"each of the two machines took runs once, and the joined log shows {len(takes)} takes"])

    def key(run: dict[str, Any]) -> tuple[Any, ...]:
        return run["arm"], run["task_id"], run.get("pair"), run.get("replaces")

    held = {key(run): run["id"] for run in takes[0]["runs"]}
    twice = [(held[key(run)], run["id"]) for run in takes[1]["runs"] if key(run) in held]
    out = [] if twice else ["the two machines asked on the same lines, and no key is in both of their takes"]
    counts, both = c.seam.evidence(c.experiment).state.counted, 0
    for first, later in twice:
        one, other = counts.get(first), counts.get(later)
        if one is None or other is None:
            out.append(f"the joined log does not show run {first if one is None else later}, which a machine took")
        elif one.used and other.used:
            both += 1
            if "extra" not in other.counts:
                out.append(f"run {later} is the later take's run of a key, and it counts as {', '.join(other.counts)}")
            if "extra" in one.counts:
                out.append(f"run {first} is the earlier take's run of its key, and it counts as extra")
    extra = counted(final.data, "extra") if final is not None else 0
    if final is not None and extra - both not in range(0, added + 1):
        out.append(f"`rests_on` counts {extra} runs on a key that had its run already; the two machines made {both} "
                   f"such runs, and a fault added at most {added}")
    told = [w.get("code") for w in (final.data.get("warnings") or [])] if final is not None else []
    if final is not None and twice and "key_taken_twice" not in told:
        out.append(f"two takes hold the same keys, and `next` has no warning about it: {sorted(set(told))}")
    return _named(name, out)


def receipts(c: Customer) -> Named:
    """What the reports of `record add` and `score add` told the customer about its good lines. Read once."""
    told, c.receipts[:] = list(c.receipts), []
    return _named("receipts", told)
