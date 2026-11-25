"""What the thin tier checks in one scenario (plans/02-thin-path.md section 6.3): the checks after every step and
the checks at the end. The rates over seeds are in `run.py`.

Every check returns plain sentences, one for each thing that does not hold. An empty list means it holds.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable

from .customer import Customer, failed, has_reading
from .frame import ADOPT_AT_LEAST, ADOPT_AT_MOST, COST_GOALS, Frame
from .seam import (DECIDED, KNOWN_EXITS, WON, Seam, Step, candidate, core, counted, decision_shown, rests_on,
                   shape_problems, spent_on_runs, verdict_in_text)

Named = list[tuple[str, str]]  # (the check's name, what does not hold)
__all__ = ["ADOPT_AT_LEAST", "ADOPT_AT_MOST", "Named"]


def _named(name: str, problems: Iterable[str]) -> Named:
    return [(name, text) for text in problems]


# After every answer of `next`, before the customer acts on it

def after_answer(c: Customer, step: Step, injected: int = 0, strays: int = 0) -> Named:
    """Checks 1, 2, 3, 5, 6, 7 and 8 on one answer. A fault added `strays` rows; `injected` of them are runs of
    listed candidates."""
    answer = step.data
    shape = shape_problems(answer)
    if step.code != 0:
        return _named("exit and schema", [f"`next` exited {step.code}: {step.said}"])
    if shape:
        return _named("exit and schema", shape)
    out = _named("text and JSON agree", agree(c, answer))
    out += _named("same snapshot, same bytes", same_bytes(c, step))
    out += _named("rebuilt store, same answer", rebuilt(c, step))
    out += _named("run ids", run_ids(c.frame, answer))
    out += _named("missing cost", missing_cost(c, answer, strays))
    out += _named("rests_on", rests(c, answer, injected))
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


def rebuilt(c: Customer, step: Step) -> list[str]:
    """Check 3. Delete the store, ask again: the same bytes."""
    c.seam.forget_store()
    return [] if c.ask(keep=False).out == step.out else ["after the store was deleted, `next` printed other bytes"]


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
    if answer["action"] == "wait" and not injected:
        unscored = sorted(e["row"]["id"] for e in c.entries() if e["recorded"] and not failed(e) and not has_reading(e))
        if sorted(answer["wait"]["blocking"]) != unscored:
            out.append(f"`next` waits for {sorted(answer['wait']['blocking'])}; the runs with no score are {unscored}")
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
        elif bool(line.get("against")) == followed:
            out.append(f"the customer did {how}, and `describe` says the decision went "
                       f"{'against' if followed else 'with'} its answer")
    return out


# At the end of a scenario

def at_end(c: Customer, final: Step) -> Named:
    """What must hold in one scenario whatever its seed: the checks of `frame.expects` that are not rates."""
    stop, expects, out = final.data["stop"], c.frame.expects, []
    if expects.get("never") and stop["verdict"] == expects["verdict"]:
        out.append(f"verdict {stop['verdict']} under a goal with cost in it and no dollars on any run")
    if expects.get("not_checked") and expects["not_checked"] not in json.dumps(stop["not_checked"]):
        out.append(f"`not_checked` does not name {expects['not_checked']}: {stop['not_checked']}")
    if stop["verdict"] in WON and stop["candidate"] not in c.frame.truth.arms:
        out.append(f"{stop['candidate']!r} got the verdict and is not listed")
    described = c.seam.cmd("describe", "--experiment", c.experiment, keep=False)
    if described.code != 0 and not described.unbuilt:
        out.append(f"`describe` exited {described.code}: {described.said}")
    shape = shape_problems(described.data, "describe") if described.code == 0 else []
    out += [f"`describe`: {text}" for text in shape]
    for name in c.frame.truth.arms if described.code == 0 and not shape else ():
        shown = candidate(described.data, name)["cost"]
        if not rests_on(final.data, name).get("priced_runs") and shown is not None:
            out.append(f"no run of {name} has dollars and `describe` shows a cost of {shown}")
    check = c.seam.cmd("record", "check", keep=False)
    if c.frame.scenario.fault in ("none", "kill_restart", "same_line_twice", "adapter_twice", "failed_run",
                                  "new_price_table", "acts_against") and check.code != 0 and not check.unbuilt:
        out.append(f"`record check` exited {check.code} on a log with no bad line: {check.said}")
    return _named("end of scenario", out)


def same_end(straight: Step, killed: Step) -> Named:
    """Check 9. The customer killed between two steps and started again ends in the same answer."""
    if core(straight.data) == core(killed.data):
        return []
    a, b = straight.data.get("stop") or {}, killed.data.get("stop") or {}
    return [("kill and restart", f"straight: {a.get('verdict')} {a.get('candidate')} sure {a.get('sure')}; "
             f"killed and started again: {b.get('verdict')} {b.get('candidate')} sure {b.get('sure')}")]


def one_line_each(seam: Seam) -> Named:
    """Assertion 3 of the integration test, for every scenario: no run has two lines."""
    ids = Counter(json.loads(line).get("id") for line in seam.lines("run"))
    return _named("one line for each run", [f"run {i} has {n} lines" for i, n in ids.items() if n > 1])
