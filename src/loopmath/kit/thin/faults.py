"""The faults of the thin tier: what a customer's loop gets wrong, and what must hold when it does
(plans/02-thin-path.md section 6.3).

A fault is injected once, after the first lap that recorded runs. `inject` does the wrong thing through the same
doors a customer has: the public commands, or a file of its own in the log folder. `expect` then says what must
be true. It returns a list of plain sentences, one for each thing that is not.

`kill_restart`, `failed_run` and `acts_against` are not here: the first is how the scenario is played, the second
is planted in the world, and the third is what the customer does with the last answer (see `run.py`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from loopmath.contracts.builders import at_minute

from .customer import Customer, failed
from .seam import Step, core, counted, line_reports, not_asked


@dataclass
class Injected:
    """What a fault did: the commands it ran, the ids it made up, and the answer of `next` just before it."""

    steps: list[Step]
    ids: list[str]
    before: Step
    after: Step | None = None


@dataclass(frozen=True)
class Fault:
    inject: Callable[[Customer], Injected]
    expect: Callable[[Customer, Injected, Step], list[str]]
    own_file: bool = False  # it writes a file of its own into the log, as another writer would
    adds: int = 0  # the runs of listed candidates it puts in the log that nobody asked for
    strangers: int = 0  # the runs of candidates the experiment does not list that it puts in the log


def _first(c: Customer) -> dict[str, Any]:
    """The first run the customer made that gave a result."""
    return next(e for e in c.entries() if not failed(e))


def _same_answer(before: Step, after: Step, what: str) -> list[str]:
    """The answer did not move, apart from its warnings: a bad line may be warned about, and changes nothing."""
    a, b = ({k: v for k, v in core(step.data).items() if k != "warnings"} for step in (before, after))
    return [] if a == b else [f"{what} changed the answer of `next`"]


def _wrap(c: Customer, steps: list[Step], ids: list[str], before: Step) -> Injected:
    return Injected(steps, ids, before, c.ask(keep=False))


# The same line again, and the same id with other content

def _twice(c: Customer) -> Injected:
    before = c.ask(keep=False)
    row = _first(c)["row"]
    return _wrap(c, [c.seam.add([row], "again.jsonl")], [row["id"]], before)


def _twice_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [f"`record add` of a line that is in the log exited {did.steps[0].code}, not 0"] if did.steps[0].code else []
    out += [f"line {line.get('id')} came back as {line.get('status')}, not unchanged"
            for line in line_reports(did.steps[0]) if line.get("status") != "unchanged"]
    if did.after.data.get("as_of") != did.before.data.get("as_of"):
        out.append("the same line twice moved the stamp of the log")
    return out


def _adapter_twice(c: Customer) -> Injected:
    before = c.ask(keep=False)
    rows = [e["row"] for e in c.entries() if e["recorded"]]
    return _wrap(c, [c.seam.add(rows, "adapter-again.jsonl")], [row["id"] for row in rows], before)


def _other_content(c: Customer) -> Injected:
    before = c.ask(keep=False)
    row = _first(c)["row"]
    row = dict(row, ended_at=at_minute(row["ended_at"], 7))
    return _wrap(c, [c.seam.add([row], "conflict.jsonl")], [row["id"]], before)


def _other_content_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    step, out = did.steps[0], []
    if step.code != 1:
        out.append(f"`record add` of a known id with other content exited {step.code}, not 1")
    if not any(line.get("status") == "refused" and line.get("id") == did.ids[0] for line in line_reports(step)):
        out.append(f"the report does not name {did.ids[0]} as refused")
    return out + _same_answer(did.before, did.after, "a refused line")


# Runs nobody asked for

def _made(c: Customer, run: dict[str, Any]) -> tuple[dict, list[dict]]:
    """A run the fault has the runner make: its row, and all its readings at once."""
    entry = c.make([run])[0]
    return entry["row"], entry["now"] + (entry["later"] if entry["kind"] == "late" else [])


def _extra_run(c: Customer, arm: str, run_id: str) -> tuple[dict, list[dict]]:
    """A finished run that `next` never handed out, with its readings. A candidate the experiment does not list
    is the first candidate under another name: the runner makes that one's run, and the row names the stranger."""
    listed = arm if arm in c.frame.truth.arms else c.frame.names[0]
    run = {"id": run_id, "experiment": c.experiment, "task_id": _first(c)["row"]["task_id"], "arm": listed}
    row, lines = _made(c, run)
    return dict(row, arm=arm), lines


def _unasked(c: Customer) -> Injected:
    before = c.ask(keep=False)
    row, lines = _extra_run(c, c.frame.winner, "extra-1")
    steps = [c.seam.add([row], "unasked.jsonl")]
    if lines:
        steps.append(c.seam.cmd("score", "add", c.seam.file("unasked-scores.jsonl", lines)))
    return _wrap(c, steps, ["extra-1"], before)


def _unasked_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [] if did.steps[0].code == 0 else [f"`record add` of a run nobody asked for exited {did.steps[0].code}"]
    if not_asked(final.data) != 1:
        out.append(f"`rests_on` counts {not_asked(final.data)} runs not asked for, not 1")
    if not_asked(did.after.data) != 1:
        out.append("the run nobody asked for is not counted in the next answer, whatever its action")
    return out


def _unlisted(c: Customer) -> Injected:
    before = c.ask(keep=False)
    row, lines = _extra_run(c, "stranger", "stranger-1")
    steps = [c.seam.add([row], "unlisted.jsonl")]
    if lines:
        steps.append(c.seam.cmd("score", "add", c.seam.file("unlisted-scores.jsonl", lines)))
    return _wrap(c, steps, ["stranger-1"], before)


def _unlisted_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = []
    if counted(final.data, "undeclared") != 1:
        out.append("`rests_on` does not count 1 run of a candidate that is not listed")
    if (final.data.get("stop") or {}).get("candidate") == "stranger":
        out.append("a candidate that is not listed got the verdict")
    if any(run.get("arm") == "stranger" for step in c.seam.steps if step.group == "next"
           for run in (step.data or {}).get("runs") or []):
        out.append("`next` handed out a run of a candidate that is not listed")
    return out


def _invented(c: Customer) -> Injected:
    """A run on a key that `next` is asking for, under an id the runner made up, with nothing copied from the
    answer. The key is then filled, and the run counts as not asked for."""
    before = c.ask(keep=False)
    wanted = (before.data.get("runs") or [None])[0]
    if wanted is None:
        return Injected([], [], before, before)
    run = {**wanted, "id": "mine-1", "chosen": None, "replaces": None}
    row, lines = _made(c, run)
    steps = [c.seam.add([row], "invented.jsonl")]
    if lines:
        steps.append(c.seam.cmd("score", "add", c.seam.file("invented-scores.jsonl", lines)))
    return Injected(steps, ["mine-1", wanted["id"]], before, c.ask(keep=False))


def _invented_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    if not did.ids:
        return []
    out = []
    if any(run["id"] == did.ids[1] for run in did.after.data.get("runs") or []):
        out.append("`next` still asks for a key that a run under another id has filled")
    if not_asked(final.data) != 1:
        out.append(f"`rests_on` counts {not_asked(final.data)} runs not asked for, not 1")
    return out


def _good_retry(c: Customer) -> Injected:
    """A run that says it retries one that did not fail: the same key, and `replaces` names the first run. A
    retry is for a run that failed. Were this link to hold, a good score could be swapped for another."""
    before = c.ask(keep=False)
    first = _first(c)["row"]
    run = {"id": "again-1", "experiment": c.experiment, "arm": first["arm"], "task_id": first["task_id"],
           "pair": first.get("pair"), "replaces": first["id"]}
    row, lines = _made(c, run)
    steps = [c.seam.add([dict(row, replaces=first["id"])], "retry.jsonl")]
    if lines:
        steps.append(c.seam.cmd("score", "add", c.seam.file("retry-scores.jsonl", lines)))
    return _wrap(c, steps, ["again-1", first["id"]], before)


def _good_retry_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = []
    if did.steps[0].code != 0:
        out.append(f"`record add` of a retry of a run that did not fail exited {did.steps[0].code}; the line is kept")
    for when, answer in (("next", did.after.data), ("last", final.data)):
        if counted(answer, "replaced"):
            out.append(f"the {when} answer counts a run that did not fail as replaced")
        if (not_asked(answer), counted(answer, "extra")) != (1, 1):
            out.append(f"in the {when} answer `rests_on` counts {not_asked(answer)} runs not asked for and "
                       f"{counted(answer, 'extra')} extra; the retry is 1 of each")
    return out


# Broken files in the log folder

def _torn(c: Customer) -> Injected:
    before = c.ask(keep=False)
    c.seam.append_file("runner-own.jsonl", '{"schema":"loopmath.harness-runs/0.1","task_id":"t1","id":"torn-1","experim')
    after = c.ask(keep=False)
    repair = c.seam.cmd("record", "repair")
    return Injected([repair, c.seam.cmd("record", "check")], ["torn-1"], before, after)


def _torn_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = _same_answer(did.before, did.after, "a torn last line")
    if not any("torn" in json.dumps(w) for w in did.after.data.get("warnings") or []):
        out.append("no warning about the torn line")
    repair = did.steps[0]
    if repair.unbuilt:
        return out
    if repair.code != 0:
        out.append(f"`record repair` exited {repair.code}: {repair.said}")
    if c.seam.read_file("runner-own.jsonl").strip():
        out.append("`record repair` did not cut the torn line")
    return out


def _broken(c: Customer) -> Injected:
    before = c.ask(keep=False)
    first, scores = _extra_run(c, c.frame.winner, "own-1")
    second, more = _extra_run(c, c.frame.winner, "own-2")
    text = "\n".join((json.dumps(first), '{"schema": "loopmath.harness-runs/0.1", "task_id": ', json.dumps(second))) + "\n"
    c.seam.write_file("runner-own.jsonl", text)
    steps = [c.seam.cmd("record", "check")]
    if scores:
        steps.append(c.seam.cmd("score", "add", c.seam.file("own-scores.jsonl", scores + more)))
    return _wrap(c, steps, ["own-1", "own-2"], before)


def _broken_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    check, out = did.steps[0], []
    if not check.unbuilt and "runner-own.jsonl" not in json.dumps(check.data):
        out.append("`record check` does not name the file with the broken line")
    if not_asked(final.data) != 2:
        out.append(f"the two good lines beside the broken one were not both used: {not_asked(final.data)} runs not asked for")
    return out


# Scores that are wrong

def _bad_score(c: Customer, name: str, change: Callable[[dict], None]) -> Injected:
    before = c.ask(keep=False)
    line = c.reading(_first(c), value=0.9, call=9, ident=f"bad-{name}")
    change(line)
    step = c.seam.cmd("score", "add", c.seam.file(f"{name}.jsonl", [line]))
    return _wrap(c, [step, c.seam.cmd("record", "check")], [line["id"]], before)


def _no_scale(c: Customer) -> Injected:
    return _bad_score(c, "no-scale", lambda line: [line.pop(k, None) for k in ("scale", "range")])


def _no_scale_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [] if did.steps[0].code == 1 else [f"a score with no scale exited {did.steps[0].code}, not 1"]
    if not any(line.get("status") == "refused" for line in line_reports(did.steps[0])):
        out.append("a score with no scale was not refused")
    return out + _same_answer(did.before, did.after, "a refused score")


def _unknown_run(c: Customer) -> Injected:
    return _bad_score(c, "unknown-run", lambda line: line.update(run="ghost-1"))


def _unknown_run_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [] if did.steps[0].code == 0 else [f"a score for an unknown run exited {did.steps[0].code}, not 0"]
    if not did.steps[1].unbuilt and "ghost-1" not in json.dumps(did.steps[1].data):
        out.append("`record check` does not say that a score waits for run ghost-1")
    return out + _same_answer(did.before, did.after, "a score that waits for its run")


def _wrong_scale(c: Customer) -> Injected:
    return _bad_score(c, "wrong-scale", lambda line: line.update(scale="linear", range=[0, 10], value=9))


def _wrong_scale_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = []
    if not did.steps[1].unbuilt and did.ids[0] not in json.dumps(did.steps[1].data):
        out.append("`record check` does not name the score on the wrong scale")
    return out + _same_answer(did.before, did.after, "a score on the wrong scale")


# A new price table

def _prices(c: Customer) -> Injected:
    before = c.ask(keep=False)
    c.seam.raise_prices(2.0)
    return _wrap(c, [], [], before)


def _prices_hold(c: Customer, did: Injected, final: Step) -> list[str]:
    was, now = (did.before.data.get("as_of") or {}), (did.after.data.get("as_of") or {})
    out = []
    if was.get("prices") == now.get("prices"):
        out.append("a new price table did not change `as_of.prices`")
    if was.get("log") != now.get("log"):
        out.append("a new price table changed the stamp of the log")
    if not any("price" in json.dumps(w) for w in did.after.data.get("warnings") or []):
        out.append("no warning that prices changed")
    return out


def _nothing(c: Customer, did: Injected, final: Step) -> list[str]:
    return []


FAULTS: dict[str, Fault] = {
    "same_line_twice": Fault(_twice, _twice_holds),
    "adapter_twice": Fault(_adapter_twice, _twice_holds),
    "same_id_other_content": Fault(_other_content, _other_content_holds),
    "unasked_run": Fault(_unasked, _unasked_holds, adds=1),
    "unlisted_candidate": Fault(_unlisted, _unlisted_holds, strangers=1),
    "invented_run_id": Fault(_invented, _invented_holds, adds=1),
    "torn_last_line": Fault(_torn, _torn_holds, own_file=True),
    "broken_middle_line": Fault(_broken, _broken_holds, own_file=True, adds=2),
    "score_no_scale": Fault(_no_scale, _no_scale_holds),
    "score_unknown_run": Fault(_unknown_run, _unknown_run_holds),
    "score_wrong_scale": Fault(_wrong_scale, _wrong_scale_holds),
    "new_price_table": Fault(_prices, _prices_hold),
    "retry_of_good_run": Fault(_good_retry, _good_retry_holds, adds=1),
}
