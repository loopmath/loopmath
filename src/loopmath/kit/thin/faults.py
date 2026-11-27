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
from dataclasses import dataclass, field
from typing import Any, Callable

from loopmath.contracts.builders import at_minute

from .customer import Customer, failed
from .seam import Step, candidate, core, counted, line_reports, not_asked


@dataclass
class Injected:
    """What a fault did: the commands it ran, the ids it made up, and the answer of `next` just before it. `seen`
    holds what else the fault looked at while it was at work, for its own `expect`."""

    steps: list[Step]
    ids: list[str]
    before: Step
    after: Step | None = None
    seen: dict[str, Any] = field(default_factory=dict)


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


def _wrap(c: Customer, steps: list[Step], ids: list[str], before: Step, **seen: Any) -> Injected:
    return Injected(steps, ids, before, c.ask(keep=False), seen)


def _quality(c: Customer, name: str) -> float | None:
    """What `describe` says the quality of a candidate is now; None while the command is not there."""
    described = c.seam.cmd("describe", "--experiment", c.experiment, keep=False)
    return candidate(described.data, name)["quality"] if described.code == 0 else None


def _answers(c: Customer) -> dict[str, Any]:
    """What `next` and `describe` say now, without what names the snapshot and without the warnings."""
    def said(step: Step) -> Any:
        return {k: v for k, v in core(step.data).items() if k != "warnings"} if step.code == 0 else step.code

    return {"next": said(c.ask(keep=False)),
            "describe": said(c.seam.cmd("describe", "--experiment", c.experiment, keep=False))}


# The same line again, and the same id with other content

def _twice(c: Customer) -> Injected:
    before, files = c.ask(keep=False), c.seam.files_text()
    row = _first(c)["row"]
    return _wrap(c, [c.seam.add([row], "again.jsonl")], [row["id"]], before, files=files, now=c.seam.files_text())


def _twice_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [f"`record add` of a line that is in the log exited {did.steps[0].code}, not 0"] if did.steps[0].code else []
    out += [f"line {line.get('id')} came back as {line.get('status')}, not unchanged"
            for line in line_reports(did.steps[0]) if line.get("status") != "unchanged"]
    if [line.get("id") for line in line_reports(did.steps[0])] != did.ids:
        out.append("the report of `record add` does not name each line that was sent, in their order")
    if did.after.data.get("as_of") != did.before.data.get("as_of"):
        out.append("the same line twice moved the stamp of the log")
    if did.seen["files"] != did.seen["now"]:
        grew = sorted(name for name, text in did.seen["now"].items() if did.seen["files"].get(name) != text)
        out.append(f"the same line twice changed what is written down in the log: {', '.join(grew)}")
    return out


def _adapter_twice(c: Customer) -> Injected:
    before, files = c.ask(keep=False), c.seam.files_text()
    rows = [e["row"] for e in c.entries() if e["recorded"]]
    return _wrap(c, [c.seam.add(rows, "adapter-again.jsonl")], [row["id"] for row in rows], before,
                 files=files, now=c.seam.files_text())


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
    before, was = c.ask(keep=False), _quality(c, c.frame.winner)
    row, lines = _extra_run(c, c.frame.winner, "extra-1")
    steps = [c.seam.add([row], "unasked.jsonl")]
    if lines:
        steps.append(c.seam.cmd("score", "add", c.seam.file("unasked-scores.jsonl", lines)))
    read = "outcome" in row or bool(lines)
    return _wrap(c, steps, ["extra-1"], before, was=was, now=_quality(c, c.frame.winner), read=read,
                 belief=c.seam.belief_with(c.experiment, "extra-1", c.frame.winner) if read else None)


def _unasked_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [] if did.steps[0].code == 0 else [f"`record add` of a run nobody asked for exited {did.steps[0].code}"]
    one = 1 + c.second_runs()  # with the runs of a second machine on keys that are filled
    if not_asked(final.data) != one:
        out.append(f"`rests_on` counts {not_asked(final.data)} runs not asked for, not {one}")
    if not_asked(did.after.data) != one:
        out.append("the run nobody asked for is not counted in the next answer, whatever its action")
    if did.seen["belief"] == "left out":
        out.append("the run nobody asked for is counted and has a score, and it is not among the runs the belief "
                   "is handed")
    elif did.seen["belief"] == "same":  # asked of the engine: a scorer that fits all readings together moves the
        out.append(f"the run nobody asked for is counted, and the engine believes the same of {c.frame.winner} on "
                   "the same scores with it and without it: the belief did not use it")  # quality by itself
    elif did.seen["read"] and did.seen["was"] is not None and did.seen["was"] == did.seen["now"]:
        out.append(f"the run nobody asked for is counted, and the quality of {c.frame.winner} in `describe` is "
                   f"{did.seen['now']} with it and without it: the belief did not use it")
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
    one = 1 + c.second_runs()
    if not_asked(final.data) != one:
        out.append(f"`rests_on` counts {not_asked(final.data)} runs not asked for, not {one}")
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
    out, others = [], c.second_runs()
    if did.steps[0].code != 0:
        out.append(f"`record add` of a retry of a run that did not fail exited {did.steps[0].code}; the line is kept")
    for when, answer in (("next", did.after.data), ("last", final.data)):
        if counted(answer, "replaced"):
            out.append(f"the {when} answer counts a run that did not fail as replaced")
        if (not_asked(answer), counted(answer, "extra")) != (1 + others, 1 + others):
            out.append(f"in the {when} answer `rests_on` counts {not_asked(answer)} runs not asked for and "
                       f"{counted(answer, 'extra')} extra; the retry is 1 of each"
                       + (f", and a second machine made {others} of each" if others else ""))
    return out


# Broken files in the log folder

TORN = '{"schema":"loopmath.harness-runs/0.1","task_id":"t1","id":"torn-1","experim'

def _torn(c: Customer) -> Injected:
    """A line that was cut off while it was written, at the end of two files: the one loopmath appends to on this
    machine, and one of another writer. `record repair` cuts the first and leaves the second, whose writer may
    still be at work."""
    before, own = c.ask(keep=False), c.seam.own_file()
    whole = c.seam.read_file(own)
    c.seam.append_file(own, TORN.replace("torn-1", "torn-own"))
    c.seam.append_file("runner-own.jsonl", TORN)
    after = c.ask(keep=False)
    repair = c.seam.cmd("record", "repair")
    seen = {"own": own, "whole": whole, "repaired": c.seam.read_file(own), "other": c.seam.read_file("runner-own.jsonl"),
            "then": c.ask(keep=False)}
    return Injected([repair, c.seam.cmd("record", "check")], ["torn-1", "torn-own"], before, after, seen)


def _torn_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = _same_answer(did.before, did.after, "a torn last line")
    warned = json.dumps(did.after.data.get("warnings") or [])
    out += [f"no warning names {name}, which ends in a torn line" for name in (did.seen["own"], "runner-own.jsonl")
            if "torn" not in warned or name not in warned]
    repair = did.steps[0]
    if repair.unbuilt:
        return out
    if repair.code != 0:
        out.append(f"`record repair` exited {repair.code}: {repair.said}")
    if did.seen["repaired"] != did.seen["whole"]:
        out.append(f"after `record repair`, {did.seen['own']} is not what it was before the torn line")
    if did.seen["other"] != TORN:
        out.append("`record repair` changed the file of another writer, who may still be writing its line")
    if did.seen["own"] not in json.dumps(repair.data):
        out.append(f"the report of `record repair` does not name {did.seen['own']}")
    return out + _same_answer(did.before, did.seen["then"], "`record repair`")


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
    added = not_asked(did.after.data) - not_asked(did.before.data)
    if added != 2:
        out.append(f"the two good lines beside the broken one added {added} runs not asked for immediately, expected 2")
    expected = 2 + c.second_runs()
    actual = not_asked(final.data)
    if actual != expected:
        out.append(f"at the end `rests_on` counts {actual} runs not asked for, expected {expected} "
                   "from the two good lines and any second-machine runs on filled keys")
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


# Two writers, one id

def _two_files(c: Customer) -> Injected:
    """Two machines each wrote a score line under one id, with other content. The earlier one holds, in whichever
    file it is (plans/01-contracts.md section 3.1). The kit writes both ways round, and the early line alone."""
    before = c.ask(keep=False)
    entry = next(e for e in c.entries() if not failed(e) and e["row"]["arm"] == c.frame.winner)
    early = c.reading(entry, value=0.02, call=11, days=2, ident="twin-1")
    late = c.reading(entry, value=0.98, call=11, days=5, ident="twin-1")
    seen = {}
    for name, (a, b) in {"alone": (early, None), "early first": (early, late), "late first": (late, early)}.items():
        for file, line in (("judge-a.jsonl", a), ("judge-b.jsonl", b)):
            c.seam.write_file(file, json.dumps(line, sort_keys=True) + "\n" if line else "")
        seen[name] = _answers(c)
    entry["fault_read"] = True  # the run has a reading in the log now, whatever its own judge did so far
    c._save(entry)
    return _wrap(c, [], ["twin-1"], before, **seen)


def _two_files_hold(c: Customer, did: Injected, final: Step) -> list[str]:
    out = []
    for what in ("next", "describe"):
        if did.seen["early first"][what] != did.seen["late first"][what]:
            out.append(f"two lines with one id in two files: `{what}` says other things when the files are swapped")
        elif did.seen["early first"][what] != did.seen["alone"][what]:
            out.append(f"two lines with one id: `{what}` does not say what it says with the earlier line alone")
    if "twin-1" not in json.dumps(did.after.data.get("warnings") or []):
        out.append("no warning names the id that two lines share")
    return out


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


# The store is deleted in the middle

def _store_gone(c: Customer) -> Injected:
    """Somebody deletes the store while the loop runs. Nothing is lost: the next command builds it from the log."""
    before = c.ask(keep=False)
    could = c.seam.can_forget() and c.seam.forget_store()
    return _wrap(c, [], [], before, could=could)


def _store_gone_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    if not did.seen["could"]:
        return []  # this store cannot be deleted from outside; the command for it is listed as not built
    return [] if did.after.out == did.before.out else ["after the store was deleted, `next` printed other bytes"]


# Plugins that are no good

def plugin_that_raises(host: Any) -> None:
    """A plugin that cannot be loaded."""
    raise RuntimeError("the kit's plugin raises when it is loaded")


def plugin_that_takes_a_command(host: Any) -> None:
    """A plugin that wants the name of a command of the core."""
    host.add_command("record", "add", lambda parser: lambda args, app: 7)


def _bad_plugins(c: Customer) -> Injected:
    """Three plugins that are no good are installed while the loop runs. Every command works as before."""
    before = c.ask(keep=False)
    names = c.seam.break_plugins()
    listed = c.seam.cmd("self", "plugins", "list", keep=False)
    return _wrap(c, [], [], before, names=names, listed=listed)


def _bad_plugins_hold(c: Customer, did: Injected, final: Step) -> list[str]:
    names, listed, out = did.seen["names"], did.seen["listed"], []
    if not names:
        return []  # this host loads no plugins; the scenario waits for a real one
    if did.after.out != did.before.out:
        out.append("with plugins that are no good installed, `next` printed other bytes")
    for name in names:
        if not any(line.startswith("warning:") and name in line for line in did.after.err.splitlines()):
            out.append(f"no warning of `next` names plugin {name}, which is no good")
    if listed.unbuilt:
        return out
    if listed.code != 0:
        return [*out, f"`self plugins list` exited {listed.code}: {listed.said}"]
    told = json.dumps((listed.data or {}).get("warnings") or [])
    out += [f"`self plugins list` has no warning that names plugin {name}" for name in names if name not in told]
    shown = {held.get("name"): held for held in (listed.data or {}).get("plugins") or []}
    for name in names:
        adds = [x for kind in ("commands", "generators", "adapters") for x in shown.get(name, {}).get(kind) or []]
        if name not in shown:
            out.append(f"`self plugins list` does not list plugin {name}, which is installed")
        elif adds:
            out.append(f"`self plugins list` says that plugin {name}, which is no good, adds {', '.join(adds)}")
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
    "same_id_two_files": Fault(_two_files, _two_files_hold, own_file=True),
    "store_deleted": Fault(_store_gone, _store_gone_holds),
    "plugin_fails": Fault(_bad_plugins, _bad_plugins_hold),
}
