"""What a customer does on purpose in a scenario, beside the plain loop (plans/03-widen.md section 6.4): it states a
prior, lets a candidate join, starts a judge study on its own runs, takes a new version of its rubric, or gets a new
price table. Or it used loopmath 0.4 before, and takes what that kept into the log. Or it has live work in the same
log: a run that loopmath picked for a task of the day, and that is of no experiment.

An event of `before` is done when the experiment is defined, before the first lap. An event of `middle` is done after
the first lap that recorded runs, before the scenario's fault. `do` goes through the doors a customer has. `expect`
says what must be true at the end; it returns plain sentences, one for each thing that is not.

Where a lane of stage 3 brings a command for an event, the event tries the command first. While the command is not
built, the line goes to `record add`, which is the same line by another door.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from loopmath.contracts import LOG_SCHEMA
from loopmath.contracts.builders import at_minute, generator

from .customer import Customer, failed
from .faults import Injected, _same_answer, _wrap
from .frame import EARLIER, OLD_RUNS, OLD_USD, PRICE_MOVE, PRIOR_SD, RUBRICS
from .matrix import Scenario
from .seam import Step, candidate, rests_on

MOVED = 0.02  # how far a candidate's quality may move when another one joins with no run

STUDY, READER = "study-1", "reader-1"
# The files of a study folder, as `score study import` reads them. A customer writes them by hand.
STUDY_FILES = {"rubric.json": "loopmath.eval-rubric/1", "judges.json": "loopmath.eval-judges/1",
               "runs.jsonl": "loopmath.eval-runs/1", "scores.jsonl": "loopmath.eval-scores/1"}


@dataclass(frozen=True)
class Event:
    when: str  # `before` or `middle`
    do: Callable[[Customer], Injected]
    expect: Callable[[Customer, Injected, Step], list[str]]


def _line(c: Customer, event: str, ident: str, **more: Any) -> dict[str, Any]:
    """An experiment line the customer writes some time into the experiment."""
    return {"schema": LOG_SCHEMA, "kind": "experiment", "event": event, "id": ident, "experiment": c.experiment,
            "at": at_minute(c.frame.plan.start, 3 * len(c.entries()) + 2), **more}


def _own_runs(step: Step, c: Customer) -> dict[str, int]:
    return {name: int(rests_on(step.data, name).get("own_runs") or 0) for name in c.frame.names}


def _described(c: Customer) -> Step:
    return c.seam.cmd("describe", "--experiment", c.experiment, keep=False)


# A stated prior

def _state_prior(c: Customer) -> Injected:
    """The customer says how much better the planted candidate is than the first one, and is right and very sure.
    `prior state` takes the value on the scale of the score. A line holds it on the scale of the belief, 0 to 1,
    which is the scale `describe` shows a quality on."""
    before, fr, was = c.ask(keep=False), c.frame, _described(c)
    versus = fr.names[0]
    gain = round(fr.truth.arms[fr.winner].quality - fr.truth.arms[versus].quality, 4)
    low, high = fr.plan.range or (0.0, 1.0)
    step = c.seam.cmd("prior", "state", "--experiment", c.experiment, "--about", "quality", "--candidate", fr.winner,
                      "--versus", versus, "--value", repr(gain * (high - low)), "--sd", repr(PRIOR_SD * (high - low)))
    if step.unbuilt:
        said = {"about": "quality", "candidate": fr.winner, "versus": versus, "value": gain, "sd": PRIOR_SD}
        step = c.seam.add([_line(c, "prior", "prior-1", statement=said)], "prior.jsonl")
    return _wrap(c, [step], [], before, was=was, now=_described(c), gain=gain, versus=versus)


def _ahead(step: Step, name: str, versus: str) -> float | None:
    """How far `describe` puts one candidate ahead of another."""
    one, other = (candidate(step.data, n)["quality"] for n in (name, versus))
    return None if one is None or other is None else one - other


def _prior_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [f"stating a prior exited {step.code}: {step.said}" for step in did.steps if step.code != 0]
    stated = [json.loads(text) for text in c.seam.lines("experiment")]
    if not any(line.get("event") == "prior" and (line.get("statement") or {}).get("candidate") == c.frame.winner
               for line in stated):
        out.append("the stated prior is not in the log")
    was, now, gain, versus = (did.seen[k] for k in ("was", "now", "gain", "versus"))
    if was.code == 0 and now.code == 0 and abs(gain) >= 0.05:
        old, new = _ahead(was, c.frame.winner, versus), _ahead(now, c.frame.winner, versus)
        if old is not None and new is not None and abs(new - gain) > abs(gain) / 2:
            out.append(f"the customer said that {c.frame.winner} is {gain:+.2f} against {versus}, give or take "
                       f"{PRIOR_SD}, before any run. `describe` put it {old:+.3f} ahead before that, and {new:+.3f} "
                       f"after")
    if did.after.data.get("action") == "stop":
        out.append(f"a stated prior and no run: `next` stops with {did.after.data['stop'].get('verdict')}")
    if _own_runs(did.after, c) != _own_runs(did.before, c):
        out.append(f"a stated prior changed the runs the answer rests on: {_own_runs(did.before, c)} before, "
                   f"{_own_runs(did.after, c)} after")
    if did.after.data.get("spent") != did.before.data.get("spent"):
        out.append("a stated prior changed what was spent")
    return out


# Earlier scores

def _earlier_scores(c: Customer) -> Injected:
    """The customer imports earlier scores for the candidates listed so far. Each score is the candidate's
    quality with the noise of a run, on the scale of the goal's score."""
    before, fr, was = c.ask(keep=False), c.frame, _described(c)
    low, high = fr.plan.range or (0.0, 1.0)
    rows = []
    names = c.names
    for name in names:
        draw = generator(fr.scenario.seed, "earlier", name)
        for _ in range(EARLIER):
            value = min(1.0, max(0.0, fr.truth.arms[name].quality + draw.normal(0.0, fr.truth.run_sd)))
            rows.append({"candidate": name, "value": round(low + (high - low) * value, 4)})
    step = c.seam.cmd("prior", "from-scores", "--experiment", c.experiment, "--file",
                      c.seam.file("earlier-scores.jsonl", rows))
    versus = names[0]
    gain = round(fr.truth.arms[fr.winner].quality - fr.truth.arms[versus].quality, 4)
    return _wrap(c, [step], [], before, was=was, now=_described(c), gain=gain, versus=versus, submitted=names)


def _earlier_hold(c: Customer, did: Injected, final: Step) -> list[str]:
    step = did.steps[0]
    if step.unbuilt:
        return []
    if step.code != 0:
        return [f"`prior from-scores` exited {step.code}: {step.said}"]
    out = []
    stated = [json.loads(text) for text in c.seam.lines("experiment")]
    told = {(line.get("statement") or {}).get("candidate") for line in stated if line.get("event") == "prior"}
    out += [f"the earlier scores of {name} are in no line of the log" for name in did.seen["submitted"]
            if name not in told]
    now, gain, versus = (did.seen[k] for k in ("now", "gain", "versus"))
    if now.code == 0 and abs(gain) >= 0.2:
        ahead = _ahead(now, c.frame.winner, versus)
        if ahead is None or ahead * (1 if gain > 0 else -1) < abs(gain) / 4:
            out.append(f"{EARLIER} earlier scores of each candidate put {c.frame.winner} {gain:+.2f} against {versus}, "
                       f"before any run. `describe` puts it {'nowhere' if ahead is None else f'{ahead:+.3f}'} after")
    if did.after.data.get("action") == "stop":
        out.append(f"earlier scores and no run: `next` stops with {did.after.data['stop'].get('verdict')}")
    if _own_runs(did.after, c) != _own_runs(did.before, c):
        out.append(f"earlier scores changed the runs the answer rests on: {_own_runs(did.before, c)} before, "
                   f"{_own_runs(did.after, c)} after")
    if did.after.data.get("spent") != did.before.data.get("spent"):
        out.append("earlier scores changed what was spent")
    return out


# Data of loopmath 0.4

def old_home(folder: Path) -> list[str]:
    """Make a root folder of loopmath 0.4.6 that holds `OLD_RUNS` finished runs of no experiment, and give their ids.
    The documents are made by the code that 0.4.6 made them with, and marked as its store marked a finished run."""
    from loopmath.harness_runs import rows
    from loopmath.harness_runs.ocp import to_ocp

    (folder / "runs").mkdir(parents=True)
    ids = [f"past_{i}" for i in range(1, OLD_RUNS + 1)]
    for i, ident in enumerate(ids):
        at = f"2026-10-{i + 1:02d}T10:00:00-07:00"
        doc = to_ocp({"schema": rows.SCHEMA, "id": ident, "task_id": f"past-task-{i % 2}", "status": "done",
                      "model": "claude-opus-5-5", "agent": "api", "started_at": at, "ended_at": at,
                      "cost": {"usd": OLD_USD}, "outcome": {"accepted": i % 3 != 0, "observed_at": at}},
                     observed_default=at)
        doc["run"]["id"] = ident
        doc["run"].setdefault("ext", {})["dev.loopmath.store"] = {"state": "finished", "rev": 1}
        (folder / "runs" / f"{ident}.ocp.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return ids


def _held_in(folder: Path) -> dict[str, str]:
    """Every file under a folder, with the hash of its bytes."""
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def _everything(c: Customer) -> Step:
    return c.seam.cmd("describe", keep=False)


def _old_data(c: Customer) -> Injected:
    """The customer used loopmath 0.4 before. Its root folder holds finished runs of no experiment, and `self
    import` takes them into the log. The customer runs it twice."""
    before, old, shown = c.ask(keep=False), c.seam.scratch / "old-home", _everything(c)
    ids = old_home(old)
    was = _held_in(old)
    steps = [c.seam.cmd("self", "import", "--from", str(old)) for _ in range(2)]
    return _wrap(c, steps, ids, before, old=old, was=was, shown=shown, now=_everything(c))


def _old_held(c: Customer, did: Injected, final: Step) -> list[str]:
    first, again = did.steps
    if first.unbuilt:
        return []
    out = [f"`self import` exited {step.code}: {step.said}" for step in did.steps if step.code != 0]
    if out:
        return out
    count, runs, twice = len(did.ids), first.data.get("runs") or {}, again.data.get("runs") or {}
    if (runs.get("written"), runs.get("not_imported")) != (count, 0):
        out.append(f"the old root folder holds {count} finished runs, and `self import` says of them {runs}: "
                   f"{first.data.get('not_imported')}")
    if (twice.get("written"), twice.get("unchanged")) != (0, count):
        out.append(f"a second `self import` of the same folder must add nothing; it says {twice}")
    there = sorted(line["id"] for _, line in c.seam.written() if line.get("id") in did.ids and "task_id" in line)
    if there != sorted(did.ids):
        out.append(f"after two imports of {count} runs the log's files hold {len(there)} lines of them: {there}")
    if _held_in(did.seen["old"]) != did.seen["was"]:
        out.append("`self import` changed the old root folder; it may only read it")
    # They are runs of no experiment: the experiment's own answer counts none of them, and none of their dollars.
    if _own_runs(did.after, c) != _own_runs(did.before, c):
        out.append(f"the runs of before are counted as the experiment's: {_own_runs(did.after, c)}")
    if did.after.data.get("spent") != did.before.data.get("spent"):
        out.append(f"the dollars of the runs of before are counted as the experiment's: {did.after.data.get('spent')}")
    was, now = did.seen["shown"], did.seen["now"]  # the report on everything, before the import and after it
    if was.code == 0 and now.code == 0 and "runs" in (was.data.get("numbers") or {}):
        more = now.data["numbers"]["runs"] - was.data["numbers"]["runs"]
        usd = now.data["spent"]["runs_usd"] - was.data["spent"]["runs_usd"]
        if more != count or abs(usd - count * OLD_USD) > 1e-6:
            out.append(f"`describe` with no experiment shows {more} more runs and {usd:.2f} more dollars after the "
                       f"import of {count} runs that cost {count * OLD_USD:.2f} dollars")
    return out


# A candidate that joins

def _join(c: Customer) -> Injected:
    before, name, was = c.ask(keep=False), c.frame.late, _described(c)
    held = {"name": name, "parts": dict(c.frame.truth.arms[name].parts)}
    step = c.seam.cmd("experiment", "add", "--experiment", c.experiment, "--file",
                      c.seam.file(f"candidate-{name}.json", json.dumps(held)))
    c.team["joined"] = True
    return _wrap(c, [step], [], before, was=was, now=_described(c))


def _join_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    name, was, now = c.frame.late, did.seen["was"], did.seen["now"]
    out = [f"`experiment add` exited {step.code}: {step.said}" for step in did.steps if step.code]
    if now.code != 0 or was.code != 0:
        return out
    if name not in [held.get("name") for held in now.data.get("candidates") or [] if held.get("listed", True)]:
        out.append(f"{name} joined, and `describe` does not list it")
    for other in c.frame.names:
        old, new = candidate(was.data, other)["quality"], candidate(now.data, other)["quality"]
        if other != name and old is not None and (new is None or abs(new - old) > MOVED):
            out.append(f"{name} joined with no run, and the quality of {other} went from {old:.3f} to {new}")
    if final.data["stop"]["verdict"] != "undecided" and not rests_on(final.data, name).get("own_runs"):
        out.append(f"{name} joined after the first lap, and the experiment was decided before it got a run")
    return out


# A judge study on the experiment's own runs

def study_folder(c: Customer, value: float = 0.0) -> tuple[str, list[str]]:
    """A judge study on the experiment's own runs, as the folder a customer writes: a person reads every run that
    has a score once more, and far from the first reading. Gives the folder, and the runs that were read."""
    rows = [entry["row"] for entry in c.entries() if entry["scored"] and entry["now"] and not failed(entry)]
    rubric, judges, runs, scores = STUDY_FILES.values()
    held = {
        "rubric.json": {"schema": rubric, "id": "rub", "version": "1",
                        "components": [{"id": "quality", "scale": {"kind": "fraction"}}]},
        "judges.json": {"schema": judges, "anchor": [READER], "judges": [{"id": READER, "kind": "person"}]},
        "runs.jsonl": [{"schema": runs, "run": row["id"], "input": row["task_id"], "arm": row["arm"],
                        "steps": [{"step": "final", "model": {"id": "m", "family": "f"}}]} for row in rows],
        "scores.jsonl": [{"schema": scores, "id": f"reading-{n}", "run": row["id"], "component": "quality",
                          "judge": READER, "call": f"call-{n}", "value": value, "rubric": "rub@1",
                          "observed_at": row["ended_at"]} for n, row in enumerate(rows)],
    }
    folder = Path(c.seam.file("study.txt", f"the study of {len(rows)} runs is in the folder beside this file\n"))
    folder = folder.with_suffix("")
    folder.mkdir()
    for name, content in held.items():
        lines = isinstance(content, list)
        text = "".join(json.dumps(row) + "\n" for row in content) if lines else json.dumps(content, indent=1) + "\n"
        (folder / name).write_text(text, encoding="utf-8")
    return str(folder), [row["id"] for row in rows]


def _study(c: Customer) -> Injected:
    """A person reads every run that has a score once more, far from the first reading, as a judge study. The
    study comes into the log by `score study import`. While that is not built, its readings go to `score add`,
    each marked as the study's."""
    before = c.ask(keep=False)
    folder, runs = study_folder(c)
    step = c.seam.cmd("score", "study", "import", folder, "--study", STUDY)
    if step.unbuilt:
        lines = [{**c.reading(entry, call=5, value=0.0), "study": STUDY} for entry in c.entries()
                 if entry["row"]["id"] in runs]
        step = c.seam.cmd("score", "add", c.seam.file("study.jsonl", lines))
    return _wrap(c, [step], runs, before)


def _study_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    out = [f"the import of a judge study exited {step.code}: {step.said}" for step in did.steps if step.code]
    if not did.ids:
        out.append("no run had a score when the study began")
    new = did.steps[0].data.get("new") if did.steps[0].code == 0 else None
    if new is not None and (new["runs"], new["scores"]) != (0, len(did.ids)):
        out.append(f"a study on {len(did.ids)} runs of the experiment brought {new['runs']} runs of its own and "
                   f"{new['scores']} readings")
    if new is not None:
        out_to = c.seam.scratch / "out" / f"study-{len(c.seam.steps)}"
        back = c.seam.cmd("score", "study", "export", STUDY, "--out", str(out_to), keep=False)
        if back.code or back.data["not_used"] or back.data["counts"]["scores"] != len(did.ids):
            out.append(f"the study does not come back out of the log as it went in: {back.said}")
    return out + _same_answer(did.before, did.after, "a judge study on the experiment's own runs")


# A new version of the rubric

def _new_rubric(c: Customer) -> Injected:
    before = c.ask(keep=False)
    c.team["rubric"] = RUBRICS[1]
    return _wrap(c, [], [], before)


def _rubric_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    """The judge read with two versions of its rubric. That is said, in `next` and in `describe`."""
    versions = {line.get("rubric") for entry in c.entries() if entry["scored"] for line in entry["now"]}
    if not set(RUBRICS) <= versions:
        return []  # the loop ended before a run was read with the new version
    out = []
    described = c.seam.cmd("describe", "--experiment", c.experiment, keep=False)
    for what, step in (("next", final), ("describe", described)):
        if step.code == 0 and not any("rubric" in json.dumps(w) for w in step.data.get("warnings") or []):
            out.append(f"the judge read with two versions of its rubric, and `{what}` has no warning about it")
    return out


# A new price table, for candidates that are priced from their model

def _move_prices(c: Customer) -> Injected:
    before = c.ask(keep=False)
    c.seam.raise_prices(PRICE_MOVE)
    return _wrap(c, [], [], before)


def _prices_moved(c: Customer, did: Injected, final: Step) -> list[str]:
    was, now = did.before.data, did.after.data
    out = []
    if (was.get("as_of") or {}).get("prices") == (now.get("as_of") or {}).get("prices"):
        out.append("a new price table did not change `as_of.prices`")
    if not any("price" in json.dumps(w) for w in now.get("warnings") or []):
        out.append("no warning that prices changed")
    if was.get("action") == "run" and now.get("action") == "stop":
        out.append(f"a new price table alone made `next` stop with {now['stop'].get('verdict')}")
    old, new = ((step.get("price_usd") or {}).get("usd") for step in (was, now))
    same_runs = [r["id"] for r in was.get("runs") or []] == [r["id"] for r in now.get("runs") or []]
    if same_runs and old and new and not 0.9 * PRICE_MOVE < new / old < 1.1 * PRICE_MOVE:
        out.append(f"every rate is {PRICE_MOVE} times as high, and the price of the same runs went from {old} to {new}")
    return out


# Live work beside the experiment

LIVE_USD = 0.4  # what the live run cost
LIVE_SCORE = {"judge": "bench", "by": "model", "name": "heldout_perf", "value": 2500, "scale": "linear",
              "range": [0, 5000], "better": "higher"}  # a score of the live run, on a scale of its own
SAME = 1e-9  # how far a number may move that has no reason to move


def _live_work(c: Customer) -> Injected:
    """The customer has other work in the same log. It asks what to run for a task of its day (`route pick`), starts
    the run, finishes it with its dollars, and a score of it comes in late. The run is of no experiment."""
    before, was, shown = c.ask(keep=False), _described(c), _everything(c)
    steps, run = [c.seam.cmd("route", "pick", "--type", "feature", "--repo", "example/shop")], None
    if steps[0].code == 0 and not steps[0].unbuilt:
        steps.append(c.seam.cmd("route", "start", "--pick", steps[0].data["id"], "--choice", "goal",
                                "--base-commit", "a" * 40))
    if len(steps) == 2 and steps[1].code == 0 and not steps[1].unbuilt:
        run = steps[1].data["runs"][0]["run"]
        steps.append(c.seam.cmd("route", "finish", "--run", run, "--usd", str(LIVE_USD)))
        late = {"schema": LOG_SCHEMA, "kind": "score", "id": f"s_live_{run}", "run": run, **LIVE_SCORE,
                "at": at_minute(c.frame.plan.start, 3 * len(c.entries()) + 2)}
        steps.append(c.seam.cmd("score", "add", c.seam.file("live-score.jsonl", [late])))
    page = c.seam.cmd("ui", "runs", "--out", str(c.seam.scratch / "pages" / "all-runs.html"), keep=False)
    return _wrap(c, steps, [run] if run else [], before, was=was, now=_described(c), shown=shown,
                 everything=_everything(c), page=page)


def _live_holds(c: Customer, did: Injected, final: Step) -> list[str]:
    if any(step.unbuilt for step in did.steps):
        return []
    doors = ("route pick", "route start", "route finish", "score add")
    out = [f"`{door}` exited {step.code}: {step.said}" for door, step in zip(doors, did.steps) if step.code != 0]
    if out:
        return out
    pick, _, finish, _ = did.steps
    run = did.ids[0]
    picks = [line for line in map(json.loads, c.seam.lines("decision")) if line.get("did") == "pick"]
    if [line.get("answer") for line in picks] != [pick.data]:
        out.append(f"`route pick` answered once, and the log holds {len(picks)} decision lines of a pick, or one that "
                   f"is not the answer")
    rows = [line for line in map(json.loads, c.seam.lines("run")) if line.get("id") == run]
    if len(rows) != 1 or "experiment" in rows[0] or not (rows[0].get("document") or {}).get("sha256"):
        out.append(f"`route finish` must write one run line of no experiment with its document; the log holds "
                   f"{len(rows)} lines of {run}")
    if (finish.data.get("status"), finish.data.get("usd")) != ("done", LIVE_USD):
        out.append(f"`route finish --usd {LIVE_USD}` says status {finish.data.get('status')!r} and usd "
                   f"{finish.data.get('usd')!r}")
    # It is a run of no experiment: the experiment's own answer counts it not, none of its dollars, and says the same.
    if _own_runs(did.after, c) != _own_runs(did.before, c):
        out.append(f"the live run is counted as the experiment's: {_own_runs(did.after, c)}")
    if did.after.data.get("spent") != did.before.data.get("spent"):
        out.append(f"the dollars of the live run are counted as the experiment's: {did.after.data.get('spent')}")
    out += _same_answer(did.before, did.after, "live work beside the experiment")
    was, now = did.seen["was"], did.seen["now"]  # the experiment's report, before the live work and after it
    for name in c.frame.names if was.code == 0 and now.code == 0 else ():
        old, new = candidate(was.data, name)["quality"], candidate(now.data, name)["quality"]
        if old is not None and (new is None or abs(new - old) > SAME):
            out.append(f"a live run of no experiment moved the quality of {name} in the experiment's report from "
                       f"{old!r} to {new!r}")
    was, now = did.seen["shown"], did.seen["everything"]  # the report on everything
    if was.code == 0 and now.code == 0 and "runs" in (was.data.get("numbers") or {}):
        more = now.data["numbers"]["runs"] - was.data["numbers"]["runs"]
        usd = now.data["spent"]["runs_usd"] - was.data["spent"]["runs_usd"]
        if more != 1 or abs(usd - LIVE_USD) > 1e-6:
            out.append(f"`describe` with no experiment shows {more} more runs and {usd:.2f} more dollars after one "
                       f"live run that cost {LIVE_USD:.2f} dollars")
    page = did.seen["page"]  # the page of all runs
    if not page.unbuilt:
        held = (page.data.get("data") or {}).get("runs") if page.code == 0 and isinstance(page.data, dict) else None
        shown = [row for row in held or [] if row.get("id") == run]
        if len(shown) != 1 or shown[0].get("usd") != LIVE_USD or shown[0].get("experiment") is not None:
            out.append(f"the page of all runs must show the live run once, with {LIVE_USD} dollars and no experiment; "
                       f"it shows {shown}")
        elif [(r.get("name"), r.get("value")) for r in shown[0].get("readings") or []] != [
                (LIVE_SCORE["name"], LIVE_SCORE["value"])]:
            out.append(f"the page of all runs must show the late score of the live run; it shows "
                       f"{shown[0].get('readings')}")
    return out


EVENTS: dict[tuple[str, str], Event] = {
    ("before", "stated_prior"): Event("before", _state_prior, _prior_holds),
    ("before", "earlier_scores"): Event("before", _earlier_scores, _earlier_hold),
    ("before", "old_data"): Event("before", _old_data, _old_held),
    ("candidates", "joins_late"): Event("middle", _join, _join_holds),
    ("dollars", "model_priced"): Event("middle", _move_prices, _prices_moved),
    ("scores", "judge_study"): Event("middle", _study, _study_holds),
    ("scores", "rubric_change"): Event("middle", _new_rubric, _rubric_holds),
    ("beside", "live_work"): Event("middle", _live_work, _live_holds),
}


def of(scenario: Scenario, when: str) -> list[tuple[str, Event]]:
    """The events of a scenario at one time, each with the value that brings it, in the order of the axes."""
    return [(f"{axis}={value}", EVENTS[axis, value]) for axis, value in scenario.changed
            if (axis, value) in EVENTS and EVENTS[axis, value].when == when]


def start(scenario: Scenario) -> dict[str, Any]:
    """What the team knows when the scenario starts."""
    return {"rubric": RUBRICS[0]} if scenario.scores == "rubric_change" else {}


__all__ = ["EVENTS", "Event", "of", "start"]
