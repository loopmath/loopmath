"""Makes a root folder of loopmath 0.4.6 with the store code of 0.4.6, for the tests of the import.

`data/` has one that was made this way and kept, for when that code is gone: `python tests/selfcmd/make_old_home.py DIR`.
"""

import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

from loopmath import flows
from loopmath.compare import checks
from loopmath.frontier import commands as frontier_commands
from loopmath.harness_runs import rows
from loopmath.harness_runs.ocp import to_ocp
from loopmath.screen import record as screens
from loopmath.store.home import Store
from loopmath.types import Signal

ROOT = Path(__file__).resolve().parents[2]
AT = "2026-11-03T11:06:00-08:00"


def day(n, hour=10):
    return f"2026-10-{n:02d}T{hour:02d}:00:00-07:00"


def document(ident, task, *, accepted=None, score=None, usd=None, at=day(1), status="done", signals=(), **more):
    """A run document, as a row of 0.4.6 became one."""
    row = {"schema": rows.SCHEMA, "id": ident, "task_id": task, "status": status, "model": "claude-opus-5-5",
           "agent": "api", "started_at": at, "ended_at": at, **more}
    if usd is not None:
        row["cost"] = {"usd": usd}
    if accepted is not None:
        row["outcome"] = {"accepted": accepted, "observed_at": at}
    if score is not None:
        row["outcome"] = {"observed_at": at, **score}
    doc = to_ocp(row, observed_default=at)
    doc["run"]["id"] = ident
    doc["run"].setdefault("signals", []).extend(copy.deepcopy(list(signals)))
    return doc


def judged(ident, judge, name, value, at=day(1)):
    """A judge's score, as a signal of a document."""
    return {"id": ident, "kind": "score", "name": name, "value": value, "scale": "fraction", "better": "higher",
            "source": {"kind": "judge", "ref": judge}, "observed_at": at, "tier": "reported"}


def finish(store, doc, while_open):
    """Open a run, do what 0.4.6 does while it is open, and finish it."""
    store.import_run(doc, finished=False)
    while_open()
    store.import_run(store.run_doc(doc["run"]["id"]))


def plain(store):
    """Four runs of no experiment, one that failed, and one that is open."""
    store.import_run(document("run_a", "t1", accepted=True, usd=0.5, at=day(1)))
    store.import_run(document("run_b", "t2", accepted=False, usd=0.25, at=day(2)))
    store.import_run(document("run_c", "t3", at=day(3), signals=[judged("sig_1", "j1", "quality", 0.75, day(3)),
                                                                 judged("sig_2", "j2", "quality", 0.5, day(3))]))
    store.import_run(document("odd:id/x", "t4", usd=1.5, at=day(4)))
    store.import_run(document("run_f", "t5", status="failed", at=day(5)))
    store.import_run(document("run_open", "t6", at=day(6)), finished=False)
    store.add_signal("run_b", Signal.from_dict({"id": "sig_late", "run": "run_b", "kind": "score", "name": "quality", "value": 0.25,
                                                "scale": "fraction", "better": "higher",
                                                "source": {"kind": "user", "ref": "person-1"}, "observed_at": day(7)}))


def frontier(store, trials=6):
    """A frontier of three settings on four tasks, with one trial that was never recorded."""
    settings = [{"name": "model-low", "model": "claude-sonnet-5-5", "effort": "low", "cost_hint": 0.1},
                {"name": "model-high", "model": "claude-sonnet-5-5", "effort": "high"},
                {"name": "other-low", "model": "gpt-6-astra", "effort": "low"}]
    tasks = [{"id": f"f{i}", "weight": i + 1} for i in range(4)]
    rec = frontier_commands.initialize(store, tasks, settings, 100.0, seed=3, strategy="kg+random")
    for i in range(trials):
        _, given = frontier_commands.ask(store, rec["frontier"], k=1)
        frontier_commands.tell(store, rec["frontier"], given[0]["trial"], passed=i % 3 != 0, usd=0.1 * (i + 1))
    frontier_commands.ask(store, rec["frontier"], k=1)
    return rec["frontier"]


def blocks(store, count=2):
    """A frontier of the default strategy of 0.4.6, which hands out blocks."""
    settings = [{"name": "one", "model": "claude-sonnet-5-5", "effort": "low"},
                {"name": "two", "model": "claude-sonnet-5-5", "effort": "high"}]
    rec = frontier_commands.initialize(store, [{"id": f"b{i}", "weight": 1.0} for i in range(3)], settings, 100.0)
    for _ in range(count):
        _, given = frontier_commands.ask(store, rec["frontier"])
        for i, trial in enumerate(given):
            frontier_commands.tell(store, rec["frontier"], trial["trial"], passed=i % 2 == 0, usd=0.2)
    return rec["frontier"]


def check(store, tag, rule="accept", tasks=("c1", "c2", "c2"), settings=None, scores=None, base=None, cand=None):
    """A check with a pair for each task, where the candidate is accepted more often."""
    rec = checks.new_check(store, base=base or {"label": "main"}, cand=cand or {"label": "shorter prompt"},
                           tasks=[{"id": t, "type": "docs", "repo": "r"} for t in tasks], n=None, rule=rule,
                           settings={"objective": "cpar", "confidence": 0.9, "seed": 5, **(settings or {})})
    for i, pair in enumerate(rec["pairs"]):
        for arm in ("base", "cand"):
            ident = f"run_{tag}_{arm}_{i}"
            task = pair["task"]["id"]
            if scores is None:
                doc = document(ident, task, accepted=arm == "cand" or i == 0, usd=0.5, at=day(8, 10 + i))
            else:
                doc = document(ident, task, score=scores[arm][i], usd=0.5, at=day(8, 10 + i))
            claimed = {"check": rec["check"], "arm": arm, "pair": pair["pair"]}
            finish(store, doc, lambda: checks.commit(store, claimed, ident))
    return rec["check"]


def screen(store, folder):
    """A screen of two edits on four tasks."""
    base = folder / "base"
    edits = []
    base.mkdir(parents=True)
    (base / "CLAUDE.md").write_text("be brief\n")
    for name in ("tone", "tests"):
        (folder / "edits" / name).mkdir(parents=True)
        (folder / "edits" / name / f"{name}.md").write_text(name)
        edits.append({"name": name, "path": str(folder / "edits" / name), "digest": f"d-{name}", "ops": []})
    rec = screens.new_screen(store, base=base, edits=edits, n=None, rule="accept",
                             tasks=[{"id": f"s{i}", "type": "docs", "repo": "r"} for i in range(4)],
                             settings={"objective": "cpar", "confidence": 0.9, "seed": 0})
    for i, pair in enumerate(rec["pairs"]):
        for arm in ("A", "B"):
            ident = f"run_s_{arm}_{i}"
            on = screens.on_in(rec, pair, arm)
            doc = document(ident, pair["task"]["id"], accepted="tone" in on, usd=0.25, at=day(9, 10 + i))
            claimed = {"screen": rec["screen"], "arm": arm, "pair": pair["pair"], "on": on}
            finish(store, doc, lambda: screens.commit(store, claimed, ident))
    return rec["screen"]


def flow_folder(path):
    """The example flow with a plan of two arms, base and extract-sonnet."""
    path.mkdir(parents=True)
    shutil.copyfile(ROOT / "spec" / "examples" / "v0.4" / "lit-brief.flow.ocp.json", path / "flow.ocp.json")
    shutil.copyfile(ROOT / "tests" / "fixtures" / "flows" / "plan.sample.json", path / "plan.json")
    return path


def flow_runs(store, folder):
    """Two runs of the flow's base, each scored by its two model judges."""
    held = flows.load(folder)

    def stage(piece, role, model, effort, usd):
        return {"role": role, "piece": piece, "agent": "api", "model": model, "effort": effort, "round": 1,
                "cost": {"usd": usd}}

    for i, task in enumerate(("q07", "q08")):
        row = {"schema": rows.SCHEMA, "id": f"run_q{i}", "task_id": task, "arm": "base", "status": "done",
               "workflow": "lit-brief", "flow": {"id": "lit-brief", "version": 1},
               "stages": [stage("scout", "worker", "claude-sonnet-5-5", "default", 0.3),
                          stage("extract", "worker", "claude-opus-5-5", "high", 1.0),
                          stage("synthesize", "worker", "gpt-6-astra", "high", 0.6),
                          stage("critic", "reviewer", "claude-haiku-5-5", "default", 0.05)],
               "outcome": {"judges": [{"id": "j-claude", "score": 0.8, "observed_at": AT},
                                      {"id": "j-astra", "score": 0.7, "observed_at": AT}]},
               "started_at": "2026-11-03T11:00:00-08:00", "ended_at": AT}
        store.import_run(to_ocp(row, flow=held, observed_default=AT))


def rest(home):
    """What else a root folder of 0.4.6 holds."""
    for name in ("receipts", "recs", "views"):
        (home / name).mkdir(exist_ok=True)
        (home / name / "one.json").write_text("{}")
    (home / "spend.jsonl").write_text(json.dumps({"usd": 1.0}) + "\n")
    (home / "config.toml").write_text('org = "acme"\n')


def files(home):
    """Every file under a folder, with its bytes and the time it was last changed."""
    return {str(p.relative_to(home)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(home.rglob("*"))
            if p.is_file()}


def make(home, scratch):
    """All of it. Gives the store and the ids of what was made."""
    store = Store(home)
    plain(store)
    flow = flow_folder(scratch / "lit-brief")
    made = {"frontier": frontier(store), "blocks": blocks(store), "check": check(store, "k"),
            "screen": screen(store, scratch / "tree"), "flow": flow}
    flow_runs(store, flow)
    rest(home)
    return store, made


if __name__ == "__main__":
    to = Path(sys.argv[1]).absolute()
    with tempfile.TemporaryDirectory() as scratch:
        made = make(Path(scratch) / "home", Path(scratch))[1]
        kept = shutil.ignore_patterns("*.npz", "index.jsonl", "lock")  # made again from the rest
        shutil.copytree(Path(scratch) / "home", to / "home", ignore=kept)
        shutil.copytree(made["flow"], to / "lit-brief")
        for file in to.rglob("*.json"):
            file.write_text(file.read_text("utf-8").replace(scratch, "/work"), "utf-8")
