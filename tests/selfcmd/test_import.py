"""`self import`: a root folder of 0.4.6 becomes a log, once, and the old folder does not change."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from loopmath import compare
from loopmath.contracts import experiment as experiments
from loopmath.contracts import lines, prices

sys.path.insert(0, str(Path(__file__).parent))
from shell import Shell  # noqa: E402

DATA = Path(__file__).parent / "data"
CACHE = "a cache is made again"


def files(folder):
    """Every file under a folder, with its bytes and the time it was last changed."""
    return {str(p.relative_to(folder)): (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(folder.rglob("*"))
            if p.is_file()}


class Old:
    """A root folder of 0.4.6, read with nothing of loopmath."""

    def __init__(self, path, flow):
        self.path, self.flow = path, flow

    def docs(self, finished=True):
        found = {}
        for file in (self.path / "runs").glob("*.ocp.json"):
            doc = json.loads(file.read_text("utf-8"))
            state = doc["run"].get("ext", {}).get("dev.loopmath.store", {}).get("state")
            if not finished or state == "finished":
                found[doc["run"]["id"]] = (doc, file)
        return found

    def record(self, folder, nth=0):
        return json.loads(sorted((self.path / folder).glob("*_*.json"))[nth].read_text("utf-8"))

    def frontiers(self):
        """The one with many settings, and the one with two."""
        return sorted((self.record("frontiers", i) for i in (0, 1)), key=lambda r: -len(r["settings"]))

    def change(self, run, change):
        doc, file = self.docs(finished=False)[run]
        change(doc)
        file.write_text(json.dumps(doc), "utf-8")


@pytest.fixture(params=["kept", "made"])
def old(request, tmp_path):
    """A root folder of 0.4.6: one that was kept, and one made here with the store code of 0.4.6."""
    if request.param == "kept":
        shutil.copytree(DATA, tmp_path / "old")
        return Old(tmp_path / "old" / "home", tmp_path / "old" / "lit-brief")
    import make_old_home

    made = make_old_home.make(tmp_path / "old", tmp_path / "scratch")[1]
    return Old(tmp_path / "old", made["flow"])


@pytest.fixture
def kept(tmp_path):
    shutil.copytree(DATA, tmp_path / "old")
    return Old(tmp_path / "old" / "home", tmp_path / "old" / "lit-brief")


@pytest.fixture
def new(tmp_path, capsys):
    return Shell(tmp_path / "new", capsys)


def run_lines(shell):
    return {line["id"]: line for line in shell.app.log.snapshot().lines if lines.kind_of(line) == "run"}


def why(payload, what, ident):
    """Why a thing was not imported."""
    return [item["why"] for item in payload["not_imported"] if item["what"] == what and ident in item["ids"]]


def alone(payload, run):
    return [item["why"] for item in payload["on_their_own"] if run in item["ids"]]


# What is there afterwards.


def test_every_finished_run_is_a_line_with_its_document(old, new):
    done = new.json("self", "import", "--from", old.path, "--flow", old.flow)
    there = run_lines(new)
    assert set(there) == set(old.docs()) and len(there) == 29
    assert done["runs"] == {"written": 29, "unchanged": 0, "not_imported": 1}
    for ident, (doc, file) in old.docs().items():
        assert new.app.log.attached(there[ident]["document"]["sha256"]) == file.read_bytes()
        assert new.store.run(ident)["run"]["task"] == doc["run"]["task"]
    assert new.json("record", "check")["ok"] is True


def test_describe_shows_the_same_runs(old, new):
    new("self", "import", "--from", old.path, "--flow", old.flow)
    said = new.json("describe")
    held = {e["id"]: e["runs"] for e in said["numbers"]["experiments"]}
    many, two = old.frontiers()
    assert held == {many["frontier"]: 6, two["frontier"]: 2, old.record("checks")["check"]: 6,
                    old.record("screens")["screen"]: 8, "lit-brief": 2}
    assert said["numbers"]["runs"] == 5  # of no experiment


def test_describe_shows_the_same_scores_and_dollars(old, new):
    new("self", "import", "--from", old.path, "--flow", old.flow)
    docs = old.docs()
    seen = 0
    for ident in [r["frontier"] for r in old.frontiers()] + [old.record("checks")["check"],
                                                             old.record("screens")["screen"]]:
        shown = {r["id"]: r for r in new.json("score", "show", "--experiment", ident)["runs"]}
        mine = {i: line for i, line in run_lines(new).items() if line.get("experiment") == ident}
        assert set(shown) == set(mine)
        for run, line in mine.items():
            was = compare.observe(docs[run][0], compare.ACCEPT)
            assert [(x["name"], x["value"]) for x in shown[run]["readings"]] == [("accepted", float(was.outcome))]
            assert shown[run]["quality"] == pytest.approx(float(was.outcome), abs=1e-9)
            seen += 1
        told = new.json("describe", "--experiment", ident)
        for candidate in told["candidates"]:
            arm = [line for line in mine.values() if line["arm"] == candidate["name"]]
            assert candidate["own_runs"] == candidate["priced_runs"] == len(arm)
    assert seen == 22
    shown = {r["id"]: r for r in new.json("score", "show", "--experiment", "lit-brief")["runs"]}
    assert {run: sorted((x["judge"], x["value"]) for x in r["readings"]) for run, r in shown.items()} == {
        run: [("j-astra", 0.7), ("j-claude", 0.8)] for run in ("run_q0", "run_q1")}
    same_scores({run: r["quality"] for run, r in shown.items()}, flow_reads(old))


def test_the_scores_of_a_run_of_no_experiment_are_in_its_document(old, new):
    new("self", "import", "--from", old.path)
    signals = {run: [(s["source"].get("ref"), s["value"]) for s in new.store.run(run)["run"]["signals"]
                     if s["kind"] == "score"] for run in ("run_b", "run_c")}
    assert signals == {"run_b": [("person-1", 0.25)], "run_c": [("j1", 0.75), ("j2", 0.5)]}
    assert {run: line["status"] for run, line in run_lines(new).items() if line["status"] != "done"} == {
        "run_f": "failed"}


# Once.


def test_twice_adds_nothing(old, new):
    first = new.json("self", "import", "--from", old.path, "--flow", old.flow)
    log = files(new.home / "log")
    again = new.json("self", "import", "--from", old.path, "--flow", old.flow)
    assert files(new.home / "log") == log
    assert again["runs"] == {"written": 0, "unchanged": 29, "not_imported": 1}
    assert {e["status"] for e in first["experiments"]} == {"written"}
    assert {e["status"] for e in again["experiments"]} == {"unchanged"}
    assert again["not_imported"] == first["not_imported"]


def test_the_old_folder_does_not_change(old, new):
    before, folders = files(old.path), sorted(p for p in old.path.rglob("*") if p.is_dir())
    times = {p: p.stat().st_mtime_ns for p in folders}
    new("self", "import", "--from", old.path, "--flow", old.flow)
    new("self", "import", "--from", old.path)
    assert files(old.path) == before
    assert {p: p.stat().st_mtime_ns for p in sorted(old.path.rglob("*")) if p.is_dir()} == times


def test_a_new_home_may_be_the_old_one(kept, capsys):
    before = files(kept.path)
    shell = Shell(kept.path, capsys)
    first = shell.json("self", "import", "--from", kept.path)
    again = shell.json("self", "import", "--from", kept.path)
    after = files(kept.path)
    assert {name: held for name, held in after.items() if not name.startswith(("log/", "store/"))} == before
    assert first["runs"]["written"] == 29 and again["runs"]["unchanged"] == 29
    assert again["not_imported"] == first["not_imported"]
    assert not why(again, "file", "config.toml")


def test_what_was_added_to_the_old_home_is_added(kept, new):
    run = kept.docs()["run_a"][1]
    data = run.read_bytes()
    run.unlink()
    new("self", "import", "--from", kept.path)
    run.write_bytes(data)
    assert new.json("self", "import", "--from", kept.path)["runs"] == {
        "written": 1, "unchanged": 28, "not_imported": 1}


def test_a_run_that_changed_in_the_old_home_is_listed(kept, new):
    new("self", "import", "--from", kept.path)
    kept.change("run_a", lambda doc: doc["run"].update(title="another"))
    log = files(new.home / "log")
    done = new.json("self", "import", "--from", kept.path)
    assert "it has changed in the old home since it was imported" in why(done, "run", "run_a")[0]
    assert done["runs"] == {"written": 0, "unchanged": 28, "not_imported": 2}  # and the open run
    assert files(new.home / "log") == log


def test_a_document_that_was_lost_from_the_log_is_there_again(kept, new):
    new("self", "import", "--from", kept.path)
    check = kept.record("checks")["check"]
    for name in ("run_a", check):
        line = next(x for x in new.app.log.snapshot().lines
                    if name in (x["id"], x.get("experiment") if lines.kind_of(x) == "experiment" else None))
        for sha in lines.named_files(line):
            for file in (new.home / "log").rglob(f"*{sha.removeprefix('sha256:')}*"):
                file.unlink()
    assert len(new.app.log.snapshot().held) == 2
    assert new.json("self", "import", "--from", kept.path)["runs"] == {
        "written": 0, "unchanged": 29, "not_imported": 1}
    assert new.app.log.snapshot().held == [] and new.json("record", "check")["ok"] is True


# A frontier.


def test_a_frontier_is_an_experiment_seeded_with_its_runs(old, new):
    new("self", "import", "--from", old.path)
    rec = old.frontiers()[0]
    found = new.store.experiment(rec["frontier"])
    assert {c.name: dict(c.parts) for c in found.candidates} == {
        "model-low": {"model": "claude-sonnet-5-5", "effort": "low"},
        "model-high": {"model": "claude-sonnet-5-5", "effort": "high"},
        "other-low": {"model": "gpt-6-astra", "effort": "low"}}
    assert found.goal.kind == "best_under_cost"
    assert list(found.tasks) == ["f0", "f1", "f2", "f3"]
    told = {}
    for trial in rec["trials"]:
        if trial["state"] == "recorded":
            told[trial["run"]] = (rec["settings"][trial["setting"]]["name"], rec["tasks"][trial["task"]]["id"],
                                  bool(trial["passed"]), trial["usd"])
    mine = {i: x for i, x in run_lines(new).items() if x.get("experiment") == rec["frontier"]}
    assert {i: (x["arm"], x["task_id"], x["outcome"]["accepted"], x["cost"]["usd"]) for i, x in mine.items()} == told
    assert len({(x["arm"], x["task_id"], x["pair"]) for x in mine.values()}) == len(mine)
    assert {x["chosen"]["by"] for x in mine.values()} <= {"plan", "draw"}


def test_a_frontier_can_be_asked_for_the_next_runs(old, new):
    """It starts anew, so the trial that was handed out and not recorded is gone, and said to be."""
    done = new.json("self", "import", "--from", old.path)
    rec = old.frontiers()[0]
    waiting = [t["trial"] for t in rec["trials"] if t["state"] == "pending"]
    assert len(waiting) == 1 and why(done, "trial", waiting[0]) == ["it was handed out and never recorded"]
    assert new.json("next", "--experiment", rec["frontier"])["experiment"] == rec["frontier"]


def test_a_task_of_weight_zero_is_none_of_the_tasks(kept, new):
    rec = kept.frontiers()[0]
    zero = next(t["task"] for t in rec["trials"] if t["state"] == "recorded")
    rec["tasks"][zero]["weight"] = 0.0
    (kept.path / "frontiers" / f"{rec['frontier']}.json").write_text(json.dumps(rec))
    done = new.json("self", "import", "--from", kept.path)
    runs = [t["run"] for t in rec["trials"] if t["state"] == "recorded" and t["task"] == zero]
    assert all("has weight 0" in alone(done, run)[0] for run in runs)
    assert all("experiment" not in run_lines(new)[run] for run in runs)
    assert done["runs"]["written"] == 29


def test_a_trial_whose_run_is_gone_is_listed(kept, new):
    rec = kept.frontiers()[0]
    trial = next(t for t in rec["trials"] if t["state"] == "recorded")
    kept.docs()[trial["run"]][1].unlink()
    done = new.json("self", "import", "--from", kept.path)
    assert why(done, "trial", trial["trial"]) == [f"its run {trial['run']} is not in that folder as a finished run"]


@pytest.mark.parametrize("setting", [99, -1, None, "x"])
def test_a_trial_of_a_setting_the_frontier_does_not_have_is_listed(kept, new, setting):
    rec = kept.frontiers()[0]
    trial = next(t for t in rec["trials"] if t["state"] == "recorded")
    trial["setting"] = setting
    (kept.path / "frontiers" / f"{rec['frontier']}.json").write_text(json.dumps(rec))
    done = new.json("self", "import", "--from", kept.path)
    assert why(done, "trial", trial["trial"]) == ["it names a setting or a task that the frontier does not have"]
    assert "experiment" not in run_lines(new)[trial["run"]] and done["runs"]["written"] == 29


@pytest.mark.parametrize("folder, member", [("frontiers", "settings"), ("checks", "pairs"), ("screens", "edits")])
@pytest.mark.parametrize("value", [None, 3, "x", [3]])
def test_a_record_that_is_not_as_0_4_6_wrote_it_is_listed_and_its_runs_come_alone(kept, new, folder, member, value):
    file = sorted((kept.path / folder).glob("*_*.json"))[0]
    rec = json.loads(file.read_text())
    rec[member] = value
    file.write_text(json.dumps(rec))
    done = new.json("self", "import", "--from", kept.path)
    assert done["runs"] == {"written": 29, "unchanged": 0, "not_imported": 1}
    [said] = why(done, folder.removesuffix("s"), file.stem)
    assert said.startswith("it cannot be an experiment, and its runs are imported on their own: ")


# A check, a screen and a flow.


def test_a_check_is_an_experiment(old, new):
    new("self", "import", "--from", old.path)
    rec = old.record("checks")
    found = new.store.experiment(rec["check"])
    assert found.base == "base" and [c.name for c in found.candidates] == ["base", "cand"]
    assert {c.name: dict(c.parts) for c in found.candidates} == {
        "base": {"harness": "main"}, "cand": {"harness": "shorter prompt"}}
    assert (found.goal.kind, found.goal.accept_at, found.sure) == ("cost_per_accepted", 1, 0.9)
    mine = {i: x for i, x in run_lines(new).items() if x.get("experiment") == rec["check"]}
    assert {(x["arm"], x["pair"]): i for i, x in mine.items()} == {
        ("base", "c1#1"): "run_k_base_0", ("cand", "c1#1"): "run_k_cand_0",
        ("base", "c2#1"): "run_k_base_1", ("cand", "c2#1"): "run_k_cand_1",
        ("base", "c2#2"): "run_k_base_2", ("cand", "c2#2"): "run_k_cand_2"}
    assert {i: x["outcome"]["accepted"] for i, x in mine.items()} == {
        "run_k_base_0": True, "run_k_base_1": False, "run_k_base_2": False,
        "run_k_cand_0": True, "run_k_cand_1": True, "run_k_cand_2": True}


def test_a_screen_is_an_experiment_whose_parts_are_edits(old, new):
    new("self", "import", "--from", old.path)
    rec = old.record("screens")
    found = new.store.experiment(rec["screen"])
    parts = {c.name: dict(c.parts) for c in found.candidates}
    assert found.base == "base" and parts["base"] == {"tone": False, "tests": False}
    for name, held in parts.items():
        assert name == ("+".join(sorted(e for e, on in held.items() if on)) or "base")
    mine = {i: x for i, x in run_lines(new).items() if x.get("experiment") == rec["screen"]}
    docs = old.docs()
    for run, line in mine.items():
        on = docs[run][0]["run"]["ext"]["dev.loopmath.screen"]["on"]
        assert parts[line["arm"]] == {"tone": "tone" in on, "tests": "tests" in on}


def test_a_flow_is_an_experiment_when_its_folder_is_named(old, new):
    new("self", "import", "--from", old.path, "--flow", old.flow)
    found = new.store.experiment("lit-brief")
    assert found.base == "base" and [c.name for c in found.candidates] == ["base", "extract-sonnet"]
    assert {c.name: dict(c.parts) for c in found.candidates} == {
        "base": {"extract.model": "claude-opus-5-5"}, "extract-sonnet": {"extract.model": "claude-sonnet-5-5"}}
    assert sorted(j.id for j in found.judges) == ["j-astra", "j-claude", "person"]
    assert found.goal.kind == "cheapest_within_margin" and found.goal.margin == pytest.approx(0.1)
    assert {i for i, x in run_lines(new).items() if x.get("experiment") == "lit-brief"} == {"run_q0", "run_q1"}


def test_a_flow_whose_folder_is_not_named_has_its_runs_on_their_own(old, new):
    done = new.json("self", "import", "--from", old.path)
    assert "name the folder with --flow" in why(done, "flow", "lit-brief")[0]
    assert "experiment" not in run_lines(new)["run_q0"]
    again = new.json("self", "import", "--from", old.path, "--flow", old.flow)  # too late for those runs
    assert "an earlier import wrote it on its own" in alone(again, "run_q0")[0]
    assert again["runs"] == {"written": 0, "unchanged": 29, "not_imported": 1}
    assert [e["runs"] for e in again["experiments"] if e["experiment"] == "lit-brief"] == [0]


def test_a_run_of_another_version_of_the_flow_is_on_its_own(kept, new):
    kept.change("run_q0", lambda doc: doc["run"]["flow"].update(digest=doc["run"]["flow"]["digest"][:-4] + "0000"))
    done = new.json("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert "another version of flow lit-brief" in alone(done, "run_q0")[0]
    assert run_lines(new)["run_q1"]["experiment"] == "lit-brief"


def test_a_check_with_no_tasks_has_its_runs_on_their_own(kept, new):
    rec = kept.record("checks")
    for pair in rec["pairs"]:
        pair["task"] = None
    (kept.path / "checks" / f"{rec['check']}.json").write_text(json.dumps(rec))
    done = new.json("self", "import", "--from", kept.path)
    assert why(done, "check", rec["check"]) == [
        "it cannot be an experiment, and its runs are imported on their own: none of its pairs has a task yet"]
    assert "experiment" not in run_lines(new)["run_k_base_0"] and done["runs"]["written"] == 29


@pytest.mark.parametrize("scale, works", [("fraction", True), ("linear", False)])
def test_a_check_by_a_score_needs_the_range_of_the_score(tmp_path, new, scale, works):
    import make_old_home
    from loopmath.store.home import Store

    top = 1 if scale == "fraction" else 10
    scores = {arm: [{"score": v * top, "scale": scale, "name": "quality"} for v in (low, low + 0.25)]
              for arm, low in (("base", 0.25), ("cand", 0.5))}
    rec = make_old_home.check(Store(tmp_path / "old"), "q", rule="score:quality", tasks=("c1", "c2"), scores=scores,
                              settings={"objective": "gain"})
    done = new.json("self", "import", "--from", tmp_path / "old")
    if not works:
        assert "is not known to go from 0 to 1" in why(done, "check", rec)[0]
        return
    found = new.store.experiment(rec)
    assert (found.goal.kind, found.goal.score) == ("best_under_cost", "quality")
    shown = {r["id"]: r["quality"] for r in new.json("score", "show", "--experiment", rec)["runs"]}
    assert shown == pytest.approx({"run_q_base_0": 0.25, "run_q_base_1": 0.5, "run_q_cand_0": 0.5,
                                   "run_q_cand_1": 0.75})


def test_a_score_of_a_named_judge_is_read_from_the_document_alone(tmp_path, new):
    import make_old_home
    from loopmath.store.home import Store

    scores = {arm: [{"score": 0.5, "scale": "fraction", "name": "quality", "judge": "j1"}] for arm in ("base", "cand")}
    rec = make_old_home.check(Store(tmp_path / "old"), "q", rule="score:quality", tasks=("c1",), scores=scores,
                              settings={"objective": "gain"})
    new("self", "import", "--from", tmp_path / "old")
    assert [[(x["judge"], x["value"], x["used"]) for x in r["readings"]]
            for r in new.json("score", "show", "--experiment", rec)["runs"]] == [[("j1", 0.5, True)]] * 2


def test_two_arms_that_differ_in_nothing_have_no_parts(kept, new):
    rec = kept.record("checks")
    rec["cand"] = dict(rec["base"])
    (kept.path / "checks" / f"{rec['check']}.json").write_text(json.dumps(rec))
    new("self", "import", "--from", kept.path)
    assert [dict(c.parts) for c in new.store.experiment(rec["check"]).candidates] == [{}, {}]


# What is not imported.


def test_it_lists_what_it_did_not_import_and_why(old, new):
    done = new.json("self", "import", "--from", old.path, "--flow", old.flow)
    assert why(done, "run", "run_open") == ["it is open; finish it there and import again"]
    assert {i for item in done["not_imported"] if item["what"] in ("file", "folder") and item["why"] != CACHE
            for i in item["ids"]} == {"config.toml", "receipts/ (1)", "recs/ (1)", "spend.jsonl", "views/ (1)"}
    text = new("self", "import", "--from", old.path, "--flow", old.flow)
    assert "not imported:\n" in text and "run run_open: it is open" in text
    assert "runs: 0 written, 29 there already, 1 not imported" in text


def test_a_file_that_cannot_be_read_is_listed(kept, new):
    runs = kept.path / "runs"
    (runs / "zz_copy.ocp.json").write_bytes(kept.docs()["run_a"][1].read_bytes())
    (runs / "run_cut.ocp.json").write_text('{"run": ')
    (runs / "run_none.ocp.json").write_text("{}")
    (kept.path / "checks" / "chk_cut.json").write_text("[")
    (kept.path / "screens" / "scr_other.json").write_text('{"schema": "other"}')
    (kept.path / "unknown").write_text("x")
    done = new.json("self", "import", "--from", kept.path)
    assert "cannot be read" in why(done, "run", "run_cut")[0]
    assert why(done, "run", "run_none") == ["its file holds no run"]
    assert why(done, "run", "zz_copy") == ["another file holds run run_a too, and that one is imported"]
    assert "cannot be read" in why(done, "check", "chk_cut")[0]
    assert why(done, "screen", "scr_other") == ["its file is no loopmath.screen record"]
    assert why(done, "file", "unknown") == ["the import does not know it"]
    assert done["runs"]["written"] == 29


def test_a_document_that_cannot_be_read_back_is_listed(kept, new):
    kept.change("run_a", lambda doc: doc.update(attempts="many"))
    done = new.json("self", "import", "--from", kept.path)
    assert why(done, "run", "run_a")[0].startswith("the log cannot hold it: ")
    assert done["runs"] == {"written": 28, "unchanged": 0, "not_imported": 2}
    assert new.json("record", "check")["ok"] is True


def test_scores_that_came_late_are_in_the_document(kept, new):
    late = {"id": "sig_x", "kind": "score", "name": "quality", "value": 0.125, "scale": "fraction", "better": "higher",
            "source": {"kind": "judge", "ref": "j9"}, "observed_at": "2026-10-09T10:00:00-07:00", "tier": "reported"}
    (kept.path / "signals").mkdir(exist_ok=True)  # git keeps no empty folder
    (kept.path / "signals" / "run_a.jsonl").write_text(json.dumps(late) + "\n")
    new("self", "import", "--from", kept.path)
    assert ("j9", 0.125) in [(s["source"].get("ref"), s["value"])
                             for s in new.store.run("run_a")["run"]["signals"]]
    assert new.json("self", "import", "--from", kept.path)["runs"]["unchanged"] == 29


def test_an_experiment_of_that_id_in_the_log_is_kept(kept, new):
    ident = kept.record("checks")["check"]
    line, data = experiments.define_line({"id": ident, "tasks": {"ids": ["t"]}, "candidates": [{"name": "a"}],
                                          "scoring": [{"name": "quality", "scale": "fraction"}],
                                          "goal": {"kind": "best_under_cost", "score": "quality"}},
                                         at="2026-10-01T10:00:00Z", prices=prices.load(None))
    new.app.log.attach(data)
    new.app.log.append([line])
    done = new.json("self", "import", "--from", kept.path)
    assert "with another definition" in why(done, "check", ident)[0]
    assert "experiment" not in run_lines(new)["run_k_base_0"]
    assert done["runs"]["written"] == 29


def test_a_folder_that_is_no_old_home(tmp_path, kept, new):
    new("self", "import", "--from", tmp_path / "none", code=2)
    assert "there is no folder" in new.said.err
    (tmp_path / "empty").mkdir()
    new("self", "import", "--from", tmp_path / "empty", code=2)
    assert "is no root folder of loopmath 0.4" in new.said.err
    new("self", "import", "--from", kept.path, "--flow", tmp_path / "empty", code=1)
    assert not (new.home / "log").exists()
    assert new.json("self", "import", "--from", tmp_path / "none", code=2)["error"]


# What 0.4.6 said, or the reason why not (the review's findings).


def signal(ident, name, value, at, ref=None, **more):
    """A score of a document. With no `ref` nobody is named as its judge."""
    return {"id": ident, "kind": "score", "name": name, "value": value, "scale": "fraction", "better": "higher",
            "source": {"kind": "judge", **({"ref": ref} if ref else {})}, "observed_at": at, "tier": "reported", **more}


def by_score(kept, signals):
    """The check of a kept home, judged by the score `quality`. `signals` gives those of each run."""
    rec = kept.record("checks")
    rec["rule"] = "score:quality"
    rec["settings"]["objective"] = "gain"
    (kept.path / "checks" / f"{rec['check']}.json").write_text(json.dumps(rec))
    for pair in rec["pairs"]:
        for arm, run in pair["runs"].items():
            kept.change(run, lambda doc: doc["run"].update(signals=signals(arm, run)))
    return rec["check"]


def used(shell, experiment):
    """The value each run of an experiment is read with, by run."""
    runs = shell.json("score", "show", "--experiment", experiment)["runs"]
    return {r["id"]: [x["value"] for x in r["readings"] if x["used"]] for r in runs}


EARLY, LATE = "2026-10-08T09:00:00-07:00", "2026-10-30T09:00:00-07:00"


def fail(doc):
    """Every attempt of a document failed."""
    for attempt in doc["attempts"]:
        attempt["status"] = attempt["outcome"]["result"] = "failed"


def test_the_score_that_0_4_6_read_is_the_one_that_is_read(kept, new):
    check = by_score(kept, lambda arm, run: [signal("a", "quality", 0.1, EARLY, "j1"), signal("b", "quality", 0.9, LATE)])
    was = {run: compare.observe(doc, "score:quality").outcome for run, (doc, _) in kept.docs().items()
           if run.startswith("run_k_")}
    assert set(was.values()) == {0.9}
    new("self", "import", "--from", kept.path)
    assert used(new, check) == {run: [0.9] for run in was}


def test_one_run_is_read_by_its_judge_and_another_by_a_later_score(kept, new):
    check = by_score(kept, lambda arm, run: [signal("a", "quality", 0.1, EARLY, "j1"),
                                             signal("b", "quality", 0.9, LATE, "j1" if arm == "base" else None)])
    new("self", "import", "--from", kept.path)
    assert len(used(new, check)) == 6 and all(values == [0.9] for values in used(new, check).values())


def test_scores_that_would_be_read_in_another_way_come_as_one_value_for_each_run(kept, new):
    def signals(arm, run):  # `outcome` is the judge of a row's outcome too
        late = [signal("a", "quality", 0.1, LATE, "outcome"), signal("b", "quality", 0.9, "2026-10-31T09:00:00-07:00")]
        return late if run == "run_k_cand_0" else [signal("b", "quality", 0.9, LATE)]

    check = by_score(kept, signals)
    done = new.json("self", "import", "--from", kept.path)
    assert [e["runs"] for e in done["experiments"] if e["experiment"] == check] == [6]
    found = new.store.experiment(check)
    assert [(j.id, j.by) for j in found.judges] == [("as-read-by-loopmath-0.4", "program")]
    [define] = [x for x in new.app.log.snapshot().lines if x.get("kind") == "experiment" and x["experiment"] == check]
    assert b"the value that loopmath 0.4 read of it" in new.app.log.attached(*lines.named_files(define))
    for run in new.json("score", "show", "--experiment", check)["runs"]:
        assert run["quality"] == pytest.approx(0.9, abs=1e-9)
        assert [(x["judge"], x["value"]) for x in run["readings"] if x["used"]] == [("as-read-by-loopmath-0.4", 0.9)]
        assert len(new.store.run(run["id"])["run"]["signals"]) > 1  # what the judges gave is there, and not counted


@pytest.mark.parametrize("rule", ["accept", "score:quality"])
def test_a_failed_run_stays_failed_whatever_else_was_scored(kept, new, rule):
    check = by_score(kept, lambda arm, run: [signal("a", "quality", 0.5, EARLY)])
    rec = kept.record("checks")
    rec["rule"] = rule
    (kept.path / "checks" / f"{check}.json").write_text(json.dumps(rec))
    for run in ("run_k_base_0", "run_k_cand_1"):
        kept.change(run, lambda doc: (doc["run"].update(signals=[signal("o", "other", 0.4, LATE)]), fail(doc)))
    for run in kept.docs():
        if rule == "accept" and run.startswith("run_k_") and run not in ("run_k_base_0", "run_k_cand_1"):
            kept.change(run, lambda doc: doc["run"].update(signals=[
                {**signal("v", "accepted", "accept", EARLY), "kind": "verdict"}]))
    new("self", "import", "--from", kept.path)
    there = run_lines(new)
    for run in ("run_k_base_0", "run_k_cand_1"):
        assert there[run]["experiment"] == check and there[run]["status"] == "failed" and "outcome" not in there[run]
    assert {there[r]["status"] for r in there if r.startswith("run_k_") and r not in ("run_k_base_0", "run_k_cand_1")} == {
        "done"}
    shown = {r["id"]: r for r in new.json("score", "show", "--experiment", check)["runs"]}
    assert all(not shown[r]["readings"] for r in ("run_k_base_0", "run_k_cand_1") if r in shown)
    told = {c["name"]: c["own_runs"] for c in new.json("describe", "--experiment", check)["candidates"]}
    assert told == {"base": 2, "cand": 2}


def test_a_failed_run_that_was_scored_all_the_same_has_its_score(kept, new):
    check = by_score(kept, lambda arm, run: [signal("a", "quality", 0.5, EARLY)])
    kept.change("run_k_base_0", fail)
    assert compare.observe(kept.docs()["run_k_base_0"][0], "score:quality").outcome == 0.5
    new("self", "import", "--from", kept.path)
    assert run_lines(new)["run_k_base_0"]["status"] == "done" and used(new, check)["run_k_base_0"] == [0.5]


def test_a_failed_run_of_no_experiment_is_failed_whatever_was_scored(kept, new):
    kept.change("run_f", lambda doc: doc["run"].update(signals=[signal("o", "other", 0.4, LATE, "j1")]))
    new("self", "import", "--from", kept.path)
    assert run_lines(new)["run_f"]["status"] == "failed"


def test_a_run_of_a_flow_that_nobody_asked_for_is_not_said_to_be_asked_for(kept, new):
    (kept.flow / "plan.json").unlink()
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert all(run_lines(new)[run].get("chosen") is None for run in ("run_q0", "run_q1"))
    [base] = new.json("describe", "--experiment", "lit-brief")["candidates"]
    assert base["not_asked_runs"] == 2


@pytest.mark.parametrize("rule, objective", [("accept", "cost"), ("score:quality", "cost"), ("accept", "other")])
def test_a_screen_by_the_cost_of_a_run_is_no_experiment(kept, new, rule, objective):
    rec = kept.record("screens")
    rec["settings"]["objective"], rec["rule"] = objective, rule
    (kept.path / "screens" / f"{rec['screen']}.json").write_text(json.dumps(rec))
    done = new.json("self", "import", "--from", kept.path)
    assert f"its objective {objective!r} is none of the goals of an experiment" in why(done, "screen", rec["screen"])[0]
    assert "experiment" not in run_lines(new)["run_s_A_0"] and done["runs"]["written"] == 29


def flow_of(kept, change):
    """The flow folder of a kept home, changed, and its runs recorded for it as it then is."""
    from loopmath.ocp.canonical import flow_digest

    doc = json.loads((kept.flow / "flow.ocp.json").read_text())
    change(doc["flow"])
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    (kept.flow / "flow.ocp.json").write_text(json.dumps(doc))
    (kept.flow / "plan.json").unlink()
    for run in ("run_q0", "run_q1"):
        kept.change(run, lambda held: held["run"]["flow"].update(digest=doc["flow"]["digest"]))


def by_cost(f, **rule):
    """The flow asks for the lowest cost per accepted result."""
    f["objective"].pop("margin")
    f["objective"]["kind"] = "cost_per_accepted"
    f["acceptance_rule"].update(rule)


@pytest.mark.parametrize("change, said", [
    (lambda f: f.pop("judges"), "no judge gives the score 'quality' of its objective"),
    (lambda f: f["objective"].update(reference="other"), "it compares with 'other', and an experiment with its base"),
    (lambda f: f["acceptance_rule"]["score"].update(better="lower"), "a lower 'quality' is better for its rule")])
def test_a_flow_that_asks_what_no_experiment_can_is_none(kept, new, change, said):
    flow_of(kept, change)
    done = new.json("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert said in why(done, "flow", "lit-brief")[0] and "experiment" not in run_lines(new)["run_q0"]
    assert done["runs"]["written"] == 29


@pytest.mark.parametrize("judged", [True, False])
@pytest.mark.parametrize("verdict, accepted", [("accept", 1.0), ("reject", 0.0), (None, None)])
def test_a_flow_by_the_cost_per_accepted_result_has_the_results_its_rule_accepts(kept, new, judged, verdict, accepted):
    def change(f):
        by_cost(f, **({} if judged else {"score": None}))
        if not judged:
            f.pop("judges")
            f["acceptance_rule"].pop("score")

    flow_of(kept, change)
    for run in ("run_q0", "run_q1"):
        kept.change(run, lambda doc: doc["run"]["signals"].extend([] if verdict is None else [
            {**signal("v", "claims-check", verdict, LATE), "kind": "verdict"}]))
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    goal = new.store.experiment("lit-brief").goal
    assert (goal.kind, goal.score, goal.accept_at) == ("cost_per_accepted", "accepted", 1)
    assert used(new, "lit-brief") == {run: [] if accepted is None else [accepted] for run in ("run_q0", "run_q1")}


def test_a_flow_has_the_margin_of_its_plan(kept, new):
    plan = json.loads((kept.flow / "plan.json").read_text())
    (kept.flow / "plan.json").write_text(json.dumps({**plan, "margin": 0.05}))
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert new.store.experiment("lit-brief").goal.margin == pytest.approx(0.05)


# Nothing is left behind, and nothing is written over.


def docs(shell):
    folder = shell.home / "log" / "docs"
    return {p.stem for p in folder.iterdir()} if folder.is_dir() else set()


def named(shell):
    return {sha for line in shell.app.log.snapshot().lines for sha in lines.named_files(line)}


def test_a_run_the_log_refuses_leaves_no_document(kept, new, tmp_path, capsys):
    first = Shell(tmp_path / "first", capsys)
    first("self", "import", "--from", kept.path)
    check = kept.record("checks")["check"]
    ident = next(x["id"] for x in first.app.log.snapshot().lines
                 if x.get("kind") == "experiment" and x["experiment"] == check)
    kept.change("run_a", lambda doc: doc["run"].update(id=ident))
    done = new.json("self", "import", "--from", kept.path)
    assert "the log refuses it" in why(done, "run", ident)[0]
    assert docs(new) == named(new) and done["runs"] == {"written": 28, "unchanged": 0, "not_imported": 2}


def test_a_log_that_cannot_be_read_gets_nothing(kept, tmp_path, new):
    new("self", "import", "--from", kept.path, "--log", tmp_path / "one", "--log", tmp_path / "none", code=1)
    assert not (tmp_path / "one" / "docs").exists()


@pytest.mark.parametrize("member, value", [("attempts", 1), ("run.signals", 3), ("run.ext", 3), ("run.task", 4),
                                           ("events", 1)])
def test_a_run_that_is_no_document_stops_no_other(kept, new, member, value):
    others = set(kept.docs()) - {"run_b"}

    def change(doc):
        at, _, name = member.rpartition(".")
        (doc[at] if at else doc)[name] = value

    kept.change("run_b", change)
    done = new.json("self", "import", "--from", kept.path)
    assert why(done, "run", "run_b")[0].startswith("the log cannot hold it: ")
    assert done["runs"] == {"written": 28, "unchanged": 0, "not_imported": 2}
    assert set(run_lines(new)) == others and docs(new) == named(new)


def test_a_run_the_log_has_in_another_experiment_is_listed_and_not_counted(kept, new, tmp_path, capsys):
    first = Shell(tmp_path / "first", capsys)
    first("self", "import", "--from", kept.path)
    line = {**run_lines(first)["run_k_base_0"], "experiment": "another"}
    new.app.log.attach(first.app.log.attached(line["document"]["sha256"]))
    assert new.app.log.append([line]).ok
    done = new.json("self", "import", "--from", kept.path)
    check = kept.record("checks")["check"]
    assert [e["runs"] for e in done["experiments"] if e["experiment"] == check] == [5]
    assert why(done, "run", "run_k_base_0") == [
        "the log has it in experiment 'another', so it cannot be in check " + check + " as it was: a run has one line"]
    assert done["runs"] == {"written": 28, "unchanged": 0, "not_imported": 2}


def test_a_run_the_log_has_under_another_key_is_listed_and_not_counted(kept, new, tmp_path, capsys):
    first = Shell(tmp_path / "first", capsys)
    first("self", "import", "--from", kept.path)
    defines = [x for x in first.app.log.snapshot().lines if x.get("kind") == "experiment"]
    line = {**run_lines(first)["run_k_base_0"], "arm": "cand"}
    for sha in [line["document"]["sha256"], *(s for d in defines for s in lines.named_files(d))]:
        new.app.log.attach(first.app.log.attached(sha))
    assert new.app.log.append([*defines, line]).ok
    done = new.json("self", "import", "--from", kept.path)
    check = kept.record("checks")["check"]
    assert "under another candidate, task or block" in why(done, "run", "run_k_base_0")[0]
    assert [e["runs"] for e in done["experiments"] if e["experiment"] == check] == [5]


def test_every_score_that_is_not_imported_is_listed(kept, new):
    folder = kept.path / "signals"
    folder.mkdir(exist_ok=True)
    one = json.dumps(signal("late", "quality", 0.5, LATE, "j1"))
    (folder / "run_gone.jsonl").write_text(one + "\n")
    (folder / "run_open.jsonl").write_text(one + "\n")
    (folder / "run_a.jsonl").write_text(one + '\n{"id": "torn", "ki\n3\n')
    done = new.json("self", "import", "--from", kept.path)
    assert why(done, "signals", "run_gone") == ["there is no run of that name in that folder to hold its scores"]
    assert why(done, "signals", "run_open") == ["its run is not imported, so its scores are not either"]
    assert why(done, "signals", "run_a line 2") and why(done, "signals", "run_a line 3")
    assert [s["id"] for s in new.store.run("run_a")["run"]["signals"] if s["kind"] == "score"] == ["late"]
    assert done["runs"] == {"written": 29, "unchanged": 0, "not_imported": 1}  # the open run
    assert "runs: 0 written, 29 there already, 1 not imported" in new("self", "import", "--from", kept.path)


# The old home may be the new one, and it does not change.


class Cut(Exception):
    """The machine went off."""


@pytest.fixture
def own(kept):
    """A kept home with the files that the new program has in its root folder too."""
    (kept.path / "lock").write_text("")
    (kept.path / "cache").mkdir()
    (kept.path / "cache" / "update.json").write_text('{"latest": "0.4.6"}')
    return kept


def added(before, home):
    """The top folders of what is new in a home, when every file that was there is as it was."""
    after = files(home)
    assert {name: after.get(name) for name in before} == before
    return {name.split("/")[0] for name in after if name not in before}


def test_an_import_into_the_old_home_adds_a_log_and_a_store_alone(own, capsys):
    before = files(own.path)
    shell = Shell(own.path, capsys)
    shell("self", "import", "--from", own.path)
    assert added(before, own.path) == {"log"}
    shell("self", "import", "--from", own.path)
    shell("self", "rebuild")
    shell("describe")
    assert added(before, own.path) == {"log", "store"}


@pytest.mark.parametrize("calls", [1, 5, 20])
@pytest.mark.parametrize("method", ["attach", "append"])
def test_an_import_into_the_old_home_that_fails_half_way_changes_no_file(own, capsys, monkeypatch, method, calls):
    from loopmath.log import FolderLog

    real, seen = getattr(FolderLog, method), []

    def broken(self, *given, **more):
        seen.append(1)
        if len(seen) >= calls:
            raise OSError(28, "No space left on device")
        return real(self, *given, **more)

    before = files(own.path)
    monkeypatch.setattr(FolderLog, method, broken)
    shell = Shell(own.path, capsys)
    if method == "append" and calls > 1:  # there is one append
        shell("self", "import", "--from", own.path)
    else:
        shell("self", "import", "--from", own.path, code=1)
    assert added(before, own.path) <= {"log"}
    monkeypatch.setattr(FolderLog, method, real)
    done = Shell(own.path, capsys).json("self", "import", "--from", own.path)
    assert done["runs"]["written"] + done["runs"]["unchanged"] == 29
    assert added(before, own.path) == {"log"} and docs(shell) == named(shell)


@pytest.mark.parametrize("place", ["", "runs", "other/log", "log/inner"])
def test_a_log_elsewhere_inside_the_old_home_is_refused(own, new, place):
    before = files(own.path)
    new("self", "import", "--from", own.path, "--log", own.path / place, code=1)
    assert f"use {own.path / 'log'}, or a folder outside it, with --log" in new.said.err
    assert files(own.path) == before and not (own.path / "other").exists()
    assert new.json("self", "import", "--from", own.path, "--log", own.path / place, code=1)["error"]


def test_a_new_home_inside_the_old_one_is_refused(own, capsys):
    before = files(own.path)
    Shell(own.path / "new", capsys)("self", "import", "--from", own.path, code=1)
    assert files(own.path) == before and not (own.path / "new").exists()


def test_the_log_folder_of_the_old_home_may_be_named(own, new):
    before = files(own.path)
    new("self", "import", "--from", own.path, "--log", own.path / "log")
    assert added(before, own.path) == {"log"}


# The score of a run, after the judge fit, is the one that 0.4.6 read (the review's second round).


def qualities(shell, experiment):
    """The quality of each run of an experiment, as `score show` gives it."""
    return {r["id"]: r["quality"] for r in shell.json("score", "show", "--experiment", experiment)["runs"]}


def outcomes(kept, runs, rule):
    """What the reader of a check gives of each run: one fit of the judges for both arms."""
    seen = compare._observations([kept.docs()[run][0] for run in runs], rule, None, None)
    return {o.run: o.outcome for o in seen}


def same_scores(told, was):
    assert told == {run: None if value is None else pytest.approx(value, abs=1e-9) for run, value in was.items()}


def as_flow_runs(kept, runs, scores):
    """Runs of a flow that judges the score `quality`, with the scores that each judge gave."""
    like = kept.docs()["run_q0"][0]
    for run in runs:
        kept.change(run, lambda doc: (
            doc["producer"]["capabilities"].update(flow=True), doc.update(ocp="0.4"), doc["run"].update(
                {name: like["run"][name] for name in ("flow", "configuration", "acceptance_rule")},
                signals=[signal(f"sig_{judge}", "quality", value, LATE, judge)
                         for judge, value in scores(run).items()])))


def a_judge_for_each_arm(arm, run):
    value, judge = (0.1, "judge-a") if arm == "base" else (0.9, "judge-b")
    return [signal("a", "quality", value, LATE, judge)]


def test_a_check_with_a_judge_for_each_arm_keeps_its_gain(kept, new):
    check = by_score(kept, a_judge_for_each_arm)
    was = outcomes(kept, [f"run_k_{arm}_{i}" for arm in ("base", "cand") for i in range(3)], "score:quality")
    assert was == {run: 0.1 if "base" in run else 0.9 for run in was} and len(was) == 6
    done = new.json("self", "import", "--from", kept.path)
    same_scores(qualities(new, check), was)
    assert [e["runs"] for e in done["experiments"] if e["experiment"] == check] == [6]


def test_a_check_of_flow_runs_keeps_what_one_fit_for_both_arms_gave(kept, new):
    runs = [f"run_k_{arm}_{i}" for arm in ("base", "cand") for i in range(3)]
    check = by_score(kept, lambda arm, run: [])
    as_flow_runs(kept, runs, lambda run: {"j-claude": 0.3 + 0.1 * int(run[-1]),
                                          **({"j-astra": 0.8} if "cand" in run else {})})
    was = outcomes(kept, runs, "score:quality")
    new("self", "import", "--from", kept.path)
    same_scores(qualities(new, check), was)


def test_the_fit_of_a_check_is_on_all_the_runs_that_it_read(kept, new):
    runs = [f"run_k_{arm}_{i}" for arm in ("base", "cand") for i in range(3)]
    check = by_score(kept, lambda arm, run: [])
    as_flow_runs(kept, runs, lambda run: {"j-claude": 0.3 + 0.2 * int(run[-1]),
                                          **({"j-astra": 0.9} if "cand" in run else {})})
    rec = kept.record("checks")
    rec["pairs"][2]["task"] = None  # so its runs are in no pair of the experiment
    (kept.path / "checks" / f"{check}.json").write_text(json.dumps(rec))
    rest = [run for run in runs if run not in rec["pairs"][2]["runs"].values()]
    all_of_them, alone_fit = outcomes(kept, runs, "score:quality"), outcomes(kept, rest, "score:quality")
    assert len(rest) == 4 and any(abs(all_of_them[run] - alone_fit[run]) > 1e-3 for run in rest)
    new("self", "import", "--from", kept.path)
    same_scores(qualities(new, check), {run: all_of_them[run] for run in rest})


def away(kept, run):
    """The file of a run, moved away and back, as if the run had finished later."""
    file = kept.docs()[run][1]
    file.rename(kept.path.parent / file.name)
    return lambda: (kept.path.parent / file.name).rename(file)


@pytest.mark.parametrize("way", ["accepted", "one value"])
def test_a_run_that_finished_later_joins_its_experiment(kept, new, way):
    check = kept.record("checks")["check"]
    if way == "one value":
        by_score(kept, a_judge_for_each_arm)
    back = away(kept, "run_k_cand_2")
    first = new.json("self", "import", "--from", kept.path)
    assert [e["runs"] for e in first["experiments"] if e["experiment"] == check] == [5]
    back()
    again = new.json("self", "import", "--from", kept.path)
    assert again["runs"]["written"] == 1 and alone(again, "run_k_cand_2") == []
    assert [(e["runs"], e["status"]) for e in again["experiments"] if e["experiment"] == check] == [(6, "unchanged")]
    was = outcomes(kept, [f"run_k_{arm}_{i}" for arm in ("base", "cand") for i in range(3)],
                   "accept" if way == "accepted" else "score:quality")
    same_scores(qualities(new, check), {run: float(value) for run, value in was.items()})


def test_a_run_that_finished_later_and_would_move_the_scores_is_on_its_own(kept, new):
    back = away(kept, "run_q1")
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert sorted(j.id for j in new.store.experiment("lit-brief").judges) == ["j-astra", "j-claude", "person"]
    was = qualities(new, "lit-brief")
    assert list(was) == ["run_q0"]
    back()
    doc, file = kept.docs()["run_q0"]  # one more, of an arm that the folder does not have, and 0.4.6 fits it too
    doc["run"].update(id="run_q2", signals=[signal("sig_x", "quality", 0.1, LATE, "j-claude"),
                                            signal("sig_y", "quality", 0.9, LATE, "j-astra")])
    doc["run"]["flow"].update(arm="another")
    (file.parent / "run_q2.ocp.json").write_text(json.dumps(doc), "utf-8")
    assert flow_reads(kept)["run_q0"] != pytest.approx(was["run_q0"], abs=1e-6)
    for wrote, said in ((2, "with it in flow lit-brief, run run_q0 would have the score"),
                        (0, "an earlier import wrote it on its own")):
        again = new.json("self", "import", "--from", kept.path, "--flow", kept.flow)
        assert again["runs"]["written"] == wrote and qualities(new, "lit-brief") == was
        assert "experiment" not in run_lines(new)["run_q1"]
        assert said in alone(again, "run_q1")[0]
        assert "another" in alone(again, "run_q2")[0]
        assert [(e["runs"], e["status"]) for e in again["experiments"] if e["experiment"] == "lit-brief"] == [
            (1, "unchanged")]


@pytest.mark.parametrize("which", ["check", "screen", "flow"])
def test_one_value_for_each_run_is_imported_once(kept, new, which):
    if which == "check":
        of = by_score(kept, a_judge_for_each_arm)
    elif which == "screen":
        rec = kept.record("screens")
        of, rec["rule"], rec["settings"]["objective"] = rec["screen"], "score:quality", "gain"
        (kept.path / "screens" / f"{of}.json").write_text(json.dumps(rec))
        runs = [pair["runs"][arm] for pair in rec["pairs"] for arm in ("A", "B")]
        as_flow_runs(kept, runs, lambda run: {"j-claude": 0.15} if runs.index(run) % 2 else {"j-astra": 0.85})
    else:
        of = "lit-brief"
        flow_of(kept, lambda f: f["judges"][1].update(score="style"))
        for run in ("run_q0", "run_q1"):
            kept.change(run, lambda doc: doc["run"].update(signals=[
                signal("sig_a", "quality", 0.9, LATE, "j-claude"), signal("sig_b", "style", 0.1, LATE, "j-astra")]))
    given = ("self", "import", "--from", kept.path, "--flow", kept.flow)
    first = new.json(*given)
    assert [j.id for j in new.store.experiment(of).judges] == ["as-read-by-loopmath-0.4"]
    log = [(new.home / "log", files(new.home / "log"))]
    again = new.json(*given)
    assert again["runs"]["written"] == 0 and {e["status"] for e in again["experiments"]} == {"unchanged"}
    assert [e["runs"] for e in again["experiments"]] == [e["runs"] for e in first["experiments"]]
    assert again["not_imported"] == first["not_imported"] and again["on_their_own"] == first["on_their_own"]
    assert all(files(folder) == held for folder, held in log)


@pytest.mark.parametrize("rule", ["score:quality", "quality>=0.5"])
def test_a_screen_keeps_what_each_run_gave_alone(kept, new, rule):
    rec = kept.record("screens")
    rec["rule"], rec["settings"]["objective"] = rule, "gain"
    (kept.path / "screens" / f"{rec['screen']}.json").write_text(json.dumps(rec))
    runs = [pair["runs"][arm] for pair in rec["pairs"] for arm in ("A", "B")]
    assert len(runs) == 8

    def scores(run):
        if runs.index(run) < 4:
            return {"j-claude": 0.15, "j-astra": 0.85}
        return {"j-claude": 0.15} if "_A_" in run else {"j-astra": 0.85}

    as_flow_runs(kept, runs, scores)
    was = {run: compare.observe(kept.docs()[run][0], rule).outcome for run in runs}
    if rule == "score:quality":
        assert sorted(was.values()) == pytest.approx([0.15] * 2 + [0.5] * 4 + [0.85] * 2, abs=1e-3)
    else:
        assert [was[run] for run in runs[4:]] == [False, True, False, True]
    new("self", "import", "--from", kept.path)
    same_scores(qualities(new, rec["screen"]), {run: float(value) for run, value in was.items()})


def flow_reads(kept):
    """What 0.4.6 gives as the quality of each run of the flow in the folder."""
    from loopmath import flows
    from loopmath.flows import plan as flow_plan

    folder = flows.load(kept.flow)
    found = flow_plan.flow_runs(folder, [doc for doc, _ in kept.docs().values()])
    return {run: value for run, (value, _) in flow_plan.quality_and_fit(folder.flow, found, None, None)[0].items()}


def test_a_flow_keeps_what_a_judge_of_another_score_added(kept, new):
    flow_of(kept, lambda f: f["judges"][1].update(score="style"))
    for run in ("run_q0", "run_q1"):
        kept.change(run, lambda doc: doc["run"].update(signals=[
            signal("sig_a", "quality", 0.9, LATE, "j-claude"), signal("sig_b", "style", 0.1, LATE, "j-astra")]))
    was = flow_reads(kept)
    assert was == {run: pytest.approx(0.5, abs=1e-3) for run in ("run_q0", "run_q1")}
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    same_scores(qualities(new, "lit-brief"), was)


def test_a_flow_with_a_score_on_a_scale_of_its_own_is_kept(kept, new):
    def change(doc):
        for s in doc["run"]["signals"]:
            s.update(scale="linear", value=s["value"] * 10, ext={"dev.loopmath.judge": {"range": [0, 10]}})

    kept.change("run_q0", change)
    was = flow_reads(kept)
    assert was == {run: pytest.approx(0.75, abs=1e-3) for run in ("run_q0", "run_q1")}
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    same_scores(qualities(new, "lit-brief"), was)


def test_a_flow_on_a_range_keeps_its_quality_on_that_range(kept, new):
    def change(f):
        f["judges"] = f["judges"][:2]
        for judge in f["judges"]:
            judge.update(scale="linear", range=[0, 10])
        f["judges"][1].update(score="style")

    flow_of(kept, change)
    for run, value in (("run_q0", 9.0), ("run_q1", 4.0)):
        kept.change(run, lambda doc: doc["run"].update(signals=[
            signal("sig_a", "quality", value, LATE, "j-claude", scale="linear"),
            signal("sig_b", "style", 1.0, LATE, "j-astra", scale="linear")]))
    was = flow_reads(kept)
    assert all(value is not None and 0.1 < value < 0.9 for value in was.values()) and len(set(was.values())) == 2
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    same_scores(qualities(new, "lit-brief"), was)


def test_a_flow_whose_score_is_outside_its_range_has_its_runs_on_their_own(kept, new):
    given = {"run_q0": {"j-claude": 1.0, "j-astra": 0.2}, "run_q1": {"j-astra": 1.0}}
    for run, scores in given.items():
        kept.change(run, lambda doc: doc["run"].update(signals=[
            signal(f"sig_{judge}", "quality", value, LATE, judge) for judge, value in scores.items()]))
    was = flow_reads(kept)
    assert was["run_q1"] > 1.01
    for wrote in (29, 0):
        done = new.json("self", "import", "--from", kept.path, "--flow", kept.flow)
        assert done["runs"]["written"] == wrote
        assert why(done, "flow", "lit-brief") == [
            "it cannot be an experiment, and its runs are imported on their own: run run_q1 would have the score 1, "
            f"and loopmath 0.4 read the score {was['run_q1']:.10g} on 0 to 1"]
        assert all("experiment" not in run_lines(new)[run] for run in given)
        assert new.app.log.snapshot().of(["experiment"]) and "lit-brief" not in {
            line["experiment"] for line in new.app.log.snapshot().of(["experiment"])}


def test_the_judges_of_a_flow_are_kept_where_they_give_its_scores(kept, new):
    was = flow_reads(kept)
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    same_scores(qualities(new, "lit-brief"), was)
    assert {j.id for j in new.store.experiment("lit-brief").judges} == {"j-claude", "j-astra", "person"}


class Other:
    """A scorer of another kind: `change` is what it makes of the mean of a run's readings."""

    def __init__(self, change):
        self.change = change

    def score(self, given):
        from loopmath.contracts.interfaces import ScoreResult

        by_run = {}
        for reading in given.readings:
            by_run.setdefault(reading["run"], []).append(reading)
        return ScoreResult({run: (self.change(sum(r["value"] for r in found) / len(found), found), 0.1)
                            for run, found in by_run.items()}, judges={})


def test_the_scorer_of_the_application_is_the_one_that_is_asked(kept, tmp_path, capsys):
    mean = Shell(tmp_path / "mean", capsys, scorer=lambda: Other(lambda value, found: value))
    check = by_score(kept, a_judge_for_each_arm)
    mean("self", "import", "--from", kept.path)  # with the means, each judge's own readings give what 0.4.6 read
    assert {j.id for j in mean.store.experiment(check).judges} == {"judge-a", "judge-b"}
    same_scores(qualities(mean, check), {f"run_k_{arm}_{i}": value for arm, value in (("base", 0.1), ("cand", 0.9))
                                         for i in range(3)})


def test_no_experiment_is_imported_when_a_scorer_would_give_its_runs_another_score(kept, tmp_path, capsys):
    half = Shell(tmp_path / "half", capsys, scorer=lambda: Other(lambda value, found: value / 2))
    for wrote in (29, 0):
        done = half.json("self", "import", "--from", kept.path, "--flow", kept.flow)
        assert done["runs"]["written"] == wrote and done["experiments"] == []
        assert half.app.log.snapshot().of(["experiment"]) == [] and all(
            "experiment" not in line for line in run_lines(half).values())
        check = kept.record("checks")["check"]
        assert "would have the score 0.5, and loopmath 0.4 read the score 1 on 0 to 1, and 3 more differ" in why(
            done, "check", check)[0]


def test_what_it_compares_is_what_score_show_gives(old, tmp_path, capsys):
    from loopmath.contracts import pipeline
    from loopmath.score import JudgeScorer
    from loopmath.selfcmd import scores

    class Heard(JudgeScorer):
        def score(self, given):
            heard.append(given)
            return super().score(given)

    heard = []
    shell = Shell(tmp_path / "heard", capsys, scorer=Heard)
    done = shell.json("self", "import", "--from", old.path, "--flow", old.flow)
    log, table = shell.app.log, prices.load(shell.app.prices)
    assert len(done["experiments"]) == 5
    for one in done["experiments"]:
        heard.clear()
        told = scores.qualities(log.snapshot().lines, log.attached, table, one["experiment"], shell.app.scorer)
        look = pipeline.look(shell.app, one["experiment"])
        assert told == {run: value for run, (value, _) in look.scores.quality.items()}
        assert heard[0] == heard[1] and len(heard) == 2


def no_dollars(kept, rec):
    """The runs of a check, with no dollars; gives those of each arm."""
    arms = {"base": [], "cand": []}
    for pair in rec["pairs"]:
        for arm, run in pair["runs"].items():
            kept.change(run, lambda doc: [attempt.pop("cost", None) for attempt in doc["attempts"]])
            arms[arm].append(kept.docs()[run][0])
    return arms


def settings_of(kept, **settings):
    """The check of a kept home, with some of its settings changed, or taken out with None."""
    rec = kept.record("checks")
    rec["settings"] = {k: v for k, v in {**rec["settings"], **settings}.items() if v is not None}
    (kept.path / "checks" / f"{rec['check']}.json").write_text(json.dumps(rec))
    return rec


@pytest.mark.parametrize("objective, dollars, goal", [
    (None, True, "cost_per_accepted"), (None, False, "best_under_cost"), ("gain", False, "best_under_cost"),
    ("cpar", True, "cost_per_accepted"), ("cpar", False, "cost_per_accepted")])
def test_a_check_has_the_goal_that_0_4_6_took_on_its_runs(kept, new, objective, dollars, goal):
    rec = settings_of(kept, objective=objective)
    arms = no_dollars(kept, rec) if not dollars else {arm: [kept.docs()[pair["runs"][arm]][0] for pair in rec["pairs"]]
                                                      for arm in ("base", "cand")}
    if (objective, dollars) != ("cpar", False):  # 0.4.6 gave no answer then, since that was asked for by name
        took = compare.paired(arms["base"], arms["cand"], rule=rec["rule"], objective=objective, lookahead=False)
        assert {"gain": "best_under_cost", "cpar": "cost_per_accepted"}[took.objective] == goal
    new("self", "import", "--from", kept.path)
    found = new.store.experiment(rec["check"]).goal
    assert (found.kind, found.score) == (goal, "accepted")


def test_a_check_of_which_0_4_6_gave_no_answer_has_its_runs_on_their_own(kept, new):
    rec = settings_of(kept, objective=None, budget_usd=5.0)
    no_dollars(kept, rec)
    done = new.json("self", "import", "--from", kept.path)
    assert "loopmath 0.4 gave no answer on its runs: budget_usd needs every run's dollar cost" in why(
        done, "check", rec["check"])[0]
    assert "experiment" not in run_lines(new)["run_k_base_0"] and done["runs"]["written"] == 29


PLAN = "pln_lit-brief_0001"
PAIR = f"{PLAN}.single-extract-sonnet.001"
MEMBERS = (f"run_{PAIR}.a", f"run_{PAIR}.b")


def as_planned(kept, run, at, **changes):
    """A run of the flow that becomes a member of the first pair of its plan, with some of it changed."""
    doc, file = kept.docs()[run]
    held = json.loads((kept.flow / "flow.ocp.json").read_text())["flow"]["inputs"]["holdout"]
    said = {"id": MEMBERS[at], "plan": PLAN, "arm": ("extract-sonnet", "base")[at], "split": "holdout", "task": held[0],
            "slate": f"slt_{PAIR}", "members": list(MEMBERS), **changes}
    doc["run"]["id"] = said["id"]
    flow = {**doc["run"]["flow"], "plan": said["plan"], "arm": said["arm"], "split": said["split"]}
    doc["run"]["flow"] = {name: value for name, value in flow.items() if value is not None}
    doc["run"]["task"]["id"] = said["task"]
    doc["run"]["slate"] = {"id": said["slate"], "members": said["members"]}
    doc["run"]["configuration"].pop("id")
    doc["producer"]["capabilities"].update(slate=True)
    file.write_text(json.dumps(doc), "utf-8")
    return said["id"]


def asked_for(shell, run):
    return run_lines(shell)[run].get("chosen")


def test_a_run_that_the_plan_names_was_asked_for(kept, new):
    runs = [as_planned(kept, f"run_q{i}", i) for i in (0, 1)]
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert runs == list(MEMBERS)
    assert [asked_for(new, run) for run in runs] == [{"by": "plan", "p": None, "predicted": None}] * 2
    assert [run_lines(new)[run]["pair"] for run in runs] == [f"slt_{PAIR}"] * 2
    told = {c["name"]: (c["own_runs"], c["not_asked_runs"])
            for c in new.json("describe", "--experiment", "lit-brief")["candidates"]}
    assert told == {"base": (1, 0), "extract-sonnet": (1, 0)}


def test_one_run_of_a_pair_of_the_plan_was_asked_for_before_the_other_is_there(kept, new):
    run = as_planned(kept, "run_q0", 1)
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert asked_for(new, run)["by"] == "plan" and asked_for(new, "run_q1") is None


@pytest.mark.parametrize("changes", [
    {"id": "run_other", "members": [MEMBERS[0], "run_other"]}, {"id": MEMBERS[0]}, {"plan": "pln_lit-brief_0002"},
    {"plan": None}, {"split": "train"},
    {"arm": "extract-sonnet"}, {"slate": "slt_other"}, {"members": [MEMBERS[1], "run_other"]}, {"task": "q01"}])
def test_a_run_that_is_not_what_the_plan_asked_for_was_not_asked_for(kept, new, changes):
    run = as_planned(kept, "run_q0", 1, **changes)
    done = new.json("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert run_lines(new)[run]["experiment"] == "lit-brief", alone(done, run)
    assert asked_for(new, run) is None


def test_a_slate_that_no_plan_made_is_no_request(kept, new):
    run = as_planned(kept, "run_q0", 1, plan=None, id="run_q0", slate="slt_mine", members=["run_q0", "run_q1"])
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert asked_for(new, run) is None and run_lines(new)[run]["pair"] == "slt_mine"


def test_a_plan_asked_only_for_the_runs_it_names(kept, new):
    plan = json.loads((kept.flow / "plan.json").read_text())["id"]
    for run in ("run_q0", "run_q1"):
        kept.change(run, lambda doc: doc["run"]["flow"].update(plan=plan))
    new("self", "import", "--from", kept.path, "--flow", kept.flow)
    assert all("chosen" not in run_lines(new)[run] for run in ("run_q0", "run_q1"))
    told = {c["name"]: (c["own_runs"], c["not_asked_runs"])
            for c in new.json("describe", "--experiment", "lit-brief")["candidates"]}
    assert told["base"] == (2, 2)


def with_one_run(kept, new, first, change):
    """A log that has a check and one of its runs already, with the line of that run changed. Gives the import into it
    and the check."""
    first("self", "import", "--from", kept.path)
    check = kept.record("checks")["check"]
    [define] = [x for x in first.app.log.snapshot().lines if x.get("kind") == "experiment" and x["experiment"] == check]
    line = json.loads(json.dumps(run_lines(first)["run_k_base_0"]))
    change(line)
    for sha in [line["document"]["sha256"], *lines.named_files(define)]:
        new.app.log.attach(first.app.log.attached(sha))
    assert new.app.log.append([define, line]).ok
    return new.json("self", "import", "--from", kept.path), check


@pytest.mark.parametrize("change", [
    lambda line: line.update(ext={"org.example.note": {"seen": True}}),
    lambda line: line.update(tool={"name": "another"}),
    lambda line: line.update(harness="h", agent="a"),
    lambda line: line["outcome"].update(observed_at="2026-10-08T10:00:00-07:00"),
    lambda line: line["chosen"].pop("p"),
    lambda line: line.pop("status")])
def test_a_run_the_log_has_with_more_said_of_it_is_the_same_run(kept, new, tmp_path, capsys, change):
    done, check = with_one_run(kept, new, Shell(tmp_path / "first", capsys), change)
    assert [e["runs"] for e in done["experiments"] if e["experiment"] == check] == [6]
    assert why(done, "run", "run_k_base_0") == [] and done["runs"] == {"written": 28, "unchanged": 1, "not_imported": 1}
    shown = {r["id"]: r["used"] for r in new.json("score", "show", "--experiment", check)["runs"]}
    assert len(shown) == 6 and shown["run_k_base_0"] is True


@pytest.mark.parametrize("change, differs", [
    (lambda line: line["outcome"].update(accepted=False), "outcome.accepted"),
    (lambda line: line["outcome"].update(by="another"), "outcome.by"),
    (lambda line: line.update(status="failed"), "status"),
    (lambda line: line.update(cost={"usd": 2.0}), "cost.usd"),
    (lambda line: line.update(cost={"tokens": {"input": 10, "output": 5}}), "cost.tokens"),
    (lambda line: line.pop("chosen"), "chosen.by"),
    (lambda line: line["chosen"].update(predicted=0.5), "chosen.predicted")])
def test_a_run_the_log_has_with_something_else_said_of_it_is_listed(kept, new, tmp_path, capsys, change, differs):
    done, check = with_one_run(kept, new, Shell(tmp_path / "first", capsys), change)
    assert [e["runs"] for e in done["experiments"] if e["experiment"] == check] == [5]
    assert why(done, "run", "run_k_base_0") == [
        f"the log has it with another {differs}, so it cannot be in check {check} as it was: a run has one line"]
    assert done["runs"] == {"written": 28, "unchanged": 0, "not_imported": 2}


def test_tokens_beside_the_dollars_of_a_run_are_no_other_cost():
    from loopmath.selfcmd import importer

    line = {"schema": "loopmath.harness-run/1", "id": "r", "experiment": "e", "arm": "a", "task_id": "t"}
    paid = {**line, "cost": {"usd": 2.0}}
    assert importer._other({**line, "cost": {"usd": 2.0, "tokens": {"input": 1, "output": 1}}}, paid) is None
    assert importer._other({**line, "cost": {"tokens": {"input": 1, "output": 1}}}, paid) == (
        "with another cost.usd, cost.tokens")
    assert importer._other({**line, "cost": {"usd": 2.0, "complete": False}}, paid) == "with another cost.complete"
