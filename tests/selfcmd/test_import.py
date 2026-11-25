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
    assert done["runs"] == {"written": 29, "unchanged": 0, "not_imported": 0}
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
            assert shown[run]["quality"] == pytest.approx(float(was.outcome), abs=0.01)
            seen += 1
        told = new.json("describe", "--experiment", ident)
        for candidate in told["candidates"]:
            arm = [line for line in mine.values() if line["arm"] == candidate["name"]]
            assert candidate["own_runs"] == candidate["priced_runs"] == len(arm)
    assert seen == 22
    shown = {r["id"]: r for r in new.json("score", "show", "--experiment", "lit-brief")["runs"]}
    assert {run: sorted((x["judge"], x["value"]) for x in r["readings"]) for run, r in shown.items()} == {
        run: [("j-astra", 0.7), ("j-claude", 0.8)] for run in ("run_q0", "run_q1")}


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
    assert again["runs"] == {"written": 0, "unchanged": 29, "not_imported": 0}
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
        "written": 1, "unchanged": 28, "not_imported": 0}


def test_a_run_that_changed_in_the_old_home_is_listed(kept, new):
    new("self", "import", "--from", kept.path)
    kept.change("run_a", lambda doc: doc["run"].update(title="another"))
    log = files(new.home / "log")
    done = new.json("self", "import", "--from", kept.path)
    assert "it has changed in the old home since it was imported" in why(done, "run", "run_a")[0]
    assert done["runs"] == {"written": 0, "unchanged": 28, "not_imported": 1}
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
        "written": 0, "unchanged": 29, "not_imported": 0}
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
    assert done["runs"] == {"written": 29, "unchanged": 0, "not_imported": 0}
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
    assert again["runs"] == {"written": 0, "unchanged": 29, "not_imported": 0}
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
    rec = make_old_home.check(Store(tmp_path / "old"), "q", rule="score:quality", tasks=("c1",), scores=scores)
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
    assert {i for item in done["not_imported"] if item["what"] in ("file", "folder") for i in item["ids"]} == {
        "config.toml", "receipts/ (1)", "recs/ (1)", "spend.jsonl", "views/ (1)"}
    text = new("self", "import", "--from", old.path, "--flow", old.flow)
    assert "not imported:\n" in text and "run run_open: it is open" in text
    assert "runs: 0 written, 29 there already, 0 not imported" in text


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
    assert done["runs"] == {"written": 28, "unchanged": 0, "not_imported": 1}
    assert new.json("record", "check")["ok"] is True


def test_scores_that_came_late_are_in_the_document(kept, new):
    late = {"id": "sig_x", "kind": "score", "name": "quality", "value": 0.125, "scale": "fraction", "better": "higher",
            "source": {"kind": "judge", "ref": "j9"}, "observed_at": "2026-10-09T10:00:00-07:00", "tier": "reported"}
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
