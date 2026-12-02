"""A judge study in the log: in from a folder, out to one, and never in an experiment."""

import json
import shutil
from dataclasses import replace

import pytest
from study_shell import SMALL, Shell, change_rows, rows_of, same_tables, simulated

from loopmath.app import build
from loopmath.contracts import builders, pipeline, readings, state, testing
from loopmath.eval import contracts as C
from loopmath.eval.adapters import log as adapter
from loopmath.output import EXIT_LOCKED
from loopmath.score import study

PLANTED = builders.Study(
    arms={"base": {"style": 0.4, "facts": 0.5}, "next": {"style": 0.6, "facts": 0.7}},
    inputs={"in 1": -0.1, "in 2": 0.0, "in 3": 0.1},
    judges={"ana": builders.Reader(noise=0.02, by="person", calls=2, minutes=3.0),
            "m1": builders.Reader(noise=0.05, bias=0.1, calls=2, usd=0.01)})


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(tmp_path / "home", capsys)


def folder_of(what, tmp_path):
    return SMALL if what == "study-small" else simulated(what, tmp_path / what)


def put(shell, planted=PLANTED, seed=0):
    built = builders.build_study(planted, seed)
    assert built.put(shell.app.log).ok
    return built


# From a folder, and back.


@pytest.mark.parametrize("what", ["study-small", "levels-3", "case-items", "pairs", "mixed-rubric"])
def test_a_folder_through_the_log_is_the_same_folder(shell, tmp_path, what):
    folder = folder_of(what, tmp_path)
    given = study.read_folder(folder)
    more = [] if what == "study-small" else ["--allow-simulated"]
    report = shell.json("study", "import", folder, "--study", what, *more)
    assert report["new"] == {name: len(getattr(given, name)) for name in ("runs", "scores", "pairs")}
    assert report["log"]["refused"] == 0

    back = tmp_path / "back"
    said = shell.json("study", "export", what, "--out", back)
    assert said["not_used"] == [] and said["counts"]["scores"] == len(given.scores)
    assert same_tables(study.read_folder(back), given)
    assert sorted(said["files"]) == sorted(path.name for path in back.iterdir())
    assert [r["run"] for r in rows_of(back, C.RUNS_FILE)] == [r["run"] for r in given.runs]
    held = [r for doc in shell.app.store.runs(None) for r in state.readings_of(doc) if r.get("study")]
    plain = [r for r in held if r["value"] is not None]
    assert len(held) == len(given.scores) + len(given.pairs) and all(r.get("raw") is None for r in plain)


def test_what_a_score_line_cannot_hold_is_whole_under_raw(shell, tmp_path):
    for what in ("levels-3", "case-items", "pairs"):
        shell.json("study", "import", simulated(what, tmp_path / what), "--study", what, "--allow-simulated")
    pipeline.refresh(shell.app)
    held = {what: [r for doc in shell.app.store.runs(None) for r in state.readings_of(doc) if r["study"] == what]
            for what in ("levels-3", "case-items", "pairs")}
    assert all(r["value"] is None and r["raw"]["schema"] == C.SCHEMA_SCORES for r in held["levels-3"])
    assert {type(r["raw"]["value"]) for r in held["levels-3"]} == {str}
    raw = [r["raw"] for r in held["case-items"] if r.get("raw")]
    assert raw and all(row["of"] >= 1 for row in raw)
    assert any(r["value"] is not None and r["item"] for r in held["case-items"])
    assert {r["raw"]["schema"] for r in held["pairs"] if r.get("raw")} == {C.SCHEMA_PAIRS}


def test_the_store_is_left_out_and_rebuilt_and_the_study_is_as_before(shell, tmp_path, capsys):
    folder = simulated("mixed-rubric", tmp_path / "study")
    shell.json("study", "import", folder, "--study", "s", "--allow-simulated")
    before = shell.tables("s")
    (shell.home / "store").rename(tmp_path / "old store")
    again = Shell(shell.home, capsys)
    after = again.tables("s")
    assert (after.runs, after.scores, after.pairs, after.items) == (before.runs, before.scores, before.pairs,
                                                                    before.items)
    assert same_tables(after, before) and again.json("study", "check", "s")["ok"]


def test_lines_in_another_order_give_the_same_study(shell, tmp_path, capsys):
    shell.json("study", "import", simulated("mixed-rubric", tmp_path / "study"), "--study", "s", "--allow-simulated")
    lines = [dict(x) for x in shell.app.log.read()]
    other = Shell(tmp_path / "other", capsys)
    event = next(x for x in lines if x.get("kind") == "experiment")
    other.app.log.attach(shell.app.log.attached(event["document"]["sha256"]))
    runs = [x for x in lines if x["schema"] == builders.ROW_SCHEMA]
    scores = [x for x in lines if x.get("kind") == "score"]
    assert other.app.log.append([event, *reversed(runs), *reversed(scores)]).ok
    one, two = shell.tables("s"), other.tables("s")
    assert same_tables(one, two) and one.scores == two.scores and one.runs == two.runs


# The same study again.


def test_scripted_judge_spellings_share_one_study_definition(shell, tmp_path):
    folder = tmp_path / "input"
    shutil.copytree(SMALL, folder)
    path = folder / "judges.json"
    judges = json.loads(path.read_text())
    script = next(j for j in judges["judges"] if j["id"] == "judge-cheap")
    del script["model"]
    script["kind"] = "program"
    path.write_text(json.dumps(judges))
    assert shell.json("study", "check", folder)["ok"]
    report = shell.json("study", "import", folder, "--study", "s")
    assert report["new"]["scores"] > 0
    [event] = shell.app.log.read(kinds=["experiment"])
    assert event["document"]["sha256"] == "336f5c9dba16186db0dcb0c5b5e4cb9bbdbb10a939d2a31b90c86a452b91a6a2"
    assert {s["by"] for s in shell.app.log.read(kinds=["score"]) if s["judge"] == script["id"]} == {"program"}
    out = tmp_path / "export"
    shell.json("study", "export", "s", "--out", out)
    exported = json.loads((out / "judges.json").read_text())
    assert next(j["kind"] for j in exported["judges"] if j["id"] == script["id"]) == "command"

    stamp = shell.stamp()
    script["kind"] = "command"
    path.write_text(json.dumps(judges))
    assert shell.json("study", "import", folder, "--study", "s")["log"]["written"] == 0
    assert shell.stamp() == stamp


def test_an_import_again_writes_nothing(shell):
    shell.json("study", "import", SMALL, "--study", "s")
    stamp = shell.stamp()
    again = shell.json("study", "import", SMALL, "--study", "s")
    assert again["new"] == {"runs": 0, "scores": 0, "pairs": 0} and again["log"]["written"] == 0
    assert shell.stamp() == stamp


def test_new_rows_are_added_and_the_old_stay(shell, tmp_path):
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    change_rows(folder, C.SCORES_FILE, lambda rows: rows[:200])
    assert shell.json("study", "import", folder, "--study", "s")["new"]["scores"] == 200
    report = shell.json("study", "import", SMALL, "--study", "s")
    assert report["new"] == {"runs": 0, "scores": 105, "pairs": 0} and report["log"]["written"] == 105
    assert same_tables(shell.tables("s"), study.read_folder(SMALL))


@pytest.mark.parametrize("file, changed", [
    (C.SCORES_FILE, {"value": 1}), (C.PAIRS_FILE, {"shown_first": "b"}), (C.RUNS_FILE, {"cost_usd": 9.0})])
def test_a_changed_row_is_refused_and_nothing_is_written(shell, tmp_path, file, changed):
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    shell.json("study", "import", folder, "--study", "s")
    stamp, before = shell.stamp(), shell.tables("s")
    change_rows(folder, file, lambda rows: [{**rows[0], **changed}, *rows[1:]])
    shell("study", "import", folder, "--study", "s", code=1)
    assert "already with other content" in shell.err
    assert shell.stamp() == stamp and same_tables(shell.tables("s"), before)


def test_a_folder_that_is_wrong_is_refused_whole(shell, tmp_path):
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    change_rows(folder, C.SCORES_FILE, lambda rows: [*rows[:-1], {**rows[-1], "run": "nobody"},
                                                     {**rows[0], "id": "new", "call": "new", "judge": "stranger"}])
    shell("study", "import", folder, "--study", "s", code=1)
    assert '"nobody"' in shell.err and '"stranger"' in shell.err and "2 problems; nothing was written" in shell.err
    assert not list(shell.app.log.read()) and study.known(shell.app.store) == {}
    shell("study", "import", tmp_path / "nowhere", "--study", "s", code=1)
    assert "nowhere" in shell.err


def test_simulated_runs_need_the_option(shell, tmp_path):
    folder = simulated("linear", tmp_path / "study")
    shell("study", "import", folder, "--study", "s", code=1)
    assert "--allow-simulated" in shell.err
    shell("study", "import", folder, "--study", "s", "--allow-simulated")


def test_two_studies_do_not_touch_each_other(shell, tmp_path):
    shell.json("study", "import", SMALL, "--study", "a/b")
    shell.json("study", "import", SMALL, "--study", "a")
    assert same_tables(shell.tables("a/b"), shell.tables("a"))
    shell("study", "check", code=1)
    assert "the log has a, a/b" in shell.err
    shell("study", "check", "c", code=2)
    assert study.folder_name("a/b") != study.folder_name("a") and "/" not in study.folder_name("a/b")
    assert study.folder_name("A").lower() != study.folder_name("a")


def test_the_definition_of_a_study_can_change_and_its_rows_stay(shell, tmp_path):
    shell.json("study", "import", SMALL, "--study", "s")
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    value = json.loads((folder / "value.json").read_text())
    (folder / "value.json").write_text(json.dumps({**value, "weights": {"clarity": 3.0}}))
    report = shell.json("study", "import", folder, "--study", "s")
    assert report["new"] == {"runs": 0, "scores": 0, "pairs": 0} and report["log"]["written"] == 1
    found = shell.tables("s")
    assert found.value["weights"] == {"clarity": 3.0} and len(found.scores) == 305
    assert len(study.known(shell.app.store)["s"]) == 2


# What a folder holds, kept as it is.


def edited(tmp_path, **changes):
    """A copy of the small study with some of its tables changed: a function of the rows, by table file."""
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    for file, change in changes.items():
        change_rows(folder, f"{file}.jsonl", change)
    return folder


def test_an_extension_is_there_after_as_it_was_before(shell, tmp_path):
    folder = edited(tmp_path, scores=lambda rows: [{**rows[0], "ext": {}}, {**rows[1], "ext": {"a": {}}}, *rows[2:]])
    shell.json("study", "import", folder, "--study", "s")
    assert shell.json("study", "import", folder, "--study", "s")["log"]["written"] == 0
    back = tmp_path / "back"
    shell.json("study", "export", "s", "--out", back)
    held = {r["id"]: r.get("ext") for r in rows_of(back, C.SCORES_FILE)}
    given = {r["id"]: r.get("ext") for r in rows_of(folder, C.SCORES_FILE)}
    assert held == given and held["s0001"] == {} and same_tables(study.read_folder(back), study.read_folder(folder))


@pytest.mark.parametrize("before, after", [(True, 1), (False, 0), (1, True), ({"a": True}, {"a": 1})])
def test_a_change_of_type_is_a_change(shell, tmp_path, before, after):
    folder = edited(tmp_path, scores=lambda rows: [{**rows[0], "ext": {"flag": before}}, *rows[1:]])
    shell.json("study", "import", folder, "--study", "s")
    stamp = shell.stamp()
    change_rows(folder, C.SCORES_FILE, lambda rows: [{**rows[0], "ext": {"flag": after}}, *rows[1:]])
    shell("study", "import", folder, "--study", "s", code=1)
    assert "already with other content" in shell.err and shell.stamp() == stamp


def test_a_number_that_is_the_same_is_no_change(shell, tmp_path):
    folder = edited(tmp_path, scores=lambda rows: [{**rows[0], "ext": {"n": 1}}, *rows[1:]])
    shell.json("study", "import", folder, "--study", "s")
    change_rows(folder, C.SCORES_FILE, lambda rows: [{**rows[0], "ext": {"n": 1.0}}, *rows[1:]])
    assert shell.json("study", "import", folder, "--study", "s")["log"]["written"] == 0


def test_a_run_whose_id_looks_like_a_line_is_one_run_of_its_own(shell, tmp_path):
    """A run named as the line of another one is, in a pair and in a reading."""
    folder = simulated("pairs", tmp_path / "study")
    run = rows_of(folder, C.RUNS_FILE)[0]["run"], rows_of(folder, C.RUNS_FILE)[1]["run"]
    ids = {run[0]: "r1", run[1]: "s/run/r1"}

    def named(row):
        return {**row, **{m: ids.get(row[m], row[m]) for m in ("run", "a", "b") if m in row}}

    for file in (C.RUNS_FILE, C.SCORES_FILE, C.PAIRS_FILE):
        change_rows(folder, file, lambda rows: [named(row) for row in rows])
    pair = {**rows_of(folder, C.PAIRS_FILE)[0], "id": "both", "call": "both", "a": "r1", "b": "s/run/r1"}
    change_rows(folder, C.PAIRS_FILE, lambda rows: [*rows, pair])
    shell.json("study", "import", folder, "--study", "s", "--allow-simulated")
    back = tmp_path / "back"
    shell.json("study", "export", "s", "--out", back)
    assert same_tables(study.read_folder(back), study.read_folder(folder))
    assert shell.json("study", "check", "s")["ok"]


def test_a_run_added_later_with_the_name_of_a_line_is_another_run(shell, tmp_path):
    first = study.read_folder(SMALL).runs[0]
    folder = edited(tmp_path, runs=lambda rows: [{**first, "run": "r1"}], scores=lambda rows: [
        {**r, "run": "r1"} for r in rows if r["run"] == first["run"]], pairs=lambda rows: [])
    shell.json("study", "import", folder, "--study", "s")
    change_rows(folder, C.RUNS_FILE, lambda rows: [*rows, {**first, "run": "s/run/r1", "cost_usd": 3.0}])
    change_rows(folder, C.SCORES_FILE, lambda rows: [
        *rows, {**rows[0], "id": "other", "call": "other", "run": "s/run/r1"}])
    shell.json("study", "import", folder, "--study", "s")
    assert same_tables(shell.tables("s"), study.read_folder(folder)) and shell.json("study", "check", "s")["ok"]


def test_a_correction_of_a_reading_with_a_long_id_finds_it(shell, tmp_path):
    long = "x" * 202
    folder = edited(tmp_path, scores=lambda rows: [
        {**rows[0], "id": long, "call": "first"}, *rows[1:],
        {**rows[0], "id": "fix", "call": "fix", "replaces": long, "value": 1 - rows[0]["value"],
         "observed_at": "2026-01-16T09:00:00-08:00"}])
    shell.json("study", "import", folder, "--study", "s")
    back = tmp_path / "back"
    assert shell.json("study", "export", "s", "--out", back)["not_used"] == []
    assert same_tables(study.read_folder(back), study.read_folder(folder))
    assert shell.json("study", "check", "s")["ok"]


def test_an_import_that_a_log_would_refuse_in_part_is_refused_whole(shell, tmp_path):
    judge = "j" * 201
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    judges = json.loads((folder / "judges.json").read_text())
    judges["judges"][1]["id"] = judge
    (folder / "judges.json").write_text(json.dumps(judges))
    for file in (C.SCORES_FILE, C.PAIRS_FILE):
        change_rows(folder, file,
                    lambda rows: [{**r, "judge": judge if r["judge"] == "judge-strong" else r["judge"]} for r in rows])
    shell("study", "import", folder, "--study", "s", code=1)
    assert "140 problems; nothing was written" in shell.err and "judge: a name of at most 200" in shell.err
    assert not list(shell.app.log.read()) and study.known(shell.app.store) == {}


def test_an_import_is_not_written_to_a_log_that_moved(shell, monkeypatch):
    real = study.plan

    def plan(*args):
        made = real(*args)
        assert shell.app.log.append([testing.a_row("other")]).ok
        return made

    monkeypatch.setattr(study, "plan", plan)
    shell("study", "import", SMALL, "--study", "s", code=EXIT_LOCKED)
    assert "the log moved" in shell.err and [x["id"] for x in shell.app.log.read()] == ["other"]
    monkeypatch.undo()
    shell.json("study", "import", SMALL, "--study", "s")
    assert same_tables(shell.tables("s"), study.read_folder(SMALL))


@pytest.mark.parametrize("when", ["before", "after"])
def test_an_import_that_another_one_overtook_is_not_written(shell, tmp_path, monkeypatch, when):
    """Another import on the same application, with another effort for the run, before or after the plan was made; the
    store is of the log as it is after it."""
    one, two = one_run(tmp_path, "one"), one_run(tmp_path, "two", id="other", call="other")
    change_rows(two, C.RUNS_FILE, lambda rows: [{**rows[0], "steps": [{**s, "effort": "high"}
                                                                      for s in rows[0]["steps"]]}])
    real, overtaken = study.plan, []

    def overtake():
        overtaken.append(True)
        shell.json("study", "import", two, "--study", "s")

    def plan(*args, **kwargs):
        if overtaken:
            return real(*args, **kwargs)
        if when == "before":
            overtake()
        made = real(*args, **kwargs)
        if when == "after":
            overtake()
        pipeline.refresh(shell.app)
        return made

    monkeypatch.setattr(study, "plan", plan)
    shell("study", "import", one, "--study", "s", code=EXIT_LOCKED)
    assert "nothing was written" in shell.err and len(list(shell.app.log.read())) == 3
    assert same_tables(shell.tables("s"), study.read_folder(two)) and shell.tables("s").not_used == []


def test_an_import_that_a_line_waits_for_is_refused_before_the_log_changes(shell, tmp_path, capsys):
    """A study event came from another machine and its definition did not: the import would put it to use."""
    folder, other = one_run(tmp_path), Shell(tmp_path / "other", capsys)
    other.json("study", "import", folder, "--study", "s")
    event = next(x for x in other.app.log.read() if x.get("event") == "study")
    assert shell.app.log.append([testing.a_row("any")]).ok
    (shell.app.log.folder / "other machine.jsonl").write_text(json.dumps(event) + "\n")
    stamp, files = shell.stamp(), sorted(str(f) for f in shell.app.log.folder.rglob("*"))
    shell("study", "import", folder, "--study", "s", code=1)
    assert event["id"] in shell.err and "waits for" in shell.err and event["document"]["sha256"] in shell.err
    assert shell.stamp() == stamp and sorted(str(f) for f in shell.app.log.folder.rglob("*")) == files
    pipeline.refresh(shell.app)
    assert study.known(shell.app.store) == {}


# Several definitions of one study.


def part(tmp_path, name, runs):
    """A folder with some of the runs of the small study, and what was read of them."""
    folder = tmp_path / name
    shutil.copytree(SMALL, folder)
    change_rows(folder, C.RUNS_FILE, lambda rows: [r for r in rows if r["run"] in runs])
    change_rows(folder, C.SCORES_FILE, lambda rows: [r for r in rows if r["run"] in runs])
    change_rows(folder, C.PAIRS_FILE, lambda rows: [r for r in rows if r["a"] in runs and r["b"] in runs])
    return folder


def joined(tmp_path, capsys, folders):
    """Two machines that import parts of a study under one id, and the log that joins them."""
    shells = [Shell(tmp_path / f"home{n}", capsys) for n in range(len(folders))]
    for shell_, folder in zip(shells, folders):
        shell_.json("study", "import", folder, "--study", "s")
    return Shell(tmp_path / "joined", capsys, build(home=None, logs=[s.app.log.folder for s in shells]))


def test_the_parts_of_a_study_in_two_logs_are_one_study(tmp_path, capsys):
    runs = [r["run"] for r in study.read_folder(SMALL).runs]
    halves = runs[:8], runs[8:]
    folders = [part(tmp_path, f"part{n}", half) for n, half in enumerate(halves)]
    (folders[1] / "value.json").unlink()  # the newest definition has no value file, and that of the other is kept
    shell_ = joined(tmp_path, capsys, folders)
    found, whole = shell_.tables("s"), study.read_folder(SMALL)
    inside = {pair["id"] for pair in whole.pairs if any({pair["a"], pair["b"]} <= set(half) for half in halves)}
    whole.pairs = [pair for pair in whole.pairs if pair["id"] in inside]
    assert found.not_used == [] and same_tables(found, whole)
    back = tmp_path / "back"
    shell_.json("study", "export", "s", "--out", back)
    assert same_tables(study.read_folder(back), whole)


def test_a_run_that_two_logs_describe_differently_is_reported_and_not_guessed(tmp_path, capsys):
    runs = [r["run"] for r in study.read_folder(SMALL).runs]
    one, two = part(tmp_path, "one", runs[:2]), part(tmp_path, "two", runs[:2])
    change_rows(two, C.RUNS_FILE, lambda rows: [{**rows[0], "cost_usd": 9.0}, *rows[1:]])
    shell_ = joined(tmp_path, capsys, [one, two])
    found = shell_.tables("s")
    assert [r["run"] for r in found.runs] == [runs[1]] and runs[0] in {e["id"] for e in found.not_used}
    assert not [r for r in found.scores if r["run"] == runs[0]]
    said = shell_("study", "export", "s", "--out", tmp_path / "back")
    assert f"not used: {runs[0]}" in said and "different content" in said
    shell_("study", "import", one, "--study", "s", code=1)
    assert f'"{runs[0]}": {adapter.UNLIKE}; give it a new run' in shell_.err


def test_an_item_that_two_logs_describe_differently_is_reported_and_not_guessed(tmp_path, capsys):
    folder, other = simulated("case-items", tmp_path / "one"), tmp_path / "two"
    change_rows(folder, C.RUNS_FILE, lambda rows: [{**r, "simulated": False} for r in rows])
    shutil.copytree(folder, other)
    item = rows_of(folder, C.ITEMS_FILE)[0]["id"]
    change_rows(other, C.ITEMS_FILE, lambda rows: [{**rows[0], "ext": {"n": 2}}, *rows[1:]])
    shell_ = joined(tmp_path, capsys, [folder, other])
    found, whole = shell_.tables("s"), study.read_folder(folder)
    assert {e["id"] for e in found.not_used if e["reason"] == adapter.UNLIKE} == {item}
    assert [r["id"] for r in found.items] == [r["id"] for r in whole.items if r["id"] != item]
    of = {r["id"] for r in whole.scores if r.get("item") == item}
    assert of and {r["id"] for r in found.scores} == {r["id"] for r in whole.scores} - of
    assert len(found.not_used) == 1 + len(of)


def one_run(tmp_path, name="one", run="baseline-01", **first):
    """A folder with one run of the small study and one reading of it, a 1 unless `first` says otherwise."""
    folder = part(tmp_path, name, [run])
    change_rows(folder, C.SCORES_FILE, lambda rows: [{**rows[0], "value": 1, **first}])
    return folder


def waiting(folder, **more):
    """A line with a whole record that waits for the run of a folder."""
    row = rows_of(folder, C.SCORES_FILE)[0]
    return {"schema": builders.LOG_SCHEMA, "kind": "score", "id": "early", "study": "s", "judge": row["judge"],
            "run": adapter.line_id("s", "run", row["run"]), "name": row["component"], "rubric": row["rubric"],
            "at": "2026-01-14T09:00:00-08:00", "value": None, "scale": "fraction", "raw": {**row, "value": 0, **more}}


@pytest.mark.parametrize("at", ["2026-01-14T09:00:00-08:00", "2026-02-14T09:00:00-08:00"])
def test_an_import_is_refused_when_a_line_that_waits_has_the_id_of_one_of_its_rows(shell, tmp_path, at):
    folder = one_run(tmp_path)
    assert shell.app.log.append([{**waiting(folder), "at": at}]).ok
    stamp = shell.stamp()
    shell("study", "import", folder, "--study", "s", code=1)
    assert adapter.TWICE in shell.err and shell.stamp() == stamp
    assert study.known(shell.app.store) == {} and not (shell.app.log.folder / "docs").exists()


def test_an_import_is_refused_when_a_plain_line_that_waits_takes_the_id_of_a_row(shell, tmp_path):
    folder = one_run(tmp_path)
    line = {**waiting(folder), "id": "s0001", "value": 0, "scale": "fraction", "better": "higher", "call": "theirs"}
    line.pop("raw")
    assert shell.app.log.append([line]).ok
    stamp = shell.stamp()
    shell("study", "import", folder, "--study", "s", code=1)
    assert '"s0001": it would not be read as it is given' in shell.err and shell.stamp() == stamp


def test_an_import_is_refused_when_a_comparison_that_waits_has_the_id_of_one_of_its_rows(shell, tmp_path):
    runs = [r["run"] for r in study.read_folder(SMALL).runs]
    folder = part(tmp_path, "one", runs)
    pair = rows_of(folder, C.PAIRS_FILE)[0]
    held = {**waiting(folder), "run": adapter.line_id("s", "run", pair["a"]), "judge": pair["judge"],
            "name": pair["component"], "raw": {**pair, "verdict": "a" if pair["verdict"] != "a" else "b"}}
    assert shell.app.log.append([held]).ok
    stamp = shell.stamp()
    shell("study", "import", folder, "--study", "s", code=1)
    assert adapter.TWICE in shell.err and shell.stamp() == stamp


def test_an_import_brings_a_line_that_waits_for_its_run_with_it(shell, tmp_path):
    """One with a score, and one where the judge gave none, which is named as it would be in any order."""
    folder = one_run(tmp_path)
    none = {**waiting(folder), "id": "none", "name": "another"}
    none.pop("raw")
    assert shell.app.log.append([waiting(folder, id="early", call="early"), none]).ok
    assert shell.json("study", "import", folder, "--study", "s")["new"]["scores"] == 1
    found = shell.tables("s")
    assert {r["id"]: r["value"] for r in found.scores} == {"s0001": 1, "early": 0}
    assert found.not_used == [{"id": "none", "reason": adapter.NO_SCORE}]
    assert shell.json("study", "check", "s")["ok"]


def test_an_import_is_refused_when_a_line_that_waits_would_break_the_study(shell, tmp_path):
    folder = one_run(tmp_path)
    assert shell.app.log.append([waiting(folder, id="early", call="early", judge="stranger")]).ok
    stamp = shell.stamp()
    shell("study", "import", folder, "--study", "s", code=1)
    assert 'unknown judge "stranger"' in shell.err and shell.stamp() == stamp


def test_a_log_that_was_joined_for_an_import_reads_as_before_without_the_other(tmp_path, capsys):
    """Run one in a log, run two in another, run three imported while both are there; then each log alone."""
    runs = [r["run"] for r in study.read_folder(SMALL).runs][:3]
    folders = [part(tmp_path, f"part{n}", [run]) for n, run in enumerate(runs)]
    homes = [Shell(tmp_path / f"home{n}", capsys) for n in (0, 1)]
    for shell_, folder in zip(homes, folders):
        shell_.json("study", "import", folder, "--study", "s")
    logs = [shell_.app.log.folder for shell_ in homes]
    both = Shell(tmp_path / "home0", capsys, build(home=tmp_path / "home0", logs=logs))
    both.json("study", "import", folders[2], "--study", "s")
    assert [r["run"] for r in both.tables("s").runs] == runs
    alone = Shell(tmp_path / "home0", capsys)
    found, parts = alone.tables("s"), [study.read_folder(f) for f in folders]
    assert [r["run"] for r in found.runs] == [runs[0], runs[2]] and found.not_used == []
    assert {r["id"] for r in found.scores} == {r["id"] for p in (parts[0], parts[2]) for r in p.scores}
    assert (found.judges, found.value) == (parts[0].judges, parts[0].value)
    stamp = alone.stamp()
    assert alone.json("study", "import", folders[0], "--study", "s")["log"]["written"] == 0 and alone.stamp() == stamp
    again = Shell(tmp_path / "home1", capsys)
    assert same_tables(again.tables("s"), parts[1])


def test_the_items_of_a_joined_log_are_not_copied(tmp_path, capsys):
    folder = simulated("case-items", tmp_path / "study")
    inputs = sorted({r["input"] for r in rows_of(folder, C.RUNS_FILE)})[:3]
    folders = []
    for n, name in enumerate(inputs):
        folders.append(tmp_path / f"part{n}")
        shutil.copytree(folder, folders[n])
        runs = {r["run"] for r in rows_of(folder, C.RUNS_FILE) if r["input"] == name}
        for file in (C.RUNS_FILE, C.ITEMS_FILE):
            change_rows(folders[n], file, lambda rows: [r for r in rows if r["input"] == name])
        change_rows(folders[n], C.SCORES_FILE, lambda rows: [r for r in rows if r["run"] in runs])
    homes = [Shell(tmp_path / f"home{n}", capsys) for n in (0, 1)]
    for shell_, part_ in zip(homes, folders):
        shell_.json("study", "import", part_, "--study", "s", "--allow-simulated")
    both = Shell(tmp_path / "home0", capsys, build(home=tmp_path / "home0", logs=[h.app.log.folder for h in homes]))
    both.json("study", "import", folders[2], "--study", "s", "--allow-simulated")
    assert {r["input"] for r in both.tables("s").items} == set(inputs) and both.tables("s").not_used == []
    alone, given = Shell(tmp_path / "home0", capsys), [study.read_folder(f) for f in folders]
    assert {r["id"] for r in alone.tables("s").items} == {r["id"] for g in (given[0], given[2]) for r in g.items}
    assert alone.json("study", "check", "s")["ok"] and alone.tables("s").not_used == []


# The judges of several definitions.


def judge_changed(folder, ident, **changes):
    """Change the definition of a judge of a folder; None takes the judge away."""
    judges = json.loads((folder / "judges.json").read_text())
    judges["judges"] = [{**j, **changes} if j["id"] == ident else j for j in judges["judges"]]
    (folder / "judges.json").write_text(json.dumps(judges))


def own_judge(folder, ident):
    """Make a folder one whose readings are all by one model judge, the only one it defines."""
    judges = json.loads((folder / "judges.json").read_text())
    judges["judges"] = [{**judges["judges"][1], "id": ident}]
    judges["anchor"] = []
    (folder / "judges.json").write_text(json.dumps(judges))
    change_rows(folder, C.SCORES_FILE, lambda rows: [{**r, "judge": ident} for r in rows if not r.get("replaces")])
    change_rows(folder, C.PAIRS_FILE, lambda rows: [])


def test_joined_studies_keep_the_judges_of_both(tmp_path, capsys):
    runs = [r["run"] for r in study.read_folder(SMALL).runs]
    folders = [part(tmp_path, f"part{n}", half) for n, half in enumerate((runs[:8], runs[8:]))]
    for n, folder in enumerate(folders):
        own_judge(folder, f"m{n}")
    shell_ = joined(tmp_path, capsys, folders)
    found, given = shell_.tables("s"), [study.read_folder(f) for f in folders]
    assert found.not_used == [] and len(found.scores) == sum(len(g.scores) for g in given)
    assert {j["id"]: j for j in found.judges["judges"]} == {j["id"]: j for g in given for j in g.judges["judges"]}
    assert shell_.json("study", "check", "s")["ok"]
    shell_.app.store.rebuild(shell_.app.log, pipeline.refresh(shell_.app))
    assert shell_.tables("s") == found and shell_.json("study", "check", "s")["ok"]
    # a folder is taken as it is while both logs are there, though it has not the judge of the other
    writes = Shell(tmp_path / "home0", capsys, build(home=tmp_path / "home0",
                                                     logs=[tmp_path / f"home{n}" / "log" for n in (0, 1)]))
    change_rows(folders[0], C.SCORES_FILE, lambda rows: [*rows, {**rows[0], "id": "new", "call": "new"}])
    assert writes.json("study", "import", folders[0], "--study", "s")["new"] == {"runs": 0, "scores": 1, "pairs": 0}
    after = writes.tables("s")
    assert same_tables(replace(after, judges=found.judges, scores=[r for r in after.scores if r["id"] != "new"]), found)
    assert {j["id"] for j in after.judges["judges"]} == {"m0", "m1"} and writes.json("study", "check", "s")["ok"]


def test_a_judge_that_two_logs_define_differently_is_reported_and_its_readings_are_not_used(tmp_path, capsys):
    runs = [r["run"] for r in study.read_folder(SMALL).runs]
    folders = [part(tmp_path, f"part{n}", half) for n, half in enumerate((runs[:8], runs[8:]))]
    judge_changed(folders[1], "judge-cheap", effort="high")
    shell_ = joined(tmp_path, capsys, folders)
    found, given = shell_.tables("s"), [study.read_folder(f) for f in folders]
    of = {r["id"] for g in given for r in (*g.scores, *g.pairs) if r["judge"] == "judge-cheap"}
    assert of and {e["id"] for e in found.not_used} == {"judge-cheap"} | {
        adapter.line_id("s", "score" if i.startswith("s") else "pair", i) for i in of}
    assert all(adapter.UNLIKE in e["reason"] for e in found.not_used)
    assert {j["id"] for j in found.judges["judges"]} == {"reviewer", "judge-strong"}
    assert {r["id"] for r in found.scores} == {r["id"] for g in given for r in g.scores} - of
    assert shell_.json("study", "check", "s")["ok"]
    shell_("study", "import", folders[0], "--study", "s", code=1)
    assert f'"judge-cheap": {adapter.UNLIKE}; give it a new id' in shell_.err


def test_the_only_judge_of_two_logs_defined_differently_leaves_no_reading(tmp_path, capsys):
    runs = [r["run"] for r in study.read_folder(SMALL).runs]
    folders = [part(tmp_path, f"part{n}", [run]) for n, run in enumerate(runs[:2])]
    for n, folder in enumerate(folders):
        own_judge(folder, "m")
        judge_changed(folder, "m", prompt=f"v{n}")
    shell_ = joined(tmp_path, capsys, folders)
    found = shell_.tables("s")
    assert found.scores == [] and [r["run"] for r in found.runs] == runs[:2] and found.not_used[0]["id"] == "m"
    back = tmp_path / "back"
    shell_.json("study", "export", "s", "--out", back)
    assert len(study.read_folder(back).runs) == 2


def test_a_folder_that_does_not_define_the_judge_of_its_readings_is_refused(shell, tmp_path):
    """Also where the log has a definition of the judge, and readings of it that are not in the folder."""
    shell.json("study", "import", SMALL, "--study", "s")
    folder = part(tmp_path, "one", ["baseline-01"])
    judges = json.loads((folder / "judges.json").read_text())
    judges["judges"] = [j for j in judges["judges"] if j["id"] != "judge-cheap"]
    (folder / "judges.json").write_text(json.dumps(judges))
    stamp = shell.stamp()
    shell("study", "import", folder, "--study", "s", code=1)
    assert 'unknown judge "judge-cheap"' in shell.err and shell.stamp() == stamp
    change_rows(folder, C.SCORES_FILE, lambda rows: [r for r in rows if r["judge"] != "judge-cheap"])
    change_rows(folder, C.PAIRS_FILE, lambda rows: [r for r in rows if r["judge"] != "judge-cheap"])
    shell("study", "import", folder, "--study", "s", code=1)
    assert 'unknown judge "judge-cheap"' in shell.err and shell.stamp() == stamp
    assert same_tables(shell.tables("s"), study.read_folder(SMALL)) and shell.json("study", "check", "s")["ok"]


def test_the_judges_of_one_log_are_those_of_its_newest_definition(shell, tmp_path):
    folder = edited(tmp_path)
    shell.json("study", "import", folder, "--study", "s")
    judge_changed(folder, "judge-cheap", effort="high", cost_usd_per_call=0.5)
    shell.json("study", "import", folder, "--study", "s")
    assert same_tables(shell.tables("s"), study.read_folder(folder)) and shell.tables("s").not_used == []
    judge_changed(folder, "judge-cheap", effort="low", cost_usd_per_call=0.004)
    assert shell.json("study", "import", folder, "--study", "s")["log"]["written"] == 1  # as it was at first
    assert same_tables(shell.tables("s"), study.read_folder(folder)) and shell.tables("s").not_used == []
    judges = json.loads((folder / "judges.json").read_text())
    judges["judges"].append({**judges["judges"][2], "id": "unused"})
    (folder / "judges.json").write_text(json.dumps(judges))
    shell.json("study", "import", folder, "--study", "s")
    assert "unused" in {j["id"] for j in shell.tables("s").judges["judges"]}
    judges["judges"].pop()
    (folder / "judges.json").write_text(json.dumps(judges))
    shell.json("study", "import", folder, "--study", "s")
    assert same_tables(shell.tables("s"), study.read_folder(folder))
    assert shell.json("study", "import", folder, "--study", "s")["log"]["written"] == 0


def test_a_definition_that_would_leave_readings_out_is_refused(shell, tmp_path):
    shell.json("study", "import", SMALL, "--study", "s")
    folder = tmp_path / "study"
    shutil.copytree(SMALL, folder)
    rubric = json.loads((folder / "rubric.json").read_text())
    next(c for c in rubric["components"] if c["id"] == "depth")["scale"]["range"] = [0, 20]
    (folder / "rubric.json").write_text(json.dumps(rubric))
    stamp, before = shell.stamp(), shell.tables("s")
    shell("study", "import", folder, "--study", "s", code=1)
    assert "77" in shell.err and "leave" in shell.err and "nothing was written" in shell.err
    assert shell.stamp() == stamp and same_tables(shell.tables("s"), before) and len(before.scores) == 305


# A study that others wrote.


def test_the_lines_of_others_are_a_study_too(shell, tmp_path, capsys):
    built = put(shell)
    found = shell.tables("study-1")
    given = [x for x in built.lines if x.get("kind") == "score"]
    assert found.not_used == [] and {r["id"]: r["value"] for r in found.scores} == {x["id"]: x["value"] for x in given}
    assert {(r["run"], r["input"], r["arm"]) for r in found.runs} == {
        (x["id"], x["task_id"], x["arm"]) for x in built.lines if x["schema"] == builders.ROW_SCHEMA}
    assert len({r["call"] for r in found.scores}) == len(given) / 2  # a call of a study is one of the whole study
    assert {r["cost_usd"] for r in found.scores if r["judge"] == "m1"} == {0.01}
    assert shell.json("study", "check")["ok"]

    back, other = tmp_path / "back", Shell(tmp_path / "other", capsys)
    shell.json("study", "export", "--out", back)
    other.json("study", "import", back, "--study", "copy")
    assert same_tables(other.tables("copy"), found)
    assert shell.json("study", "import", back, "--study", "study-1")["new"] == {"runs": 0, "scores": 0, "pairs": 0}
    assert same_tables(shell.tables("study-1"), found)


def test_a_reading_that_is_no_row_is_named_with_its_reason(shell):
    built = put(shell)
    run = next(x["id"] for x in built.lines if x["schema"] == builders.ROW_SCHEMA)
    base = {**next(x for x in built.lines if x.get("kind") == "score"), "run": run, "judge": "m1", "call": "9"}
    assert shell.app.log.append([
        {**base, "id": "none", "value": None},
        {**base, "id": "scale", "scale": "linear", "range": [0, 10], "value": 7},
        {**base, "id": "way", "better": "lower"},
        {**base, "id": "fine", "name": "style"}]).ok
    found = shell.tables("study-1")
    assert {e["id"]: e["reason"] for e in found.not_used} == {
        "none": adapter.NO_SCORE, "scale": adapter.SCALE, "way": adapter.DIRECTION}
    assert "fine" in {r["id"] for r in found.scores}
    assert "not used: none: the judge gave no score" in shell("study", "check")
    assert {e["id"] for e in shell.json("study", "check")["not_used"]} == {"none", "scale", "way"}


def test_a_reading_that_replaces_another_of_a_study_stands_alone(shell):
    built = put(shell)
    old = next(x for x in built.lines if x.get("kind") == "score" and x["judge"] == "ana")
    new = {**old, "id": "fixed", "value": 0.11, "replaces": old["id"], "at": "2026-12-30T00:00:00+00:00"}
    assert shell.app.log.append([new]).ok
    row = next(r for r in shell.tables("study-1").scores if r["id"] == "fixed")
    assert row["replaces"] == old["id"] and row["value"] == 0.11
    read, gone = C.live(shell.tables("study-1").scores)
    assert [e["id"] for e in gone] == [old["id"]]


@pytest.mark.parametrize("raw", [{}, {"replaces": None}])
def test_a_whole_record_that_its_line_corrects_is_a_correction(shell, tmp_path, raw):
    """A level by others: the line replaces an earlier one, and the record on it says only the new level."""
    folder = part(tmp_path, "one", ["baseline-01"])
    shell.json("study", "import", folder, "--study", "s")
    old = next(r for r in shell.tables("s").scores if r["component"] == "clarity" and r["judge"] == "judge-cheap")
    level = "poor" if old["value"] != "poor" else "ok"
    held = {x["id"]: x for x in shell.app.log.read()}[adapter.line_id("s", "score", old["id"])]
    new = {**held, "id": "theirs", "at": "2026-12-30T00:00:00+00:00", "replaces": held["id"], "raw": {
        **{k: v for k, v in old.items() if k != "replaces"}, **raw, "id": "theirs", "call": "theirs", "value": level,
        "observed_at": "2026-12-30T00:00:00+00:00"}}
    assert shell.app.log.append([new]).ok
    found = shell.tables("s")
    row = next(r for r in found.scores if r["id"] == "theirs")
    assert row["replaces"] == old["id"] and row["value"] == level
    read, gone = C.live(found.scores)
    assert old["id"] in {e["id"] for e in gone} and "theirs" in {r["id"] for r in read}
    assert shell.json("study", "check", "s")["ok"]


def test_a_comparison_that_its_line_corrects_is_a_correction(shell, tmp_path):
    shell.json("study", "import", SMALL, "--study", "s")
    old = shell.tables("s").pairs[0]
    held = {x["id"]: x for x in shell.app.log.read()}[adapter.line_id("s", "pair", old["id"])]
    new = {**held, "id": "theirs", "at": "2026-12-30T00:00:00+00:00", "replaces": held["id"],
           "raw": {**old, "id": "theirs", "call": "theirs", "verdict": "a" if old["verdict"] != "a" else "b"}}
    assert shell.app.log.append([new]).ok
    found = shell.tables("s")
    assert next(r for r in found.pairs if r["id"] == "theirs")["replaces"] == old["id"]
    assert [e["id"] for e in C.live(found.pairs, C.PAIRS_FILE)[1]] == [old["id"]]


# A study never feeds an experiment.


def test_a_study_on_the_runs_of_an_experiment_changes_nothing_of_it(shell, tmp_path, capsys):
    truth, plan = testing.a_truth(judges={"j1": builders.Reader(noise=0.05)}), builders.Plan(blocks=2)
    testing.define(shell.app, truth, plan)
    drawn = [builders.draw_run(truth, plan, r, 0, 3 * i) for i, r in enumerate(builders.planned(truth, plan))]
    assert shell.app.log.append([x for d in drawn for x in (d.row, *d.scores)]).ok
    before, shown = pipeline.look(shell.app, plan.id), shell.json("show")

    folder, runs = tmp_path / "study", [d.row for d in drawn]
    C.write_document(folder / "rubric.json", {"schema": C.SCHEMA_RUBRIC, "id": "rub", "version": "1", "components": [
        {"id": "quality", "scale": {"kind": "fraction"}}]})
    C.write_document(folder / "judges.json", {"schema": C.SCHEMA_JUDGES, "anchor": ["j1"], "judges": [
        {"id": "j1", "kind": "person"}]})
    C.write_lines(folder / C.RUNS_FILE, C.SCHEMA_RUNS, [
        {"run": r["id"], "input": r["task_id"], "arm": r["arm"], "simulated": False,
         "steps": [{"step": "final", "model": {"id": "m", "family": "f"}}]} for r in runs])
    C.write_lines(folder / C.SCORES_FILE, C.SCHEMA_SCORES, [
        {"id": f"x{n}", "run": r["id"], "step": "final", "component": "quality", "judge": "j1", "call": f"c{n}",
         "value": 0.01, "rubric": "rub@1", "observed_at": "2026-12-30T00:00:00+00:00"} for n, r in enumerate(runs)])
    report = shell.json("study", "import", folder, "--study", "s")
    assert report["new"] == {"runs": 0, "scores": len(runs), "pairs": 0}  # the runs are those of the experiment

    after = pipeline.look(shell.app, plan.id)
    assert after.state.used == before.state.used
    mine = [s for s in after.state.skipped if s not in before.state.skipped]
    assert len(mine) == len(runs) and {s["why"] for s in mine} == {readings.STUDY}
    assert replace(after.scores, skipped=()) == before.scores and before.scores.skipped == ()
    again = shell.json("show")
    assert again["judges"] == shown["judges"]
    for run in again["runs"]:  # they are shown, each with the reason it is not used
        assert [(r["used"], r["why"]) for r in run["readings"] if r["id"].startswith("s/")] == [(False, readings.STUDY)]
        run["readings"] = [r for r in run["readings"] if not r["id"].startswith("s/")]
    assert again["runs"] == shown["runs"]
    assert len(shell.tables("s").scores) == len(runs)


def test_a_reading_of_a_study_takes_the_place_of_none_of_an_experiment(shell):
    truth, plan = testing.a_truth(judges={"j1": builders.Reader(noise=0.05)}), builders.Plan(blocks=2)
    testing.define(shell.app, truth, plan)
    drawn = [builders.draw_run(truth, plan, r, 0, 3 * i) for i, r in enumerate(builders.planned(truth, plan))]
    assert shell.app.log.append([x for d in drawn for x in (d.row, *d.scores)]).ok
    before = pipeline.look(shell.app, plan.id)
    old = drawn[0].scores[0]
    new = {**old, "id": "of a study", "study": "s", "value": 0.0, "replaces": old["id"],
           "at": "2026-12-30T00:00:00+00:00"}
    assert shell.app.log.append([new]).ok
    after = pipeline.look(shell.app, plan.id)
    assert after.state.used == before.state.used
    assert [s["why"] for s in after.state.skipped] == [readings.STUDY]
