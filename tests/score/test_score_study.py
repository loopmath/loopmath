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
