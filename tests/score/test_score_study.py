"""A judge study in the log: in from a folder, out to one, and never in an experiment."""

import json
import shutil
from dataclasses import replace

import pytest
from study_shell import SMALL, Shell, change_rows, rows_of, same_tables, simulated

from loopmath.contracts import builders, pipeline, readings, state, testing
from loopmath.eval import contracts as C
from loopmath.eval.adapters import log as adapter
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
