"""A judge study made from an experiment's own runs and score lines: each run is recorded once, for both."""

import json

import pytest
from study_shell import Shell

from loopmath import cmd
from loopmath.contracts import pipeline, state

AT = "2026-12-02T10:00:00+00:00"
EXPERIMENT = {"id": "desk", "tasks": {"ids": ["t1", "t2", "t3"]},
              "candidates": [{"name": "base", "base": True, "parts": {"worker.model": "m-small"}},
                             {"name": "big", "parts": {"worker.model": "m-large"}}],
              "goal": {"kind": "best_under_cost", "score": "quality"},
              "scoring": [{"name": "quality", "scale": "fraction"}, {"name": "first_try", "scale": "fraction"}],
              "judges": [{"id": "rubric", "by": "program", "score": "quality"},
                         {"id": "gate", "by": "program", "score": "first_try"}]}
RUBRIC = {"schema": "loopmath.eval-rubric/1", "id": "desk", "version": "1", "steps": ["work", "final"],
          "components": [
              {"id": "first_try", "title": "First drafts passed", "scale": {"kind": "linear", "range": [0, 1]},
               "applies_to": ["work"]},
              {"id": "label", "title": "Right label", "scale": {"kind": "linear", "range": [0, 1]},
               "applies_to": ["final"]},
              {"id": "quality", "title": "Overall", "role": "overall", "scale": {"kind": "linear", "range": [0, 1]},
               "applies_to": ["final"]}]}
JUDGES = {"schema": "loopmath.eval-judges/1", "judges": [{"id": "rubric", "kind": "program"},
                                                         {"id": "gate", "kind": "program"}]}


def stage(role, model, usd=0.01, **more):
    return {"role": role, "model": model, "effort": "low", "cost": {"usd": usd}, **more}


def a_row(ident, task, arm, pair, worker, *, status="done", turned_away=False):
    stages = [stage("door_keeper", "m-gate")]
    if not turned_away:
        stages += [stage("planner", "m-plan"), stage("worker", worker), stage("worker", worker),
                   stage("classifier", "m-label")]
    return {"schema": "loopmath.harness-runs/0.1", "id": ident, "experiment": "desk", "task_id": task, "arm": arm,
            "pair": pair, "chosen": {"by": "plan", "p": None, "predicted": None}, "status": status,
            "stages": stages, "started_at": AT, "ended_at": AT}


def a_score(run, judge, name, value, *, criterion=None, step=None, usd=None):
    line = {"schema": "loopmath.log/0.1", "kind": "score", "id": f"{run}/{judge}/{criterion or name}", "run": run,
            "judge": judge, "by": "program", "name": name, "value": value, "scale": "fraction", "at": AT}
    line.update({k: v for k, v in (("criterion", criterion), ("step", step)) if v is not None})
    if usd is not None:
        line["cost"] = {"usd": usd}
    return line


ROWS = [a_row("r1", "t1", "base", "t1#1", "m-small"), a_row("r2", "t1", "big", "t1#1", "m-large"),
        a_row("r3", "t2", "base", "t2#1", "m-small"), a_row("r4", "t2", "big", "t2#1", "m-large"),
        a_row("r5", "t3", "base", "t3#1", "m-small", turned_away=True),
        a_row("r6", "t3", "big", "t3#1", "m-large", status="failed")]
SCORES = [line for run, q in (("r1", 0.5), ("r2", 1.0), ("r3", 0.0), ("r4", 1.0), ("r5", 1.0)) for line in (
    a_score(run, "rubric", "quality", q), a_score(run, "rubric", "quality", float(q > 0), criterion="label"))]
SCORES += [a_score("r1", "gate", "first_try", 0.5, step="work"), a_score("r2", "gate", "first_try", 1.0, step="work"),
           a_score("r1", "sim-person", "accepted", 1, usd=0.002)]


def main(app, *argv, code=0):
    try:
        got = cmd.main([*map(str, argv)], app)
    except SystemExit as exc:
        got = exc.code
    assert got == code, argv


@pytest.fixture
def shell(tmp_path, capsys):
    made = Shell(tmp_path / "home", capsys)
    files = {"experiment.json": json.dumps(EXPERIMENT), "rubric.json": json.dumps(RUBRIC),
             "judges.json": json.dumps(JUDGES),
             "rows.jsonl": "".join(json.dumps(r) + "\n" for r in ROWS),
             "scores.jsonl": "".join(json.dumps(s) + "\n" for s in SCORES)}
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    main(made.app, "experiment", "define", "--file", tmp_path / "experiment.json")
    main(made.app, "record", "add", tmp_path / "rows.jsonl")
    main(made.app, "score", "add", tmp_path / "scores.jsonl")
    made.files = tmp_path
    return made


def make(shell, *more, code=0):
    f = shell.files
    if code:
        return shell("study", "from-experiment", "desk", "--study", "desk-steps", "--rubric", f / "rubric.json",
                     "--judges", f / "judges.json", *more, code=code)
    return shell.json("study", "from-experiment", "desk", "--study", "desk-steps", "--rubric", f / "rubric.json",
                      "--judges", f / "judges.json", *more)


def describe(shell):
    return json.loads(shell_main_out(shell, "describe", "--experiment", "desk", "--json"))


def shell_main_out(shell, *argv):
    shell.capsys.readouterr()
    main(shell.app, *argv)
    return shell.capsys.readouterr().out


def test_the_runs_become_the_study_runs_with_a_step_for_each_step_of_the_rubric(shell):
    said = make(shell)
    assert said["new"] == {"runs": 0, "scores": 12, "pairs": 0}  # the runs are the experiment's own lines
    found = shell.tables("desk-steps")
    runs = {r["run"]: r for r in found.runs}
    assert sorted(runs) == ["r1", "r2", "r3", "r4", "r5"]  # r6 failed and gave nothing to judge
    assert [(s["step"], s["model"]["id"]) for s in runs["r2"]["steps"]] == [("work", "m-large"), ("final", "m-label")]
    assert (runs["r1"]["input"], runs["r1"]["arm"], runs["r1"]["cost_usd"]) == ("t1", "base", pytest.approx(0.05))
    # turned away at the door: its steps are its arm's, since every run of an arm runs one config, and final is the
    # piece the arm's runs end on, not the door keeper the run stopped at
    assert [(s["step"], s["model"]["id"]) for s in runs["r5"]["steps"]] == [("work", "m-small"), ("final", "m-label")]
    assert not any(r["simulated"] for r in found.runs)


def test_the_readings_are_the_listed_judges_on_the_rubrics_components_at_their_steps(shell):
    make(shell)
    found = shell.tables("desk-steps")
    got = sorted((r["run"], r["step"], r["component"], r["judge"]) for r in found.scores)
    assert ("r1", "work", "first_try", "gate") in got and ("r2", "final", "label", "rubric") in got
    assert ("r1", "final", "quality", "rubric") in got
    assert not any(judge == "sim-person" for *_, judge in got)  # not in judges.json
    assert len(got) == 12


def test_a_second_making_writes_nothing_and_new_runs_come_in_later(shell, tmp_path):
    make(shell)
    assert make(shell)["log"]["written"] == 0
    late = [a_row("r7", "t3", "big", "t3#2", "m-large")]
    (tmp_path / "late.jsonl").write_text(json.dumps(late[0]) + "\n" +
                                         json.dumps(a_score("r7", "rubric", "quality", 1.0)) + "\n", encoding="utf-8")
    main(shell.app, "record", "add", tmp_path / "late.jsonl")
    said = make(shell)
    assert said["new"] == {"runs": 0, "scores": 1, "pairs": 0}
    assert "r7" in {r["run"] for r in shell.tables("desk-steps").runs}


def test_the_study_never_counts_for_the_experiment(shell):
    before = describe(shell)
    make(shell)
    after = describe(shell)
    for one, two in zip(before["candidates"], after["candidates"]):
        assert (one["name"], one["quality"]) == (two["name"], two["quality"])
    held = [r for doc in shell.app.store.runs("desk") for r in state.readings_of(doc) if r.get("study")]
    assert len(held) == 12


def test_a_step_can_name_the_piece_that_makes_it(shell):
    make(shell, "--step", "final=work")
    runs = {r["run"]: r for r in shell.tables("desk-steps").runs}
    assert [(s["step"], s["model"]["id"]) for s in runs["r2"]["steps"]] == [("work", "m-large"), ("final", "m-large")]


def test_a_step_no_run_of_an_arm_made_is_refused_whole(shell):
    stamp = shell.stamp()
    out = make(shell, "--step", "work=review", code=1)
    assert "no run of 'base' has a stage for the step 'work'" in shell.err + out and "--step work=PIECE" in shell.err
    assert shell.stamp() == stamp


@pytest.mark.parametrize("given, said", [("final", "give STEP=PIECE"), ("draft=plan", "the rubric has no step 'draft'")])
def test_a_step_option_that_cannot_be_used_is_refused(shell, given, said):
    make(shell, "--step", given, code=1)
    assert said in shell.err


def test_an_experiment_that_is_not_there(shell):
    f = shell.files
    shell("study", "from-experiment", "nope", "--study", "s", "--rubric", f / "rubric.json", "--judges",
          f / "judges.json", code=2)
    assert "there is no experiment 'nope'" in shell.err
    pipeline.refresh(shell.app)


def test_a_simulated_run_is_refused_unless_simulated_runs_are_allowed(shell, tmp_path):
    made = a_row("r8", "t3", "big", "t3#3", "m-large")
    made["ext"] = {"dev.loopmath.simulate": {"seed": 1}}
    (tmp_path / "sim.jsonl").write_text(json.dumps(made) + "\n", encoding="utf-8")
    main(shell.app, "record", "add", tmp_path / "sim.jsonl")
    stamp = shell.stamp()
    make(shell, code=1)
    assert "simulated runs; --allow-simulated takes them" in shell.err and shell.stamp() == stamp
    make(shell, "--allow-simulated")
    runs = {r["run"]: r for r in shell.tables("desk-steps").runs}
    assert runs["r8"]["simulated"] and not runs["r1"]["simulated"]


def test_a_reading_at_a_step_its_component_is_not_scored_at_is_refused_with_the_way_on(shell, tmp_path):
    (tmp_path / "late.jsonl").write_text(json.dumps(a_score("r3", "gate", "first_try", 1.0)) + "\n", encoding="utf-8")
    main(shell.app, "score", "add", tmp_path / "late.jsonl")
    make(shell, code=1)
    assert "score line 'r3/gate/first_try' of run 'r3': the component 'first_try' is not scored at step 'final'" \
        in shell.err
    assert '"replaces": "r3/gate/first_try"' in shell.err


def test_a_run_with_no_stages_takes_its_arms_setting_for_every_step(shell, tmp_path):
    bare = a_row("r9", "t3", "big", "t3#4", "m-large")
    del bare["stages"]
    bare.update(model="m-large", effort="low", cost={"usd": 0.02})
    (tmp_path / "bare.jsonl").write_text(json.dumps(bare) + "\n" +
                                         json.dumps(a_score("r9", "rubric", "quality", 0.5)) + "\n", encoding="utf-8")
    main(shell.app, "record", "add", tmp_path / "bare.jsonl")
    make(shell)
    runs = {r["run"]: r for r in shell.tables("desk-steps").runs}
    assert [s["step"] for s in runs["r9"]["steps"]] == ["work", "final"]


def test_a_corrected_reading_is_carried_with_what_it_replaces(shell, tmp_path):
    make(shell)
    fixed = {**a_score("r3", "rubric", "quality", 0.25), "id": "r3/rubric/quality-2", "replaces": "r3/rubric/quality"}
    (tmp_path / "fix.jsonl").write_text(json.dumps(fixed) + "\n", encoding="utf-8")
    main(shell.app, "score", "add", tmp_path / "fix.jsonl")
    assert make(shell)["new"]["scores"] == 1
    got = [r for r in shell.tables("desk-steps").scores if r["run"] == "r3" and r["component"] == "quality"]
    assert any(r.get("replaces") for r in got)
