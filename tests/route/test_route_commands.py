"""The route commands on the fake live belief: each in text and `--json`, what each writes, and what each does when
something is wrong."""

from __future__ import annotations

import json

import pytest

from loopmath.contracts import answers
from tests.route.route_helpers import REPO, TARGET, Shell, designed_app, lines


@pytest.fixture
def shell(tmp_path, capsys):
    return Shell(designed_app(tmp_path / "home", {"live_belief": "fake"}), capsys)


@pytest.fixture
def empty(tmp_path, capsys):
    from loopmath.app import build

    return Shell(build({"live_belief": "fake"}, home=tmp_path / "empty"), capsys)


PICK = ("route", "pick", "--type", "feature", "--repo", REPO, "--target", TARGET)


def picks(app):
    return [x for x in lines(app, "decision") if x["did"] == "pick"]


def runs_in_log(app):
    return [x for x in lines(app) if x.get("schema") == "loopmath.harness-runs/0.1"]


# ---------------------------------------------------------------- pick
def test_pick_writes_one_decision_line_with_the_whole_answer(shell):
    answer = shell.json(*PICK)
    assert answer["schema"] == "loopmath.pick/1" and answer["id"].startswith("ans_")
    assert answers.seal({k: v for k, v in answer.items() if k != "id"})["id"] == answer["id"]
    [line] = picks(shell.app)
    assert line["answer"] == answer and line["by"] == "user" and line["experiment"] is None
    assert [c["key"] for c in answer["choices"]][0] == "goal"
    assert answer["fit"]["engine"] == "FakeLiveBelief" and answer["as_of"]["log"]


def test_pick_text_ends_with_the_ids_of_the_answer_and_the_line(shell):
    out = shell(*PICK)
    [line] = picks(shell.app)
    assert out.strip().splitlines()[-1] == f"pick: {line['answer']['id']} (written as {line['id']})"
    assert "Rule: heldout_perf>=2400" in out and "(of the log now)" in out


def test_pick_brief_is_short_and_written_whole(shell):
    brief = shell.json(*PICK, "--brief")
    assert brief["schema"] == "loopmath.pick/1" and brief["id"].startswith("ans_")
    assert {"reference", "choices", "goal", "rescue"} <= set(brief)
    assert "curve" not in brief and "candidates" not in brief
    [line] = picks(shell.app)
    assert line["answer"]["id"] == brief["id"] and "candidates" in line["answer"]


def test_pick_names_who_asked(shell):
    shell.json(*PICK, "--by", "agent")
    assert picks(shell.app)[0]["by"] == "agent"


def test_pick_on_an_empty_log_still_answers(empty):
    answer = empty.json("route", "pick", "--type", "feature", "--repo", REPO)
    assert answer["choices"] and answer["own_runs"] == 0


def test_pick_with_an_unknown_rule_writes_nothing(shell):
    shell("route", "pick", "--type", "feature", "--repo", REPO, "--rule", "nope", code=2)
    assert picks(shell.app) == []


def test_pick_without_a_task_type_is_a_user_error(shell):
    shell("route", "pick", "--repo", REPO, code=1)
    assert picks(shell.app) == []


# ---------------------------------------------------------------- start and finish
def started(shell, *extra):
    answer = shell.json(*PICK)
    out = shell.json("route", "start", "--pick", answer["id"], "--choice", "goal", "--base-commit", "a" * 40, *extra)
    return answer, out


def test_start_keeps_the_run_open_under_the_home_and_out_of_the_log(shell):
    answer, out = started(shell)
    assert out["schema"] == "loopmath.start/1" and out["pick"] == answer["id"] and out["choice"] == "goal"
    [run] = out["runs"]
    goal = next(c for c in answer["choices"] if c["key"] == "goal")
    assert run["config"] == goal["members"][0] and run["source"] == "alternative"
    doc = json.loads(open(run["path"]).read())
    assert doc["run"]["id"] == run["run"] and "/route/open/" in run["path"]
    assert doc["run"]["acceptance_rule"]["score"]["target"] == 2400
    assert not {"group_chain", "support", "notes"} & set(doc["run"]["task"])
    assert runs_in_log(shell.app) == [x for x in runs_in_log(shell.app) if x["id"] != run["run"]]


def test_start_text_names_the_run_its_workflow_and_what_comes_next(shell):
    answer = shell.json(*PICK)
    text = shell("route", "start", "--pick", answer["id"], "--choice", "goal")
    goal = next(c for c in answer["choices"] if c["key"] == "goal")
    first = text.splitlines()[0]
    assert first.startswith("run_") and goal["label"] in first and first.endswith("(alternative)")
    assert text.strip().splitlines()[-1] == "when the work is done: loopmath route finish --run RUN"


def test_finish_writes_one_run_line_with_the_document(shell):
    _, out = started(shell)
    run = out["runs"][0]["run"]
    before = len(runs_in_log(shell.app))
    done = shell.json("route", "finish", "--run", run, "--usd", "3.5", "--score", "heldout_perf=2500")
    assert done["schema"] == "loopmath.finish/1" and done["run"] == run and done["status"] == "done"
    assert done["outcome"] == "accepted" and done["usd"] == 3.5 and done["again"] is False
    mine = [x for x in runs_in_log(shell.app) if x["id"] == run]
    assert len(runs_in_log(shell.app)) == before + 1 and len(mine) == 1
    doc = json.loads(shell.app.log.attached(mine[0]["document"]["sha256"]))
    assert doc["run"]["id"] == run and doc["run"]["ended_at"]
    assert [s["value"] for s in doc["run"]["signals"] if s["name"] == "heldout_perf"] == [2500]
    from loopmath.contracts import pipeline

    pipeline.refresh(shell.app)
    assert shell.app.store.run(run)["run"]["id"] == run


def test_finish_text_names_the_outcome_and_the_dollars(shell):
    _, out = started(shell)
    text = shell("route", "finish", "--usd", "2", "--status", "failed")
    assert text.startswith(f"{out['runs'][0]['run']} finished: failed") and "$2" in text


def test_a_finished_run_cannot_be_finished_again(shell):
    _, out = started(shell)
    run = out["runs"][0]["run"]
    shell("route", "finish", "--run", run)
    shell("route", "finish", "--run", run, code=2)
    assert "finished already" in shell.err
    assert len([x for x in runs_in_log(shell.app) if x["id"] == run]) == 1


def test_finish_refuses_dollars_that_are_not_a_cost(shell):
    _, out = started(shell)
    for bad in ("-1", "nan", "inf"):
        shell("route", "finish", "--usd", bad, code=1)
    assert len(list((shell.app.home / "route" / "open").iterdir())) == 1


def test_finish_with_no_open_run_says_so(shell):
    shell("route", "finish", code=1)
    shell("route", "finish", "--run", "run_nothing", code=2)


def test_an_interrupted_finish_is_completed_by_the_same_finish(shell, monkeypatch):
    import os

    from loopmath.route import live

    _, out = started(shell)
    run = out["runs"][0]["run"]
    real = os.replace

    def broken(src, dst):
        if "/route/finished/" in str(dst):
            raise OSError("disk went away")
        return real(src, dst)

    monkeypatch.setattr(live.os, "replace", broken)
    shell("route", "finish", "--run", run, "--usd", "1", code=1)
    assert "run the same finish again" in shell.err
    monkeypatch.setattr(live.os, "replace", real)
    done = shell.json("route", "finish", "--run", run)
    assert done["again"] is True and done["usd"] == 1.0
    assert len([x for x in runs_in_log(shell.app) if x["id"] == run]) == 1


def test_a_run_that_fails_the_ocp_check_stays_open_and_out_of_the_log(shell):
    _, out = started(shell)
    run, path = out["runs"][0]["run"], out["runs"][0]["path"]
    doc = json.loads(open(path).read())
    doc["run"]["started_at"] = "not a time"
    open(path, "w").write(json.dumps(doc))
    shell("route", "finish", "--run", run, code=1)
    assert "stays open" in shell.err
    assert [x for x in runs_in_log(shell.app) if x["id"] == run] == []
    assert json.loads(open(path).read())["run"]["started_at"] == "not a time"


def test_start_from_a_config_and_a_source(shell):
    answer, out = started(shell)
    config = out["runs"][0]["config"]
    again = shell.json("route", "start", "--type", "feature", "--repo", REPO, "--config", config,
                       "--source", "user_edit")
    assert again["runs"][0]["config"] == config and again["runs"][0]["source"] == "user_edit"


def test_start_from_a_catalog_workflow_with_settings(shell):
    out = shell.json("route", "start", "--type", "bug_fix", "--repo", REPO, "--workflow", "solo",
                     "--set", "implement=codex:gpt-5.6-sol:high", "--source", "user_edit")
    [run] = out["runs"]
    assert run["pieces"] == ["implement"]
    assert run["piece_settings"][0]["model"] == "gpt-5.6-sol" and run["piece_settings"][0]["effort"] == "high"


def test_start_with_an_unknown_pick_writes_nothing(shell, tmp_path):
    shell("route", "start", "--pick", "ans_nothing", "--choice", "goal", code=2)
    assert not (tmp_path / "home" / "route" / "open").exists() or \
        list((tmp_path / "home" / "route" / "open").iterdir()) == []


def test_the_pair_choice_starts_two_runs_on_one_slate(shell):
    answer = shell.json(*PICK)
    if "pair" not in [c["key"] for c in answer["choices"]]:
        pytest.skip("the fake belief gives no pair choice; the journeys start one on the main belief")
    out = shell.json("route", "start", "--pick", answer["id"], "--choice", "pair")
    assert len(out["runs"]) == 2 and out["slate"]


# ---------------------------------------------------------------- budget
def test_budget_sets_the_cap_and_counts_the_finished_runs(shell):
    _, out = started(shell)
    shell("route", "finish", "--usd", "4")
    state = shell.json("route", "budget", "--usd", "20", "--period", "none")
    assert state["schema"] == "loopmath.budget/1" and state["cap_usd"] == 20.0 and state["period"] == "none"
    assert state["spent"]["runs_with_usd"] >= 1 and state["spent"]["usd"] >= 4.0
    assert state["remaining_usd"] == pytest.approx(20.0 - state["spent"]["usd"])
    text = shell("route", "budget")
    assert text.startswith("budget: $20.00 in total")


def test_budget_counts_an_open_run(shell):
    started(shell)
    assert shell.json("route", "budget")["spent"]["open_runs"] == 1


def test_budget_without_a_cap_says_how_to_set_one(empty):
    assert "no cap set" in empty("route", "budget")
    assert empty.json("route", "budget")["cap_usd"] is None


def test_budget_refuses_a_negative_cap(empty):
    empty("route", "budget", "--usd", "-1", code=1)


# ---------------------------------------------------------------- workflows, task types, plan
def test_workflows_lists_the_catalog(empty):
    assert "implement_review" in empty("route", "workflows")
    listed = json.loads(empty("route", "workflows", "list", "--json"))
    assert "implement_review" in json.dumps(listed)


def test_workflows_shows_a_configuration_of_the_log(shell):
    answer, out = started(shell)
    config = out["runs"][0]["config"]
    assert config in shell("route", "workflows", "show", config)
    shown = shell.json("route", "workflows", "show", config)
    assert config in json.dumps(shown)


def test_workflows_diff_and_validate(empty, tmp_path):
    assert empty("route", "workflows", "diff", "solo", "implement_review")
    bad = tmp_path / "bad.toml"
    bad.write_text("not = [toml")
    empty("route", "workflows", "validate", str(bad), code=1)


def test_task_types_in_text_and_json(empty):
    assert "bug_fix" in empty("route", "task-types")
    got = empty.json("route", "task-types")
    assert "bug_fix" in json.dumps(got)


def test_plan_answers_with_a_note_on_stderr(empty, tmp_path):
    backlog = tmp_path / "backlog.jsonl"
    backlog.write_text(json.dumps({"type": "feature", "repo": REPO, "title": "next task"}) + "\n")
    got = empty.json("route", "plan", "--backlog", backlog, "--budget-usd", "40", "--slate-size", "2",
                     "--members", "grid", "--max-slates", "1", "--target", TARGET)
    assert isinstance(got, dict) and "slates" in got
    assert "experimental" in empty.err
    assert empty("route", "plan", "--backlog", backlog, "--budget-usd", "10").startswith("Plan (goal+explore)")


def test_plan_without_the_backlog_file_is_not_found(empty, tmp_path):
    empty("route", "plan", "--backlog", tmp_path / "none.jsonl", "--budget-usd", "1", code=2)
