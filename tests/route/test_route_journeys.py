"""The four journeys of `tests/scenarios`, rewritten for the route commands, on the main live belief of the app.

The designed runs (two tasks of one type and repo, a score target of heldout_perf >= 2400) are put into the log as run
lines with their documents. What each old journey checked of `recommend`, `run start`, `run record` and `plan` is
checked here of `route pick`, `route start`, `route finish` and `route plan`:

- designed import: a pick naming the runs' models lists every recorded configuration as a candidate, `max` effort
  included; with no habit the reference is the best recorded workflow and nothing is called "your usual"; `route
  plan` answers with one JSON object and a note on stderr;
- plan target: the choices start with the goal, at most 5, numbered by option; the most likely workflow is a choice
  unless it is one already; the rescue retries the cheapest workflow with a chance of at least 70 percent; every
  choice has its chance within the attempts and nested bands; two picks of the same question on the same log give
  the same answer, the ids of the made-up task aside;
- skill journey, plan a task then record it: the brief has what the skill reads; the goal choice starts with its
  settings and keeps the rule of the pick; the run keeps the task as priced, not the view of it; finish takes the
  finished run in one call; the pair and a saved pick as the task file start runs too;
- builder journey: the pick in the log is the whole answer a page reads (choices by option, key and configuration,
  the goal's configuration, the rescue, the candidates with nested bands), and reading writes nothing.

What the old journeys checked of onboarding, `fit`, `status`, the results pages and the builder's server belongs to
other stations and is not here.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pytest

from loopmath import cmd
from tests.route.route_helpers import LUNA, REPO, SOL, TARGET, designed_app, designed_docs, lines

TITLE = "Feature task in example/bench to reach heldout_perf >= 2400"
PICK = ("route", "pick", "--type", "feature", "--repo", REPO, "--title", TITLE, "--target", TARGET)
BASE = "0123456789abcdef0123456789abcdef01234567"
LEVELS = ("50", "80", "90", "95")


class Calls:
    """Commands on one application, each giving (code, stdout, stderr)."""

    def __init__(self, app):
        self.app = app

    def __call__(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cmd.main([str(a) for a in argv], self.app)
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def json(self, *argv):
        code, out, err = self(*argv, "--json")
        assert code == 0, err
        return json.loads(out)


def recorded_ids() -> set[str]:
    return {d["run"]["configuration"]["id"] for d in designed_docs()}


def chance(numbers: dict | None) -> float:
    n = numbers or {}
    return ((n.get("p_reach") or n.get("p_success") or {}).get("mean")) or 0.0


def same_output(obj: dict) -> dict:
    """The answer with the ids of one call masked: its own id, the made-up task's, and the fit's (the log holds one
    more pick line at the second call, and the belief names its fit by the state of the log)."""
    text = re.sub(r"\b(tsk|ans)_[0-9A-Za-z]{24,26}\b", r"\1_ID", json.dumps(obj))
    text = re.sub(r"\bfit-[0-9a-f]{24}\b", "fit-ID", text)
    return json.loads(text)


def nested(band: dict) -> bool:
    held = [band[lvl] for lvl in LEVELS if lvl in band]
    return "80" in band and all(lo <= hi for lo, hi in held) and \
        all(o[0] <= i[0] <= i[1] <= o[1] for i, o in zip(held, held[1:]))


# ---------------------------------------------------------------- designed import
@pytest.fixture(scope="module")
def designed(tmp_path_factory):
    root = tmp_path_factory.mktemp("route-designed")
    call = Calls(designed_app(root / "home"))
    steps = {"pick": call.json(*PICK, "--models", f"{SOL},{LUNA}")}
    steps["pick_text"] = call(*PICK, "--models", f"{SOL},{LUNA}")[1]
    (root / "backlog.jsonl").write_text(json.dumps({"type": "feature", "repo": REPO, "title": "next task"}) + "\n")
    steps["plan"] = call("route", "plan", "--backlog", root / "backlog.jsonl", "--budget-usd", "40", "--slate-size",
                         "2", "--members", "grid", "--max-slates", "1", "--target", TARGET, "--json")
    return steps


def test_the_log_holds_eight_recorded_configurations():
    assert len(designed_docs()) == 16 and len(recorded_ids()) == 8


def test_pick_lists_every_recorded_configuration_including_max(designed):
    origins = {c["config"]["id"]: c["origin"] for c in designed["pick"]["candidates"]}
    missing = recorded_ids() - set(origins)
    assert not missing, f"recorded configurations that are not candidates: {sorted(missing)}"
    assert {origins[i] for i in recorded_ids()} == {"recorded"}
    efforts = {c["config"]["settings"]["implement"]["effort"] for c in designed["pick"]["candidates"]
               if c["origin"] == "recorded" and c["config"]["workflow"]["id"] == "solo"}
    assert "max" in efforts


def test_the_reference_is_the_best_recorded_workflow_and_nothing_is_your_usual(designed):
    pick = designed["pick"]
    assert pick["usual"] is None  # designed runs are not a habit
    ref = pick["reference"]
    recorded = [c for c in pick["candidates"] if c["origin"] == "recorded"]
    best = min(recorded, key=lambda c: (-c["prediction"]["p_success"]["mean"], c["prediction"]["cost"]["usd"]["mean"]))
    assert ref["kind"] == "best_recorded" and ref["from"] == "recorded"
    assert ref["config"]["id"] == best["config"]["id"]
    assert ref["text"] == f"no usual workflow; reference: your best recorded workflow ({ref['label']})"
    assert "your usual" not in json.dumps(pick).lower()
    assert "your usual" not in designed["pick_text"].lower()
    assert "No usual workflow; reference: your best recorded workflow (" in designed["pick_text"]


def test_route_plan_answers_one_json_object_with_a_note(designed):
    code, out, err = designed["plan"]
    assert code == 0, err
    assert isinstance(json.loads(out), dict)  # stdout stays one JSON object
    assert "loopmath plan is experimental and may change" in err


# ---------------------------------------------------------------- plan target
@pytest.fixture(scope="module")
def target(tmp_path_factory):
    root = tmp_path_factory.mktemp("route-target")
    app = designed_app(root / "home")
    call = Calls(app)
    steps = {"picks": [call.json(*PICK, "--brief") for _ in range(2)]}
    steps["pick"] = steps["picks"][1]
    steps["stored"] = next(x["answer"] for x in lines(app, "decision") if x["answer"]["id"] == steps["pick"]["id"])
    return steps


@pytest.fixture(scope="module")
def offered(tmp_path_factory):
    """The pick with the recorded workflows' models offered, so that the recorded workflow is in the rescue's pool."""
    from loopmath.recommend.commands import DEFAULT_MODELS

    root = tmp_path_factory.mktemp("route-offered")
    call = Calls(designed_app(root / "home"))
    recorded = {s["model"]["id"] for d in designed_docs() for s in d["run"]["configuration"]["settings"].values()}
    models = ",".join(dict.fromkeys([*DEFAULT_MODELS, *sorted(recorded)]))
    return call.json(*PICK, "--models", models)


def test_the_pick_gives_choices_with_a_goal(target):
    keys = [c["key"] for c in target["pick"]["choices"]]
    assert keys and keys[0] == "goal"


def test_choices_are_numbered_by_option_in_array_order(target):
    choices = target["pick"]["choices"]
    assert 1 <= len(choices) <= 5
    assert [c["option"] for c in choices] == list(range(1, len(choices) + 1))


def test_the_most_likely_workflow_is_a_choice(target):
    choices, candidates = target["pick"]["choices"], target["stored"]["candidates"]
    top = max(chance(c.get("numbers")) for c in candidates)
    best = {c["config"]["id"] for c in candidates if chance(c.get("numbers")) == top}
    others = {c.get("config") for c in choices if c["key"] != "most_likely"}
    likely = [c for c in choices if c["key"] == "most_likely"]
    if best & others:
        assert not likely  # skipped when it is already another choice
    else:
        assert len(likely) == 1 and likely[0]["config"] in best
        assert likely[0]["title"] == "Run the workflow most likely to reach the target"


def test_the_rescue_retries_the_cheapest_workflow_with_a_chance_of_at_least_70_percent(target):
    rescue, candidates = target["pick"]["rescue"], target["stored"]["candidates"]
    assert rescue["kind"] == "retry"
    assert (rescue["decay"], rescue["max_attempts"], rescue["min_chance"]) == (0.5, 3, 0.7)
    sure = [c for c in candidates if c.get("origin") == "recorded" and chance(c.get("numbers")) >= 0.7]
    assert sure, "the designed runs should hold a recorded workflow with a chance of at least 0.7"
    assert rescue["chance"]["mean"] >= 0.7
    retired = {c["config"]["id"] for c in candidates if "(retired model)" in c.get("label", "")}
    assert rescue["config"] not in retired
    assert 0.0 < rescue["p_accepted"] <= 1.0


def test_the_rescue_is_no_dearer_than_an_offered_recorded_workflow(offered):
    rescue, candidates = offered["rescue"], offered["candidates"]
    assert rescue["kind"] == "retry" and rescue["chance"]["mean"] >= 0.7
    sure = [c for c in candidates if c.get("origin") == "recorded" and chance(c.get("numbers")) >= 0.7
            and "(retired model)" not in c.get("label", "")]
    assert sure, "with its model offered, the recorded workflow should be a candidate with a chance of at least 0.7"
    assert rescue["run_cost_usd"] <= min(c["numbers"]["run_cost_usd"]["mean"] for c in sure) + 1e-6


def test_every_choice_has_the_chance_within_the_attempts(target):
    pick = target["pick"]
    for c in pick["choices"]:
        within = c["p_accepted_within"]
        assert within["attempts"] == pick["rescue"]["max_attempts"]
        assert within["lo"] <= within["mean"] <= within["hi"] <= 1.0
        assert within["mean"] >= c["chance"]["mean"] - 1e-9


def test_every_choice_has_bands_in_the_log_and_not_in_the_brief(target):
    assert all("bands" not in c for c in target["pick"]["choices"])
    for c in target["stored"]["choices"]:
        for name in ("chance", "run_cost_usd", "cost_per_accepted_usd"):
            band = c["bands"][name]
            assert "80" in band and band["80"][0] <= band["80"][1]
            levels = [lvl for lvl in LEVELS if lvl in band]
            widths = [band[lvl][1] - band[lvl][0] for lvl in levels]
            assert widths == sorted(widths)


def test_two_picks_of_the_same_question_give_the_same_answer(target):
    a, b = target["picks"]
    assert same_output(a) == same_output(b)


# ---------------------------------------------------------------- plan a task, then record it
@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    root = tmp_path_factory.mktemp("route-planned")
    app = designed_app(root / "home")
    call = Calls(app)
    steps = {"brief": call(*PICK, "--base-commit", BASE, "--json", "--brief")}
    ans = json.loads(steps["brief"][1])["id"]
    steps["stored"] = next(x["answer"] for x in lines(app, "decision") if x["answer"]["id"] == ans)
    steps["start"] = call("route", "start", "--pick", ans, "--choice", "goal", "--base-commit", BASE, "--json")
    run = json.loads(steps["start"][1])["runs"][0]
    steps["run_doc"] = json.loads(Path(run["path"]).read_text())
    steps["finish"] = call("route", "finish", "--run", run["run"], "--usd", "4.2", "--score", "heldout_perf=2500",
                           "--json")
    steps["run"], steps["lines"] = run, lines(app)
    steps["pair"] = call("route", "start", "--pick", ans, "--choice", "pair", "--base-commit", BASE, "--json")
    saved = root / "pick.json"
    saved.write_text(call(*PICK, "--base-commit", BASE, "--json")[1])
    steps["saved"] = json.loads(saved.read_text())
    steps["from_file"] = call("route", "start", "--task-file", saved, "--config", run["config"], "--source",
                              "alternative", "--json")
    return steps


def as_json(step):
    code, out, err = step
    assert code == 0, err
    return json.loads(out)


def test_plan_brief_has_what_the_skill_reads(planned):
    brief = as_json(planned["brief"])
    assert brief["schema"] == "loopmath.pick/1"
    assert {"id", "reference", "choices", "goal", "rescue"} <= set(brief)
    assert "curve" not in brief and "candidates" not in brief
    assert [c["key"] for c in brief["choices"]][0] == "goal" and len(brief["choices"]) <= 5
    assert brief["reference"]["kind"] == "best_recorded" and "your usual" not in json.dumps(brief).lower()
    assert len(planned["brief"][1]) < 14_000
    assert all("bands" not in c for c in brief["choices"]) and "bands" not in brief["reference"]["numbers"]


def test_plan_starts_the_goal_choice_with_its_settings(planned):
    start = as_json(planned["start"])
    goal = next(c for c in planned["stored"]["choices"] if c["key"] == "goal")
    assert start["choice"] == "goal" and start["slate"] is None and len(start["runs"]) == 1
    run = start["runs"][0]
    assert run["config"] == goal["members"][0] and run["label"] == goal["label"]
    assert run["source"] == "alternative"  # the reference is the best recorded workflow, not a habit
    assert [p["piece"] for p in run["piece_settings"]] == run["pieces"]
    assert all(p["harness"] and p["model"] and p["effort"] for p in run["piece_settings"])


def test_a_run_keeps_the_task_as_priced_not_the_view_of_it(planned):
    view = {"group_chain", "support", "horizon", "inherited_features", "notes"}
    assert {"group_chain", "support"} <= set(as_json(planned["brief"])["task"])
    started = [(planned["run_doc"], planned["stored"]["task"]["id"])]
    started += [(json.loads(Path(r["path"]).read_text()), planned["stored"]["task"]["id"])
                for r in as_json(planned["pair"])["runs"]]
    started += [(json.loads(Path(r["path"]).read_text()), planned["saved"]["task"]["id"])
                for r in as_json(planned["from_file"])["runs"]]
    assert len(started) == 4
    for doc, task_id in started:
        task = doc["run"]["task"]
        assert not view & set(task) and task["id"] == task_id


def test_plan_run_keeps_the_rule_the_pick_was_made_for(planned):
    rule = planned["run_doc"]["run"]["acceptance_rule"]
    stored = planned["stored"]["rule"]
    assert rule["score"]["name"] == stored["score"]["name"] == "heldout_perf"
    assert rule["score"]["target"] == stored["score"]["target"] == 2400 and rule["requires"] == stored["requires"]
    assert planned["run_doc"]["run"]["configuration"]["rec"] == planned["stored"]["id"]


def test_finish_takes_the_finished_run_in_one_call(planned):
    done = as_json(planned["finish"])
    assert done["schema"] == "loopmath.finish/1" and done["run"] == planned["run"]["run"]
    assert done["outcome"] == "accepted" and done["usd"] == 4.2
    mine = [x for x in planned["lines"] if x.get("id") == planned["run"]["run"]]
    assert len(mine) == 1 and mine[0]["document"]["sha256"] == done["line"]["document"]["sha256"]


# ---------------------------------------------------------------- what a page reads of the pick
@pytest.fixture(scope="module")
def page(tmp_path_factory):
    root = tmp_path_factory.mktemp("route-page")
    app = designed_app(root / "home")
    call = Calls(app)
    pick = call.json(*PICK)

    def held():
        """The log and every file of the home but the store, a cache folded from the log."""
        home = root / "home"
        files = sorted((str(p.relative_to(home)), p.stat().st_size) for p in home.rglob("*")
                       if p.is_file() and p.relative_to(home).parts[0] != "store")
        return lines(app), files

    before = held()
    reads = [call(*argv) for argv in (("route", "workflows"), ("route", "task-types"), ("route", "budget"))]
    return {"pick": pick, "line": next(x for x in lines(app, "decision") if x["did"] == "pick"), "reads": reads,
            "before": before, "after": held()}


def test_the_pick_in_the_log_is_the_whole_answer(page):
    assert page["line"]["answer"] == page["pick"]
    pick = page["pick"]
    goal = next(c for c in pick["choices"] if c["key"] == "goal")
    assert pick["goal"]["config"] == goal["config"] and pick["rescue"]["text"]
    assert [(c["option"], c["key"]) for c in pick["choices"]] == \
        [(i + 1, c["key"]) for i, c in enumerate(pick["choices"])]
    assert goal["config"] in {c["config"]["id"] for c in pick["candidates"]}


def test_every_number_of_the_pick_has_nested_bands(page):
    pick = page["pick"]
    for name in ("chance", "run_cost_usd", "cost_per_accepted_usd"):
        for c in pick["choices"]:
            assert nested(c["bands"][name]), (c["key"], name)
        for c in pick["candidates"]:
            assert nested(c["numbers"]["bands"][name]), (c["config"]["id"], name)


def test_reading_writes_nothing(page):
    assert all(code == 0 for code, _, _ in page["reads"])
    assert page["before"] == page["after"]
