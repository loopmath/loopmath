"""The experiment's input file, its flow document, and the way back."""

import copy
import json

import pytest

from loopmath.contracts import builders, ext, lines, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts.canon import canonical
from loopmath.ocp import conformance
from loopmath.ocp.canonical import flow_digest

LINEAR = [{"name": "quality", "scale": "linear", "range": [1, 5], "better": "higher"}]
GOALS = [
    ({"kind": "best_under_cost"}, {"kind": "best_quality"}),
    ({"kind": "best_under_cost", "score": "quality", "cost_cap_usd": 0.5},
     {"kind": "best_under_cost", "cost_cap_usd": 0.5}),
    ({"kind": "cheapest_within_margin", "margin": 0.4}, {"kind": "cheapest_within_margin", "margin": 0.1}),
    ({"kind": "cost_per_accepted", "accept_at": 4}, {"kind": "cost_per_accepted"}),
]
BASES = [[{"name": "old", "base": True, "parts": {"model": "gpt-5.4"}}, {"name": "new"}],
         [{"name": "one"}, {"name": "two", "parts": {"prompt": "v3", "agent": "codex"}}]]


def given(goal, candidates=BASES[0], **more):
    return {"id": "exp-1", "tasks": {"ids": ["t1", "t2", "t3"], "held_back": ["t3"], "ref": "set-a"},
            "candidates": candidates, "goal": goal, "scoring": LINEAR, "judges": [{"id": "j1", "by": "model"}], **more}


@pytest.mark.parametrize("candidates", BASES)
@pytest.mark.parametrize("goal, objective", GOALS)
def test_round_trip(goal, objective, candidates):
    stated = given(goal, candidates)
    doc = experiments.from_input(stated)
    assert [f for f in conformance.validate_doc(doc) if f.level == "error"] == [] and ext.check_ext(doc) == []
    assert doc["flow"]["digest"] == flow_digest(doc["flow"]) and doc["flow"]["version"] == 1
    assert doc["flow"]["objective"] == {"score": "quality", **objective}
    found = experiments.read(json.loads(canonical(doc)))
    assert found.goal.kind == goal["kind"] and found.goal.score == "quality"
    assert found.goal.base == ("old" if candidates is BASES[0] else None) == found.base
    assert found.goal.cost_cap_usd == goal.get("cost_cap_usd")
    assert found.goal.margin == (0.1 if "margin" in goal else None)
    assert found.goal.accept_at == (0.75 if "accept_at" in goal else None)
    assert found.tasks == ("t1", "t2") and found.held_back == ("t3",) and found.held_back_use == "last"
    assert found.names == tuple(c["name"] for c in candidates)
    assert [dict(c.parts) for c in found.candidates] == [c.get("parts") or {} for c in candidates]
    assert found.input == stated and found.digest == doc["flow"]["digest"] and not found.refused
    assert experiments.from_input(found.input) == doc, "a new experiment can be made from it"


def test_the_same_input_gives_the_same_bytes_and_is_not_changed():
    stated = given(GOALS[2][0])
    before = copy.deepcopy(stated)
    assert canonical(experiments.from_input(stated)) == canonical(experiments.from_input(stated))
    assert stated == before


def test_units_are_changed_once():
    lower = [{"name": "quality", "scale": "linear", "range": [0, 10], "better": "lower"}]
    doc = experiments.from_input(given({"kind": "cost_per_accepted", "accept_at": 2}, scoring=lower))
    assert experiments.read(doc).goal.accept_at == 0.8
    assert doc["flow"]["acceptance_rule"]["score"] == {"name": "quality", "target": 0.8, "better": "higher",
                                                       "scale": "fraction"}
    per_point = experiments.from_input(given({"kind": "best_under_cost"}, usd_per_point=0.25))
    assert experiments.read(per_point).usd_per_point == 1.0, "0.25 for one point of 1 to 5 is 1 for the whole range"
    per_accepted = experiments.from_input(given({"kind": "cost_per_accepted", "accept_at": 4}, usd_per_point=0.25))
    assert experiments.read(per_accepted).usd_per_point == 0.25


def test_an_input_with_no_budget_has_a_planned_size():
    assert experiments.read(experiments.from_input(given(GOALS[0][0]))).budget == {"usd": None, "runs": 60}
    found = experiments.read(experiments.from_input(given(GOALS[0][0], budget={"usd": 5})))
    assert found.budget == {"usd": 5, "runs": 60}
    assert experiments.read(experiments.from_input(given(GOALS[0][0], budget={"runs": 9}))).budget["runs"] == 9


def test_an_input_with_no_judge_has_the_outcome():
    stated = given(GOALS[0][0])
    del stated["judges"]
    found = experiments.read(experiments.from_input(stated))
    assert [(j.id, j.by, j.score) for j in found.judges] == [("outcome", "program", "quality")]


def test_scripted_judge_alias_gives_the_released_flow():
    stated = given(GOALS[0][0], judges=[{"id": "script", "by": "program"}])
    doc = experiments.from_input(stated)
    assert doc["flow"]["digest"] == "flw_04e5debbd1a4"  # v0.5.0
    alias = given(GOALS[0][0], judges=[{"id": "script", "by": "command"}])
    assert experiments.from_input(alias) == doc and alias["judges"][0]["by"] == "command"
    assert doc["flow"]["judges"][0]["kind"] == "command"
    assert experiments.read(doc).judges[0].by == "program"


def test_held_back_use():
    stated = given(GOALS[0][0])
    assert experiments.read(experiments.from_input({**stated, "held_back_use": "none"})).held_back_use == "none"
    stated["tasks"] = {"ids": ["t1"]}
    assert experiments.read(experiments.from_input(stated)).held_back_use == "none"


@pytest.mark.parametrize("change, says", [
    ({"margn": 1}, "margn: unknown member"), ({"goal": {"kind": "best_under_cost", "margn": 1}}, "did you mean"),
    ({"candidates": [{"name": "a", "part": {}}]}, "candidates.0.part: unknown member (did you mean 'parts'?)"),
    ({"tasks": {"ids": ["t1"], "holdback": []}}, "tasks.holdback"), ({"tasks": None}, "tasks"), ({"tasks": {}}, "ids"),
    ({"tasks": {"ids": ["t1", "t1"]}}, "twice"), ({"tasks": {"ids": ["t1"], "held_back": ["t2"]}}, "t2"),
    ({"tasks": {"ids": ["t1"], "held_back": ["t1"]}}, "not held back"), ({"id": "a/b"}, "id"), ({"id": ""}, "id"),
    ({"candidates": []}, "candidates"), ({"candidates": [{"name": "a"}, {"name": "a"}]}, "twice"),
    ({"candidates": [{"name": "a", "base": True}, {"name": "b", "base": True}]}, "at most one is the base"),
    ({"candidates": [{"name": "a", "cost_hint_usd": -1}]}, "cost_hint_usd"), ({"goal": None}, "goal"),
    ({"goal": {"kind": "cheapest"}}, "goal.kind"), ({"goal": {"kind": "cheapest_within_margin"}}, "goal.margin"),
    ({"goal": {"kind": "best_under_cost", "margin": 1}}, "goal.margin"),
    ({"goal": {"kind": "best_under_cost", "cost_cap_usd": 0}}, "cost_cap_usd"),
    ({"goal": {"kind": "cost_per_accepted"}}, "accept_at"),
    ({"goal": {"kind": "cost_per_accepted", "accept_at": 9}}, "from 1 to 5"),
    ({"goal": {"kind": "best_under_cost", "score": "qualty"}}, "did you mean"), ({"scoring": []}, "scoring"),
    ({"scoring": [{"name": "quality", "scale": "linear"}]}, "range"), ({"judges": []}, "judges"),
    ({"scoring": [{"name": "quality", "scale": "fraction", "range": [0, 10]}]}, "range"),
    ({"judges": [{"id": "j", "by": "robot"}]}, "by"), ({"judges": [{"id": "j"}, {"id": "j"}]}, "twice"),
    ({"budget": {"runs": 0}}, "budget.runs"), ({"budget": {"usd": -1}}, "budget.usd"), ({"budget": {"hours": 1}}, "hours"),
    ({"sure": 1.0}, "sure"), ({"sure": 0.5}, "sure"), ({"min_runs": 0}, "min_runs"), ({"seed": 1.5}, "seed"),
    ({"usd_per_point": -1}, "usd_per_point"), ({"held_back_use": "select"}, "held_back_use"),
    ({"criteria": {"tone": -1}}, "criteria"), ({"criteria": {"tone": 0}}, "criteria"),
    ({"task_weights": {"t9": 1}}, "t9"), ({"task_weights": {"t1": 0}}, "task_weights"),
    ({"goal": {"kind": "cheapest_within_margin", "margin": 0}}, "margin"),
])
def test_an_input_that_is_refused_says_where(change, says):
    with pytest.raises(experiments.BadInput) as raised:
        experiments.from_input({**given(GOALS[0][0]), **change})
    assert says in str(raised.value)


HALF = "a\udcffb"  # half of a character, as JSON can spell it and no file can hold it


@pytest.mark.parametrize("change, says", [
    ({"goal": {"kind": "best_under_cost", "score": ["quality"]}}, "goal.score"),
    ({"goal": {"kind": "best_under_cost", "score": {"quality": 1}}}, "goal.score"),
    ({"judges": [{"id": "j1", "score": ["quality"]}]}, "judges.0.score"),
    ({"judges": [{"id": "j1", "score": {"quality": 1}}]}, "judges.0.score"),
    ({"tasks": {"ids": [1, 2, 3]}, "task_weights": {"1": 2.0}}, "tasks.ids: a list of task ids"),
    ({"tasks": {"ids": [1, "t2"]}, "task_weights": {"t9": 2.0}}, "tasks.ids: a list of task ids"),
    ({"tasks": {"ids": [["t1"], {"t": 2}]}, "task_weights": {"t9": 2.0}}, "tasks.ids: a list of task ids"),
    ({"id": HALF}, "id: text that cannot be written as UTF-8"),
    ({"tasks": {"ids": ["t1", HALF]}}, "tasks.ids.1: text that cannot be written"),
    ({"scoring": [{**LINEAR[0], "name": HALF}]}, "scoring.0.name: text that cannot be written"),
    ({"candidates": [{"name": HALF}]}, "candidates.0.name: text that cannot be written"),
    ({"candidates": [{"name": "a", "parts": {"model": HALF}}]}, "candidates.0.parts.model: text that cannot"),
    ({"candidates": [{"name": "a", "parts": {HALF: "x"}}]}, "candidates.0.parts: the name of a member cannot"),
    ({"judges": [{"id": HALF}]}, "judges.0.id: text that cannot be written"),
    ({"note": HALF}, "note: text that cannot be written"),
])
def test_an_input_nobody_planned_for_is_refused_by_its_member_and_never_raises_another_error(change, says):
    stated = {**given(GOALS[0][0]), **change}
    assert any(says in p for p in experiments.input_problems(stated)), experiments.input_problems(stated)
    with pytest.raises(experiments.BadInput):
        experiments.from_input(stated)


def test_dollars_for_a_point_times_the_range_have_a_largest_value_too():
    """The score goes from 1 to 5, so dollars for a point are multiplied by 4 on the way into the document."""
    for goal in ({"kind": "best_under_cost"}, {"kind": "cheapest_within_margin", "margin": 0.4}):
        assert "usd_per_point: over the range of the score, 1 to 5, it comes to 4e+15 dollars" in \
            experiments.input_problems(given(goal, usd_per_point=1e15))[0]
        doc = experiments.from_input(given(goal, usd_per_point=2.5e14))
        assert doc["flow"]["ext"][experiments.EXPERIMENT_KEY]["usd_per_point"] == 1e15
        assert not experiments.document_problems(doc)
    counted = given({"kind": "cost_per_accepted", "accept_at": 4}, usd_per_point=1e15)
    assert not experiments.document_problems(experiments.from_input(counted))


@pytest.mark.parametrize("value", [None, [], "x", 3, {}])
def test_what_is_no_input(value):
    with pytest.raises(experiments.BadInput):
        experiments.from_input(value)


def test_a_flow_of_another_kind_is_no_experiment():
    for doc in ({}, {"flow": {}}, {"flow": {"ext": {}}}, {"run": {}}):
        with pytest.raises(ValueError, match="holds no experiment"):
            experiments.read(doc)


def test_a_goal_and_an_objective_that_disagree_are_named():
    doc = experiments.from_input(given(GOALS[0][0]))
    doc["flow"]["objective"] = {"kind": "cost_per_accepted", "score": "quality"}
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    found = experiments.read(doc)
    assert [w["code"] for w in found.problems] == ["goal_disagrees"] and found.goal.kind == "best_under_cost"


@pytest.mark.parametrize("change, says", [
    (lambda f, e: e.pop("candidates"), "candidates"), (lambda f, e: e.update(candidates=[]), "candidates"),
    (lambda f, e: e.update(candidates=[{"name": "a"}, {"name": "a"}]), "there twice"),
    (lambda f, e: e.pop("goal"), "goal"), (lambda f, e: e["goal"].update(score="speed"), "goal.score"),
    (lambda f, e: e["goal"].update(base="nobody"), "goal.base"),
    (lambda f, e: e["goal"].update(kind="cost_per_accepted"), "accept_at"),
    (lambda f, e: e["scoring"][0].update(range=[5, 1]), "range"), (lambda f, e: f.pop("inputs"), "inputs"),
    (lambda f, e: f.pop("acceptance_rule"), "acceptance_rule"), (lambda f, e: f.update(judges=[]), "judges"),
    (lambda f, e: e.update(budget=3), "budget"),
    (lambda f, e: e.update(criteria=[{"name": "tone", "weight": None}]), "criteria"),
    (lambda f, e: e.update(criteria=[{"name": "tone", "weight": 0}]), "at least one above 0"),
    (lambda f, e: e.update(criteria=[{"name": "tone", "weight": 1}, {"name": "tone", "weight": 2}]), "there twice"),
    (lambda f, e: e.update(task_weights={"t9": 1}), "task_weights"), (lambda f, e: e.update(min_runs=6.0), "min_runs"),
    (lambda f, e: e["budget"].update(usd=0), "budget.usd"), (lambda f, e: e.update(usd_per_point=10 ** 400), "usd_per"),
    (lambda f, e: e["goal"].update(margin=0.1, kind="best_under_cost"), "goal.margin"),
    (lambda f, e: e["goal"].update(kind="best_under_cost", cost_cap_usd=0), "cost_cap_usd"),
    (lambda f, e: f["inputs"].update(holdout=["t9"]), "'t9' is not among inputs.ids"),
    (lambda f, e: f["inputs"].update(ids=["t1", "t1"], holdout=[]), "lists 't1' twice"),
])
def test_a_flow_with_a_member_missing_is_no_experiment(change, says):
    doc = experiments.from_input(given(GOALS[0][0]))
    assert experiments.document_problems(doc) == []
    change(doc["flow"], doc["flow"]["ext"][experiments.EXPERIMENT_KEY])
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    assert says in " ".join(experiments.document_problems(doc))
    with pytest.raises(ValueError, match=says):
        experiments.read(doc)


def document_with(**change):
    doc = experiments.from_input(given(GOALS[0][0], scoring=[{"name": "quality", "scale": "fraction"}]))
    for member, value in change.items():
        held = doc["flow"]["ext"][experiments.EXPERIMENT_KEY]
        *path, last = member.split("__")
        for step in path:
            held = held[int(step) if step.isdigit() else step]
        if value is ...:
            held.pop(last)
        else:
            held[last] = value
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    return doc


@pytest.mark.parametrize("change, says", [
    ({"goal__cost_cap_usd": ...}, None), ({"scoring__0__range": [0, 100]}, "a fraction goes from 0 to 1"),
    ({"scoring__0__range": [0, 1]}, None), ({"criteria": [{"name": "tone", "weight": None}]}, "criteria"),
    ({"goal__margin": ..., "goal__accept_at": ..., "seed": ..., "sure": ..., "criteria": ...}, None),
    ({"task_weights": ...}, None),
])
def test_a_definition_is_read_or_refused_alone(change, says):
    """What `document_problems` lets through, every later step can read. A definition never stops another line."""
    from loopmath.app import build
    from loopmath.contracts import builders, fakes, pipeline, testing

    doc = document_with(**change)
    data = canonical(doc).encode()
    line, _ = builders.define_line(given(GOALS[0][0]))
    log = fakes.FakeLog()
    report = log.append([{**line, "document": {"sha256": log.attach(data)}}, testing.a_row("r-1")])
    assert [i.status for i in report.items] == ["refused" if says else "written", "written"]
    if says:
        assert says in report.items[0].reason
        return
    log.append([testing.a_row("r-2", experiment=line["experiment"], arm="new", pair="t1#1"),
                testing.a_score("s-1", "r-2", value=0.8)])
    app = build({"log": lambda folders: log})
    assert pipeline.look(app, line["experiment"]).scores.quality["r-2"][0] == 0.8
    assert pipeline.next_answer(app, line["experiment"]) and pipeline.describe_answer(app, line["experiment"])


def test_parts_are_compared_as_json():
    two = [{"name": "old", "base": True}, {"name": "new", "parts": {"n": 1}}]
    doc = experiments.from_input(given(GOALS[0][0], two))

    def joins(value):
        line = {"event": "candidate", "id": "e-1", "candidate": {"name": "new", "parts": {"n": value}}}
        return experiments.read(doc, [line]).refused

    assert not joins(1) and not joins(1.0)
    for other in (True, "1", [1], None, 2):
        assert "never changes its parts" in joins(other)["e-1"]


def test_lines_that_join():
    doc = experiments.from_input(given(GOALS[0][0]))

    def joins(ident, name, **more):
        return {"event": "candidate", "id": ident, "candidate": {"name": name, **more}}

    found = experiments.read(doc, [joins("e-1", "third", parts={"prompt": "v4"}), joins("e-2", "third"),
                                   joins("e-3", "old", parts={"model": "gpt-5.4"}), joins("e-4", "new", parts={"x": 1}),
                                   joins("e-5", "third", parts={"prompt": "v4"}, cost_hint_usd=2)])
    assert found.names == ("old", "new", "third") and set(found.refused) >= {"e-2", "e-4"}
    assert found.digest == doc["flow"]["digest"] and found.budget["runs"] == 60, "a joined candidate changes no plan"
    assert {w["code"] for w in found.problems} == {"candidate_refused"}


def test_statements_hold_until_they_are_removed():
    doc = experiments.from_input(given(GOALS[0][0]))
    said = {"event": "prior", "id": "e-1", "statement": {"about": "cost", "candidate": "new", "value": 1, "sd": 1}}
    assert [p["id"] for p in experiments.read(doc, [said]).priors] == ["e-1"]
    assert not experiments.read(doc, [said, {"event": "prior_remove", "id": "e-2", "target": "e-1"}]).priors


def test_the_define_line():
    line, data = builders.define_line(given(GOALS[0][0]))
    again, _ = builders.define_line(given(GOALS[0][0]))
    assert lines.check_line(line) == [] and line == again
    assert json.loads(data)["flow"]["id"] == line["experiment"]
    other, _ = builders.define_line(given(GOALS[1][0]))
    assert other["id"] != line["id"]


def test_the_prices_of_the_define_line_tell_that_prices_changed(tmp_path):
    from loopmath.app import build
    from loopmath.contracts import pipeline, prices

    app = build({n: "fake" for n in ("log", "store", "engine", "policy", "scorer", "designer")})
    testing.define(app, testing.a_truth(), builders.Plan())
    before = pipeline.next_answer(app, "exp-1")
    assert "prices_changed" not in {w["code"] for w in before["warnings"]}
    app.prices = testing.dearer(tmp_path)
    after = pipeline.next_answer(app, "exp-1")
    assert "prices_changed" in {w["code"] for w in after["warnings"]} and after["action"] == before["action"]
    assert after["as_of"]["prices"] == prices.digest(prices.load(app.prices)) != before["as_of"]["prices"]


@pytest.mark.parametrize("kind", ["best_quality", "best"])
def test_a_goal_for_the_highest_score_is_told_its_kind(kind):
    found = experiments.input_problems(testing.an_input(goal={"kind": kind, "score": "quality"}))
    assert any("use best_under_cost with no cost_cap_usd" in p for p in found), found
