"""The generators alone: the contract class on each, which candidates are new, their names, and what each makes."""

import itertools
import json
from pathlib import Path

import pytest

from loopmath.contracts import lines, testing
from loopmath.contracts.experiment import Candidate, Experiment, Goal
from loopmath.contracts.values import is_name
from loopmath.generate import Edits, Grid, Screen
from loopmath.ocp.canonical import flow_digest

ROOT = Path(__file__).resolve().parents[2]
FLOW = json.loads((ROOT / "examples/flows/lit-brief/flow.ocp.json").read_text(encoding="utf-8"))
ALL = [Grid, Edits, Screen]


class TestGrid(testing.GeneratorContract):
    def make(self):
        return Grid()


class TestEdits(testing.GeneratorContract):
    def make(self):
        return Edits()


class TestScreen(testing.GeneratorContract):
    def make(self):
        return Screen()


def an_experiment(*candidates, base="old", seed=0):
    """An experiment with these candidates: each a name and its parts."""
    held = tuple(Candidate(name, dict(parts), base=name == base) for name, parts in candidates)
    return Experiment(id="exp-1", digest="sha256:0", tasks=("t1",), held_back=(), candidates=held,
                      goal=Goal(kind="best_under_cost", score="quality", base=base), scoring=(), judges=(), budget={},
                      acceptance_rule={}, seed=seed)


def a_flow(change):
    """A copy of the example's flow document with its flow changed."""
    doc = json.loads(json.dumps(FLOW))
    change(doc["flow"])
    doc["flow"]["digest"] = flow_digest(doc["flow"])
    return doc


OLD = ("old", {"prompt": "v1", "tool": "t1"})
MODELS = {"model": ["m1", "m2"], "effort": ["low", "mid", "high"]}


def parts_of(candidates):
    return [c.parts for c in candidates]


# Every generator.


@pytest.mark.parametrize("make", ALL)
def test_every_candidate_has_a_name_of_its_own_and_the_parts_of_the_base(make):
    found = an_experiment(OLD)
    got = make().propose(found, {}, {"parts": {"tool": ["t2"], "model": ["m1"], "note": ["a\tb\nc  d", "x" * 900]}})
    assert got and len({c.name for c in got}) == len(got)
    for one in got:
        assert is_name(one.name) and one.name not in found.names
        assert not lines.candidate_problems({"name": one.name, "parts": one.parts})
        assert set(OLD[1]) <= set(one.parts) and not one.base and not one.joined
        assert one.parts["prompt"] == "v1"


@pytest.mark.parametrize("make", ALL)
def test_parts_that_a_candidate_has_are_not_proposed_again(make):
    options = {"parts": {"tool": ["t1", "t2"], "model": ["m1"]}}
    first = make().propose(an_experiment(OLD), {}, options)
    # a part that is not mentioned is the base's, and 1 and 1.0 are one number
    joined = an_experiment(OLD, *((c.name, {k: v for k, v in c.parts.items() if k != "prompt"}) for c in first))
    assert first and make().propose(joined, {}, options) == []
    assert make().propose(an_experiment(("old", {"n": 1})), {}, {"parts": {"n": [1.0]}}) == []


@pytest.mark.parametrize("make", ALL)
def test_a_name_is_not_that_of_a_candidate_or_of_an_arm_in_the_report(make):
    options = {"parts": {"tool": ["t2"]}}
    alone = make().propose(an_experiment(OLD), {}, options)[0].name
    taken = make().propose(an_experiment(OLD, (alone, {"tool": "t9"})), {"candidates": [{"name": f"{alone}-2"}]},
                           options)
    assert [c.name for c in taken] == [f"{alone}-3"]


@pytest.mark.parametrize("make", ALL)
def test_two_values_that_look_alike_get_two_names(make):
    got = make().propose(an_experiment(OLD), {}, {"parts": {"a": ["1"], "b": [1]}})
    names = [c.name for c in got]
    assert len(set(names)) == len(names)
    long = make().propose(an_experiment(OLD), {}, {"parts": {"note": ["x" * 300 + "a"], "more": ["x" * 300 + "b"]}})
    assert len({c.name for c in long}) == len(long) and all(len(c.name) <= 200 for c in long)


@pytest.mark.parametrize("make", ALL)
@pytest.mark.parametrize("options, says", [
    ({"count": 0}, "count"), ({"count": True}, "count"), ({"count": "3"}, "count"),
    ({"parts": ["tool"]}, "parts"), ({"parts": {"tool": []}}, "parts.tool"), ({"parts": {"tool": "t1"}}, "parts.tool"),
    ({"parts": {"": ["t1"]}}, "parts"), ({"parts": {"a\nb": ["t1"]}}, "parts")])
def test_options_that_cannot_be_read(make, options, says):
    with pytest.raises(ValueError, match=says):
        make().propose(an_experiment(OLD), {}, {"parts": {"tool": ["t2"]}, **options})


@pytest.mark.parametrize("make", ALL)
def test_with_no_parts_stated_the_values_are_those_of_the_candidates(make):
    found = an_experiment(OLD, ("new", {"prompt": "v2"}), ("other", {"tool": "t2"}))
    got = make().propose(found, {}, {})
    assert {c.parts["prompt"] for c in got} <= {"v1", "v2"} and {c.parts["tool"] for c in got} <= {"t1", "t2"}
    assert make().propose(an_experiment(("old", {}), ("new", {})), {}, {}) == []


@pytest.mark.parametrize("make", [Edits, Screen])
def test_with_no_base_there_is_nothing_to_change(make):
    got = make().proposal(an_experiment(("one", {}), ("two", {}), base=None), {}, {"parts": {"tool": ["t2"]}})
    assert got.candidates == [] and [w["code"] for w in got.warnings] == ["generate_no_base"]


@pytest.mark.parametrize("make", ALL)
def test_what_is_given_shares_nothing_with_what_it_was_made_from(make):
    found, options = an_experiment(("old", {"cfg": {"a": 1}})), {"parts": {"tool": [{"b": [1]}]}}
    for one in make().propose(found, {}, options):
        one.parts["cfg"]["a"] = 2
        one.parts["tool"]["b"].append(2)
    assert found.candidates[0].parts == {"cfg": {"a": 1}} and options == {"parts": {"tool": [{"b": [1]}]}}


# The grid.


def test_the_grid_gives_every_mix_once():
    got = Grid().propose(an_experiment(OLD), {}, {"parts": MODELS})
    assert [(c.parts["model"], c.parts["effort"]) for c in got] == list(itertools.product(*MODELS.values()))
    assert got[0].name == "model=m1+effort=low"
    assert all(c.parts["tool"] == "t1" for c in got)


def test_the_grid_needs_no_base():
    got = Grid().propose(an_experiment(("one", {"model": "m1", "effort": "low"}), ("two", {}), base=None), {},
                         {"parts": MODELS})
    assert parts_of(got) == [{"model": m, "effort": e} for m, e in itertools.product(*MODELS.values())
                             if (m, e) != ("m1", "low")]


def test_the_grid_leaves_out_the_mix_that_is_the_base():
    got = Grid().propose(an_experiment(("old", {"model": "m1", "effort": "low"})), {}, {"parts": MODELS})
    assert len(got) == 5


def test_the_grid_says_when_there_are_more():
    cut = Grid().proposal(an_experiment(OLD), {}, {"parts": MODELS, "count": 5})
    assert len(cut.candidates) == 5 and [w["code"] for w in cut.warnings] == ["generate_cut"]
    whole = Grid().proposal(an_experiment(OLD), {}, {"parts": MODELS, "count": 6})
    assert len(whole.candidates) == 6 and whole.warnings == []
    many = Grid().proposal(an_experiment(OLD), {}, {"parts": {f"p{i}": list(range(10)) for i in range(30)}})
    assert len(many.candidates) == 200 and [w["code"] for w in many.warnings] == ["generate_cut"]


# One edit at a time.


def test_an_edit_changes_one_part():
    got = Edits().propose(an_experiment(OLD), {}, {"parts": {"tool": ["t1", "t2", "t3"], "model": ["m1"]}})
    assert parts_of(got) == [{"prompt": "v1", "tool": "t2"}, {"prompt": "v1", "tool": "t3"},
                             {"prompt": "v1", "tool": "t1", "model": "m1"}]
    assert [c.name for c in got] == ["tool=t2", "tool=t3", "model=m1"]


def test_the_allowed_edits_of_a_flow_become_parts():
    got = Edits().proposal(an_experiment(("old", {})), {}, {"flow": FLOW})
    assert got.warnings == []
    assert parts_of(got.candidates) == [
        {"extract.model": "claude-sonnet-5-5"}, {"extract.model": "claude-haiku-5-5"}, {"synthesize.effort": "medium"},
        {"critic.drop": True}, {"scout.width": 2}, {"control.budget": 1}, {"control.budget": 3},
        {"merge.extract+synthesize": True}]


def test_the_allowed_edits_are_those_of_the_carried_code():
    from loopmath.flows import edits as carried
    from loopmath.flows.records import Flow

    arms, _ = carried.candidates(Flow.from_document(FLOW))
    got = Edits().propose(an_experiment(("old", {})), {}, {"flow": FLOW})
    assert [c.name for c in got] == [arm.id for arm in arms]


def test_parts_and_a_flow_go_together():
    got = Edits().propose(an_experiment(OLD), {}, {"flow": FLOW, "parts": {"tool": ["t2"]}})
    assert got[0].parts == {"prompt": "v1", "tool": "t2"} and len(got) > 1
    assert all(set(OLD[1]) <= set(c.parts) for c in got)


def test_an_edit_that_would_remove_a_required_check_is_left_out_and_said():
    flow = a_flow(lambda f: f["allow"].update(checks={"remove": ["extract", "critic"]}))
    got = Edits().proposal(an_experiment(("old", {})), {}, {"flow": flow})
    assert [(w["code"], w["edit"]) for w in got.warnings] == [("edit_not_allowed", "check.extract=removed")]
    assert "acceptance_rule.requires" in got.warnings[0]["why"]
    assert {"check.critic": "removed"} in parts_of(got.candidates)


def test_every_kind_of_edit_is_a_part():
    check = {"id": "short", "after": "synthesize", "rule": "command:wc"}
    flow = a_flow(lambda f: f["allow"].update(
        checks={"add": [check], "remove": ["critic"]}, budgets=[1],
        pieces={"scout": {"models": [{"raw": "m x"}], "efforts": ["high"], "options": {"prompt": ["p2", {"a": 1}]},
                          "widths": [2], "select": {"harness": "api", "model": {"id": "m1"}}},
                "critic": {"drop": True}}))
    assert parts_of(Edits().propose(an_experiment(("old", {})), {}, {"flow": flow})) == [
        {"scout.model": "m x"}, {"scout.effort": "high"}, {"scout.options.prompt": "p2"},
        {"scout.options.prompt": {"a": 1}}, {"scout.width": 2}, {"critic.drop": True}, {"control.budget": 1},
        {"check.short": check}, {"check.critic": "removed"}, {"merge.extract+synthesize": True}]


@pytest.mark.parametrize("make", [Edits, Screen])
@pytest.mark.parametrize("change, says", [
    (lambda f: [], "kind flow"), (lambda f: {**FLOW, "kind": "run"}, "kind flow"), (lambda f: {"kind": "flow"}, "E"),
    (lambda f: a_flow(lambda f: f.pop("allow")), "flow.allow"),
    (lambda f: a_flow(lambda f: f["allow"].update(budgets=["two"])), "budgets")])
def test_a_flow_that_cannot_be_read(make, change, says):
    with pytest.raises(ValueError, match=says):
        make().propose(an_experiment(("old", {})), {}, {"flow": change(FLOW)})
