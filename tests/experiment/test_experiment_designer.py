"""The plain designer: the rules of a designer, and what it does with an arm that the experiment does not list."""

import copy

from loopmath.contracts import pipeline, testing
from loopmath.contracts import experiment as experiments
from loopmath.contracts.builders import START
from loopmath.experiment import PlainDesigner


class TestPlainDesigner(testing.DesignerContract):
    pools_identical_parts = False

    def make(self):
        return PlainDesigner()


def test_one_key_for_each_name_and_no_column():
    found = testing.DesignerContract().some()
    design = PlainDesigner().design(found, ["stray", "new", "stray", "old", "adrift"])
    assert design.keys == {n: n for n in ("old", "new", "twin", "box", "stray", "adrift")}
    assert design.listed == found.names
    assert design.columns == () and design.rows == dict.fromkeys(design.keys, ())
    assert design.merged == () and design.warnings == () and design.known_spread == ()


def test_parts_are_kept_and_a_design_is_not_tied_to_its_experiment():
    parts = {"model": "m2", "tools": ["a", {"b": 1}]}
    found = testing.an_experiment(candidates=[{"name": "old", "base": True}, {"name": "new", "parts": parts}])
    before = copy.deepcopy(found)
    design = PlainDesigner().design(found, ["stray"])
    assert design.parts == {"old": {}, "new": parts}
    design.parts["new"]["tools"].append("c")
    assert found == before


def test_a_candidate_that_joins_is_listed():
    line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "candidate", "experiment": "exp-1", "id": "e_2",
            "candidate": {"name": "late", "parts": {"prompt": "v3"}, "cost_hint_usd": 0.5}, "at": START}
    found = experiments.read(experiments.from_input(testing.an_input()), [line])
    design = PlainDesigner().design(found, ["late"])
    assert design.listed == ("old", "new", "late")
    assert design.parts["late"] == {"prompt": "v3"} and design.cost_hints == {"late": 0.5}


def test_an_arm_that_is_not_listed_gets_a_key_that_is_not_eligible(make_shell):
    shell = make_shell(designer=PlainDesigner)
    shell.define(testing.an_input())
    arms = ("old", "new", "box")
    rows = [testing.a_row(f"r-{arm}", experiment="exp-1", arm=arm, pair="t1#1") for arm in arms]
    assert shell.app.log.append(rows + [testing.a_score(f"s-{arm}", f"r-{arm}") for arm in arms]).ok
    seen = pipeline.look(shell.app, "exp-1")
    assert isinstance(shell.app.designer, PlainDesigner)
    assert "box" in seen.engine.keys and seen.design.key_of("box") == "box"
    assert seen.design.listed == ("old", "new")
    assert shell.json("next", "--experiment", "exp-1")["rests_on"]["undeclared"] == 1
