"""The dry test kit: its scenarios pass on the fakes, and it finds what is broken."""

import copy

import pytest

from loopmath import kit
from loopmath.app import build
from loopmath.contracts import answers, builders, fakes
from loopmath.contracts import lines as lines_module
from loopmath.kit import runner, scenario

ALL_FAKE = {"log": "fake", "store": "fake", "scorer": "fake", "designer": "fake", "engine": "fake", "policy": "fake",
            "describer": "fake", "generator": "fake", "prior_source": "fake", "plugins": "fake", "live_belief": "fake"}


def play(scene, tmp_path, **use):
    return kit.run(scene, build({**ALL_FAKE, **use}), tmp_path)


def test_there_are_three():
    assert {"planted_gain", "planted_null", "late_score"} <= set(kit.names())


@pytest.mark.parametrize("name", ["planted_gain", "planted_null", "late_score"])
def test_a_scenario_passes_on_the_fakes(name, tmp_path):
    result = play(kit.load(name), tmp_path)
    assert result.ok, result.problems
    assert result.answers and result.reports and result.scenario == name
    assert {argv[0] for argv, _ in result.commands} >= {"experiment", "next", "record", "score", "describe"}


@pytest.mark.parametrize("fault", sorted(scenario.FAULTS))
def test_a_gain_is_adopted_whatever_goes_wrong(fault, tmp_path):
    result = play(kit.load("planted_gain").with_(faults=(fault,)), tmp_path)
    assert result.ok, result.problems
    assert (fault == "stray") == ("candidate_not_listed" in {w["code"] for w in result.answers[-1]["warnings"]})


def test_it_needs_no_application(tmp_path):
    assert kit.run(kit.load("planted_gain"), folder=tmp_path).ok


def test_the_same_scenario_twice_gives_the_same_answers(tmp_path):
    one, two = (play(kit.load("planted_gain"), tmp_path / x) for x in "ab")
    assert [scenario.words(a) for a in one.answers] == [scenario.words(a) for a in two.answers]
    plain = [[scenario.says(a) for a in r.answers if not a["numbers"].get("decision")] for r in (one, two)]
    assert plain[0] == plain[1] and len(plain[0]) > 3


class AdoptsAnything(fakes.FakePolicy):
    """A policy that does not ask whether a gain is sure."""

    def next(self, experiment, engine, state):
        made = super().next(experiment, engine, state)
        if made["stop"] is not None and made["stop"]["verdict"] == "undecided":
            made = copy.deepcopy(made)
            made["stop"]["verdict"] = "adopt"
            return answers.seal({k: v for k, v in made.items() if k != "id"})
        return made


class ForgetsADecision(fakes.FakePolicy):
    """A policy that answers from the belief though a decision stands."""

    def next(self, experiment, engine, state):
        held, state.decision = state.decision, None
        try:
            return super().next(experiment, engine, state)
        finally:
            state.decision = held


class ShowsTheCandidate(fakes.FakePolicy):
    """A policy whose run ids hold the candidate's name."""

    def next(self, experiment, engine, state):
        made = copy.deepcopy(super().next(experiment, engine, state))
        for run in made["runs"]:
            run["id"] = f"{run['arm']}-{run['id']}"
        return answers.seal({k: v for k, v in made.items() if k != "id"})


class NeverTheSame(fakes.FakePolicy):
    """A policy whose answers on one log differ, behind a store that keeps none."""

    count = 0

    def next(self, experiment, engine, state):
        made = copy.deepcopy(super().next(experiment, engine, state))
        NeverTheSame.count += 1
        made["numbers"]["count"] = NeverTheSame.count
        return answers.seal({k: v for k, v in made.items() if k != "id"})


class KeepsNoAnswer(fakes.FakeStore):
    def cached(self, key):
        return None


class LosesALine(fakes.FakeLog):
    """A log that says it wrote a score and did not."""

    def append(self, lines, expect=None):
        report = super().append([x for x in lines if not self.lost(x)], expect)
        report.items += [lines_module.AppendItem(x["id"], "score", "written") for x in lines if self.lost(x)]
        return report

    def lost(self, line):
        return isinstance(line, dict) and line.get("kind") == "score" and line["value"] < 0.6


class Breaks(fakes.FakeDescriber):
    def describe(self, experiment, engine, state):
        raise RuntimeError("no")


@pytest.mark.parametrize("name, use, says", [
    ("planted_null", {"policy": AdoptsAnything}, "verdict: it is 'adopt'"),
    ("late_score", {"policy": ForgetsADecision}, "decided: wanted True"),
    ("planted_gain", {"policy": ShowsTheCandidate}, "shows the candidate"),
    ("planted_gain", {"policy": NeverTheSame, "store": KeepsNoAnswer}, "two answers on the same log differ"),
    ("planted_null", {"log": LosesALine}, "found 'wait'"),
    ("planted_gain", {"describer": Breaks}, "broke: RuntimeError: no"),
])
def test_it_finds_what_is_broken(name, use, says, tmp_path):
    scene = kit.load(name).with_(faults=())
    result = play(scene, tmp_path, **use)
    assert not result.ok
    assert any(says in p for p in result.problems), result.problems


def test_a_command_that_fails_ends_the_scenario(tmp_path):
    scene = kit.load("planted_gain")
    plan = builders.Plan(goal={"kind": "no such goal"})
    result = play(scene.with_(plan=plan), tmp_path)
    assert len(result.problems) == 1 and "define" in result.problems[0]


def test_a_word_that_is_not_known_is_refused():
    from loopmath.kit.scenarios.planted_gain import SCENARIO

    for change in ({"stepps": []}, {"steps": [{"do": "lop"}]}, {"steps": [{"do": "loop", "mots": 3}]},
                   {"faults": ["twic"]}, {"holds": {"verdikt": "adopt"}}, {"truth": {**SCENARIO["truth"], "lat": 1}},
                   {"steps": [{"do": "loop", "expect": {"veredict": "adopt"}}]}, {"experiment": {"ide": "x"}}):
        with pytest.raises(scenario.BadScenario):
            kit.Scenario.read({**SCENARIO, **change})


def test_the_runner_uses_the_commands_alone():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(runner))
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Attribute) and n.value.attr == "app"}
    assert not used
