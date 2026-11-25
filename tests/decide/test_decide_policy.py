"""`Policy` keeps the rules of `Policy`. For two candidates it answers as the thin policy does, where an experiment has no
dollars for a point of quality, no last runs and no takes. `Loop` asks both, in every test of this folder."""

import pytest
from decide_ways import Loop, as_thin, fake_app

from loopmath.contracts import builders, fakes, testing
from loopmath.contracts.canon import canonical
from loopmath.decide import Policy, ThinPolicy


class TestPolicy(testing.PolicyContract):
    def make(self):
        return Policy()

    def app(self, **use):
        return fake_app(self.make, **use)


GOALS = ({"kind": "best_under_cost"}, {"kind": "best_under_cost", "cost_cap_usd": 1.2},
         {"kind": "cheapest_within_margin", "margin": 0.05}, {"kind": "cost_per_accepted", "accept_at": 0.5})


@pytest.mark.parametrize("budget", [{"runs": 47}, {"usd": 11.0}])
@pytest.mark.parametrize("goal", GOALS)
def test_two_candidates_have_the_answers_of_the_thin_policy(goal, budget):
    for seed, more in enumerate(({}, {"late": 0.4}, {"no_usd": 0.3}, {"failed": 0.2})):
        loop = Loop(testing.a_truth(**more), builders.Plan(goal=goal, budget=budget), seed)
        held = []
        for _ in range(60):
            answer = loop.ask()
            assert as_thin(loop.look())
            if answer["action"] == "stop":
                break
            if answer["action"] == "wait":
                loop.put(*held)
                held = []
            for run in answer["runs"]:
                drawn = loop.draw(run)
                loop.put(*drawn.lines)
                held += drawn.late
                loop.ask()
        assert answer["action"] == "stop"


@pytest.mark.parametrize("base", [True, False])
def test_one_candidate_has_the_answers_of_the_thin_policy(base):
    truth = builders.Truth({"a": builders.Arm(0.6, 1.0, base=base)}, testing.a_truth().tasks)
    assert Loop(truth, builders.Plan(budget={"runs": 12})).finish()[1]["action"] == "stop"


def test_with_an_engine_that_cannot_look_ahead_any_number_of_candidates_has_the_answers_of_the_thin_policy():
    truth = builders.with_arm(testing.a_truth(), "third", quality=0.6, usd=0.8)
    for seed in range(3):
        loop = Loop(truth, builders.Plan(budget={"runs": 60}), seed, engine=testing.thin(fakes.FakeEngine))
        for _ in range(30):
            answer, seen = loop.ask(), loop.look()
            assert canonical(answer) == canonical(Policy().next(seen.experiment, seen.engine, seen.state))
            if answer["action"] == "stop":
                break
            loop.make(answer["runs"])
        assert answer["action"] == "stop"


def test_another_strategy_can_be_put_in():
    class Nothing:
        def begun(self, seen):
            return []

        def look(self, seen):
            return None

        def end(self, seen):
            from loopmath.contracts import goals

            return goals.Looks(1, 1)

        def offer(self, seen):
            from loopmath.decide.strategy import Offer

            return Offer(ended="this strategy knows of nothing to run")

    loop = Loop()
    seen = loop.look()
    answer = Policy(Nothing()).next(seen.experiment, seen.engine, seen.state)
    assert answer["action"] == "stop" and answer["stop"]["verdict"] == "undecided"
    assert answer["stop"]["grounds"].startswith("this strategy knows of nothing to run; ")
    assert ThinPolicy().next(seen.experiment, seen.engine, seen.state)["action"] == "run"
