"""Finishing a supported switch through the real application and its on-disk answer store."""

import pytest

from loopmath.app import build
from loopmath.contracts import builders, pipeline, testing


def five_scores(home, *, base=True, new_bills=True, hint=None, failures=0, good_base=5, pending_base=0):
    arms = {"old": builders.Arm(0.1, 1.0, base=base), "new": builders.Arm(0.95, 1.0, cost_hint_usd=hint)}
    truth = builders.Truth(arms, {"t1": 0.0, "t2": 0.0})
    app = build(home=home)
    testing.define(app, truth, builders.Plan(budget={"runs": 40}, more={"usd_per_point": 40.0, "sure": 0.95}))
    lines = []
    for arm, grades in (("old", [0.12, 0.11, 0.1, 0.13, 0.09][:good_base] + [None] * failures),
                        ("new", [0.9, 1.0, 1.0, 0.95, 0.98])):
        for i, grade in enumerate(grades):
            ident = f"{arm}-{i}"
            cost = {"cost": {"usd": 1.0}} if arm == "old" or new_bills else {}
            lines.extend([testing.a_row(ident, experiment="exp-1", arm=arm, task_id=f"t{1 + i % 2}", pair=f"p{i}",
                                        **cost), testing.a_score(f"s-{ident}", ident, value=grade)])
    for i in range(pending_base):
        lines.append(testing.a_row(f"pending-{i}", experiment="exp-1", arm="old", task_id="t1", pair=f"wait-{i}",
                                   cost={"usd": 1.0}))
    assert app.log.append(lines).ok
    return app


@pytest.mark.parametrize("base", [True, False])
@pytest.mark.parametrize("bills, hint, buys", [(False, None, False), (True, None, True), (False, 1.0, True)])
def test_finishing_requires_each_missing_candidates_own_quote(tmp_path, base, bills, hint, buys):
    app = five_scores(tmp_path, base=base, new_bills=bills, hint=hint)
    answer = pipeline.next_answer(app, "exp-1")
    assert pipeline.next_answer(build(home=tmp_path), "exp-1") == answer
    if buys:
        assert {r["arm"] for r in answer["runs"]} == ({"old", "new"} if base else {"new"})
        assert "allows a verdict" in answer["value"]["why"]
    else:
        assert answer["action"] == "stop" and answer["stop"]["verdict"] == "undecided"


@pytest.mark.parametrize("good, failures, expected", [
    (5, 6, {"old", "new"}), (5, 7, set()), (4, 7, set())])
def test_finishing_requires_enough_retries_for_the_base(tmp_path, good, failures, expected):
    app = five_scores(tmp_path, good_base=good, failures=failures)
    answer = pipeline.next_answer(app, "exp-1")
    assert {r["arm"] for r in answer["runs"]} == expected, answer["value"]
    if expected:
        assert "allows a verdict" in answer["value"]["why"]
    else:
        assert answer["stop"]["verdict"] == "undecided"


def test_an_unscored_last_try_is_pending_support_for_the_base(tmp_path):
    from loopmath.decide.search import Search
    from loopmath.decide.strategy import Seen

    app = five_scores(tmp_path, failures=6, pending_base=1)
    assert pipeline.next_answer(app, "exp-1")["action"] == "wait"
    look = pipeline.look(app, "exp-1")
    offer = Search().offer(Seen(look.experiment, look.engine, look.state))
    assert [r["arm"] for r in offer.runs] == ["new"]
    assert "allows a verdict" in offer.value["why"]
