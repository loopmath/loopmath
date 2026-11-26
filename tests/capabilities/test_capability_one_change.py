"""Check one change: is the new one better, or as good and cheaper? The verdict comes from the belief."""

import numpy as np
import pytest
from capability_ways import PATHS, Loop, adopted, at_most, paths, tasks, verdict

from loopmath.contracts import answers, builders
from loopmath.contracts.builders import Arm, Plan, Truth

N_TASKS = 24
CHEAPER = {"kind": "cheapest_within_margin", "margin": 0.1}


def two(new, shifts, **more):
    return Truth({"old": Arm(0.5, 1.0, {"prompt": "v1"}, base=True), "new": new}, shifts, **more)


def plain(seed):
    return two(Arm(0.5, 1.0, {"prompt": "v2"}), tasks(N_TASKS, seed=seed))


def mixed(seed):
    """The new one is better on some tasks and worse on others, and the same over all of them."""
    shifts = tasks(N_TASKS, seed=seed)
    own = np.random.default_rng([seed, 1]).normal(0, 0.1, N_TASKS)
    own -= own.mean()
    return two(Arm(0.5, 1.0, {"prompt": "v2"}, tasks=dict(zip(shifts, own))), shifts)


def many_judges(seed):
    """Two judges, one of them far from the truth, on noisy runs."""
    return two(Arm(0.5, 1.0, {"prompt": "v2"}), tasks(N_TASKS, seed=seed), run_sd=0.2, judges={
        "j1": builders.Reader(noise=0.1), "j2": builders.Reader(noise=0.2, bias=0.15, share=0.5)})


def per_accepted(seed):
    """Runs that pass or fail, and cost the same."""
    return two(Arm(0.5, 1.0, {"prompt": "v2"}), tasks(N_TASKS, seed=seed), run_sd=0.25)


QUALITY, ACCEPTED = {"kind": "best_under_cost"}, {"kind": "cost_per_accepted", "accept_at": 0.5}
NO_GAIN = pytest.mark.parametrize("family, goal, form", [
    pytest.param(plain, QUALITY, "line", id="plain"), pytest.param(mixed, QUALITY, "line", id="mixed"),
    pytest.param(many_judges, QUALITY, "line", id="many judges"), pytest.param(plain, QUALITY, "outcome", id="outcome"),
    pytest.param(per_accepted, ACCEPTED, "accepted", id="pass or fail")])
SIZE = {"runs": 2 * N_TASKS}


def cheaper(quality):
    return lambda seed: two(Arm(quality, 0.7, {"prompt": "v2"}), tasks(N_TASKS, seed=seed))


def better(family):
    """The same truth with a gain of 0.10."""
    def truth(seed):
        found = family(seed)
        return builders.with_arm(found, "new", quality=found.arms["new"].quality + 0.1)
    return truth


@pytest.mark.capability(stage=2, station="engine, decide, score")
@NO_GAIN
def test_1_no_gain_is_adopted_far_less_often_than_a_gain(make_app, family, goal, form):
    none, gain = (adopted(paths(make_app, f, lambda _: Plan(goal=goal, form=form, budget=SIZE), 50))
                  for f in (family, better(family)))
    assert none < gain / 2


@pytest.mark.capability(stage=3, station="errors, for the table of lines")
@NO_GAIN
def test_1_no_gain_is_seldom_adopted(make_app, family, goal, form):
    found = paths(make_app, family, lambda _: Plan(goal=goal, form=form, budget=SIZE))
    assert adopted(found) <= at_most(0.05, PATHS)
    assert all(made <= SIZE["runs"] for _, made in found)


@pytest.mark.capability(stage=2, station="engine, decide")
def test_2_as_good_and_30_percent_cheaper_is_adopted(make_app):
    found = paths(make_app, cheaper(0.5), lambda _: Plan(goal=CHEAPER, budget=SIZE))
    assert adopted(found) >= 0.75 * PATHS
    assert all(a["stop"]["candidate"] == "new" for a, _ in found if verdict(a) == "adopt")


@pytest.mark.capability(stage=2, station="engine, decide")
def test_3_a_loss_at_the_margin_is_adopted_far_less_often_than_no_loss(make_app):
    loss, none = (adopted(paths(make_app, cheaper(q), lambda _: Plan(goal=CHEAPER, budget=SIZE), 50))
                  for q in (0.4, 0.5))
    assert loss < none / 2


@pytest.mark.capability(stage=3, station="errors, for the table of lines")
def test_3_a_loss_at_the_margin_is_seldom_adopted(make_app):
    """The cheaper candidate is exactly the margin worse. `goals.meets` counts that as within the margin, and on the
    draws of a belief the two readings never differ. Here its adoption counts as wrong: this truth is the limit of
    the candidates that are worse than the margin, where a wrong adoption is most likely, so a rate that holds here
    holds for all of them. The table of lines was tuned on this truth."""
    found = paths(make_app, cheaper(0.4), lambda _: Plan(goal=CHEAPER, budget=SIZE))
    assert adopted(found) <= at_most(0.064, PATHS)


@pytest.mark.capability(stage=2, station="score, engine, decide")
def test_4_dollars_that_are_not_known_change_no_verdict_of_a_goal_with_no_cost_in_it(make_app):
    for seed in range(20):
        answers_ = []
        for share in (0.0, 0.05):
            truth = two(Arm(0.57, 1.0, {"prompt": "v2"}), tasks(N_TASKS, seed=seed), no_usd=share)
            answers_.append(Loop(make_app(), truth, Plan(budget=SIZE), seed).go()["stop"])
        one, other = answers_
        assert all(one[m] == other[m] for m in ("verdict", "candidate", "sure"))


def corrected(loop):
    """Corrections that turn the scores of the two candidates round."""
    arm = {r["id"]: r["arm"] for r in loop.app.log.read(["run"])}
    return [{**s, "id": f"{s['id']}-again", "replaces": s["id"], "value": 0.0 if arm[s["run"]] == "new" else 1.0,
             "at": loop.at()} for s in loop.app.log.read(["score"])]


@pytest.mark.capability(stage=2, station="log, logstore, decide")
def test_5_a_late_score_moves_an_open_answer_and_no_decision(make_app):
    truth = two(Arm(0.8, 1.0, {"prompt": "v2"}), tasks(12, sd=0.05))
    for decides in (False, True):
        loop = Loop(make_app(), truth, Plan(budget={"runs": 120}))
        answer = loop.go()
        assert (verdict(answer), answer["stop"]["candidate"]) == ("adopt", "new")
        if decides:
            loop.put([answers.act_line("adopt", answer, by="ana", at=loop.at(), now=answer["as_of"])])
        before = loop.app.log.read(["decision"])
        loop.put(corrected(loop))
        after = loop.ask()
        if decides:
            assert (verdict(after), after["stop"]["candidate"]) == ("adopt", "new")
            assert loop.app.log.read(["decision"]) == before
            assert after["numbers"]["decision"] == before[0]["id"] and "decided" in after["stop"]["grounds"]
        else:
            assert verdict(after) != "adopt"


@pytest.mark.capability(stage=2, station="logstore, decide")
def test_6_one_candidate_alone_waits_and_says_for_what(make_app):
    loop = Loop(make_app(), two(Arm(0.9, 1.0, {"prompt": "v2"}), tasks(6)), Plan(budget={"runs": 24}))
    for _ in range(40):
        answer = loop.ask()
        if answer["action"] != "run":
            break
        line = answers.take_line(answer, by="ana", at=loop.at(), now=answer["as_of"], writer="w1")
        loop.put([line])
        loop.write([r for r in line["runs"] if r["arm"] == "old"])  # the runs of the new one are still being made
    assert answer["action"] == "wait" and answer["wait"]["reason"] and answer["wait"]["blocking"]
    assert answer["stop"] is None and answer["rests_on"]["candidates"]["new"]["own_runs"] == 0


@pytest.mark.capability(stage=2, station="engine, decide")
def test_6_no_task_in_common_is_no_proof(make_app):
    found = []
    for seed in range(PATHS):
        shifts = tasks(N_TASKS, seed=seed, sd=0.2)
        loop = Loop(make_app(), two(Arm(0.5, 1.0, {"prompt": "v2"}), shifts), Plan(budget={"runs": 200}), seed)
        half = {"old": list(shifts)[::2], "new": list(shifts)[1::2]}
        loop.write([{"id": f"r-{arm}-{t}", "task_id": t, "arm": arm, "pair": f"{t}#1", "chosen": None}
                    for arm, names in half.items() for t in names])
        answer = loop.ask()
        assert answer["rests_on"]["candidates"]["new"]["own_runs"] == N_TASKS // 2
        found.append((answer, loop.made))
    assert adopted(found) <= at_most(0.05, PATHS)
