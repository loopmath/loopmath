"""The two faults of the old policy: a missing dollar turned a real gain into a reject, and the text of an answer could
say something else than its verdict."""

import collections
import re

import numpy as np
import pytest
from decide_ways import Loop

from loopmath.contracts import builders, render, testing

GOALS = {"quality alone": {"kind": "best_under_cost"},
         "quality under a cap": {"kind": "best_under_cost", "cost_cap_usd": 2.0},
         "cheaper within a margin": {"kind": "cheapest_within_margin", "margin": 0.1},
         "cost for each accepted": {"kind": "cost_per_accepted", "accept_at": 0.5}}
GAIN = testing.a_truth(arms={"old": builders.Arm(0.4, 1.0, base=True), "new": builders.Arm(0.9, 0.5)}, cost_sd=0.1)


def without_dollars(found, share, rng):
    """Play to the stop; each run of the new candidate loses its dollars with this chance."""
    while True:
        answer = found.ask()
        if answer["action"] != "run":
            return answer
        lines = []
        for run in answer["runs"]:
            drawn = found.draw(run)
            if run["arm"] == "new" and rng.random() < share:
                drawn.row.pop("cost", None)
            lines += drawn.lines
        found.put(*lines)


@pytest.mark.parametrize("goal", sorted(GOALS))
def test_a_missing_dollar_never_turns_a_real_gain_into_a_reject(goal):
    """With any share of the dollars missing the verdict is never `keep`. One missing dollar costs nothing at all."""
    for share in (0.0, 0.05, 0.3, 1.0):
        for seed in range(5):
            rng = np.random.default_rng([seed, int(share * 100)])
            found = Loop(GAIN, builders.Plan(goal=GOALS[goal], budget={"runs": 60}), seed)
            answer = without_dollars(found, share, rng)
            assert answer["action"] == "stop" and answer["stop"]["verdict"] in ("adopt", "undecided"), (share, seed)
            known = share < 1.0 or goal == "quality alone"
            assert (answer["stop"]["verdict"] == "adopt") == known, (share, seed, answer["stop"])
            assert answer["stop"]["candidate"] == "new"


def test_a_run_with_no_dollars_is_not_a_free_run():
    """A candidate whose dollars are never known is never called cheaper."""
    truth = builders.with_arm(testing.a_truth(), "new", quality=0.5, usd=None)
    plan = builders.Plan(goal=GOALS["cheaper within a margin"], budget={"runs": 60})
    for seed in range(5):
        answer = Loop(truth, plan, seed).finish()[1]
        assert answer["stop"]["verdict"] == "undecided" and answer["stop"]["sure"] is None
        assert any("no dollars for new" in n for n in answer["stop"]["not_checked"])


# The text.


def a_state(rng, draw):
    """An experiment at a random moment: random truth, goal and budget, some runs made, some scores or dollars late or
    missing, some runs failed, sometimes a decision."""
    base = bool(rng.random() < 0.7)
    arms = {name: builders.Arm(float(rng.uniform(0.1, 0.95)), float(rng.uniform(0.3, 2.0)), base=base and name == "old")
            for name in ("old", "new", "third")[:int(rng.integers(2, 4))]}
    truth = testing.a_truth(arms=arms, no_usd=float(rng.choice([0.0, 0.0, 0.0, 0.3, 1.0])),
                            failed=float(rng.choice([0.0, 0.0, 0.2])), run_sd=float(rng.choice([0.05, 0.2])))
    plan = builders.Plan(goal=GOALS[sorted(GOALS)[rng.integers(len(GOALS))]],
                         budget={"runs": int(rng.integers(4, 60))}, more={"min_runs": int(rng.choice([1, 4, 6]))})
    found = Loop(truth, plan, seed=draw)
    lost, laps = float(rng.choice([0.0, 0.0, 0.0, 0.1])), int(rng.integers(0, 8))
    for _ in range(laps):
        answer = found.ask()
        if answer["action"] != "run":
            break
        lines = []
        for run in answer["runs"]:
            drawn = found.draw(run)
            if rng.random() >= lost:
                lines += [drawn.row] if rng.random() < lost else drawn.lines
        found.put(*lines)
    if rng.random() < 0.1:
        answer, did = found.ask(), "keep" if base and rng.random() < 0.5 else "adopt"
        found.act(did, answer, **({"candidate": "new"} if did == "adopt" else {}))
    return found


def said_in(text):
    """The members of a text, by the word at the start of each line."""
    out = {}
    for line in text.splitlines():
        word, _, rest = line.strip().partition(" ")
        out.setdefault(word, rest.strip())
    return out


WORDS = ("adopt", "best", "keep", "undecided", "reject")


def test_the_text_of_500_random_states_agrees_with_their_verdict():
    """What the text says, and what the answer says, are the same: the verdict, its candidate, how sure it is against
    what is needed, and no word of another verdict anywhere in the reason."""
    kinds = collections.Counter()
    for draw in range(500):
        answer = a_state(np.random.default_rng([draw, 77]), draw).ask()
        text, stop = render(answer), answer["stop"]
        told = said_in(text)
        kinds[stop["verdict"] if stop else answer["action"]] += 1
        assert told["action"] == answer["action"] and ("verdict" in told) == (stop is not None)
        if stop is None:
            continue
        assert told["verdict"] == stop["verdict"] and told.get("candidate") == stop["candidate"]
        sure, line = re.fullmatch(r"(\S+) \(needed: (\S+)\)", told["sure"]).groups()
        assert (sure == "unknown") == (stop["sure"] is None) and float(line) == pytest.approx(stop["line"], abs=1e-3)
        if stop["sure"] is not None:
            assert float(sure) == pytest.approx(stop["sure"], rel=6e-3, abs=6e-4)
        decided = answer["numbers"].get("decision")
        if decided is None and stop["verdict"] != "undecided":
            assert stop["sure"] >= stop["line"]
        if decided is None:
            others = [w for w in WORDS if w != stop["verdict"] and re.search(rf"\b{w}(s|ed)?\b", told["grounds"])]
            assert not others, (draw, told["grounds"])
        else:
            assert decided in told["grounds"]
    assert {"adopt", "best", "keep", "undecided", "run", "wait"} <= set(kinds), kinds
    assert sum(kinds[w] for w in WORDS) >= 200, kinds
