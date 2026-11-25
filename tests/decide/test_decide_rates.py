"""How often a planted gain is adopted, on the fake engine, under the goal of quality alone. Numbers to watch: no rate is
promised before the table of lines is there."""

import collections

from loopmath.app import build
from loopmath.contracts import builders, testing
from loopmath.decide import ThinPolicy

SEEDS = 200


def verdicts(gain, seeds=SEEDS):
    """The verdicts of a planted gain over some seeds."""
    truth = builders.with_arm(testing.a_truth(), "new", quality=0.5 + gain)
    plan = builders.Plan(goal={"kind": "best_under_cost"})
    return collections.Counter(testing.play(build({"policy": ThinPolicy}), truth, plan, seed)["stop"]["verdict"]
                               for seed in range(seeds))


def test_a_large_gain_is_adopted_and_no_gain_less_often_than_a_small_one():
    large, small, none = verdicts(0.30), verdicts(0.10), verdicts(0.0)
    print(f"\nadopted of {SEEDS}: gain 0.30 {large['adopt']}, gain 0.10 {small['adopt']}, no gain {none['adopt']}; "
          f"all: {dict(large)} {dict(small)} {dict(none)}")
    assert large["adopt"] >= 0.9 * SEEDS
    assert none["adopt"] < small["adopt"]
