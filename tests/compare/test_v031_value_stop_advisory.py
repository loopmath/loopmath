"""0.3.1: the next pair's value is advisory by default.

`check-change` prices the next pair and shows its value and price at each look, and by default they stop
nothing: the check goes on to a decision, its cap or its budget. `--value-stop` (`value_stop=True`) turns the
0.3.0 stop back on, from `--min-pairs` scored pairs on; `--min-pairs` without it is refused.
`comparison.value_stop` says which.
"""

from __future__ import annotations

from loopmath.compare import Observation, paired


def _arms(n: int):
    base = [Observation(f"t{i}", "base", True, 0.5 + 0.01 * i, run=f"b{i}") for i in range(n)]
    cand = [Observation(f"t{i}", "cand", True, 0.5 - 0.005 * i, run=f"c{i}") for i in range(n)]
    return base, cand


def test_the_value_is_shown_and_stops_nothing_by_default():
    c = paired(*_arms(4), rule="tests", max_pairs=24, seed=1)
    assert (c.verdict, c.stop) == ("more", None)
    assert c.value_stop is False and c.to_dict()["value_stop"] is False
    assert c.next_pair_value_usd < c.pair_price_usd  # priced and shown, under its price
    assert c.reasons[-1].endswith("the value stop is off, so the check goes on to a decision, the cap or the "
                                  "budget: run another pair")


def test_by_default_a_check_goes_on_to_its_cap():
    for n in range(1, 8):
        c = paired(*_arms(n), rule="tests", max_pairs=8, seed=1)
        assert (c.verdict, c.stop) == ("more", None), n
    c = paired(*_arms(8), rule="tests", max_pairs=8, seed=1)
    assert (c.verdict, c.stop, c.decided) == ("reject", "cap", False)


def test_value_stop_turns_the_stop_back_on():
    c = paired(*_arms(4), rule="tests", max_pairs=24, seed=1, value_stop=True)
    assert (c.verdict, c.stop, c.value_stop) == ("reject", "value", True)
