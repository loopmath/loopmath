"""The cap for runs that are all recorded (`compare.calibration.auto_cap`), and the check at that cap
(`compare.paired`, mode `accept`), as the old `check-change from-runs` ran them.

The runs exist, so no cap is buying pairs: with none given the cap is the smallest calibrated cap above the pairs
recorded (6, 12, 24 or 48), so a check that has not decided says `more`, not `the base stays`. A cap that is given
still sets it.
"""

from __future__ import annotations

import pytest

from loopmath import harness_runs as HR
from loopmath.compare import paired
from loopmath.compare.calibration import auto_cap
from tests.compare.test_compare_paired import verdict_rows

UNDECIDED = ((True, False), (True, True, False))  # P(better) about 0.82 at 24 pairs: between reject and adopt


def check(n: int, max_pairs: int) -> dict:
    """The comparison of `n` recorded pairs of verdict runs at a cap."""
    base, cand = verdict_rows(n, UNDECIDED)
    return paired([HR.to_ocp(r) for r in base], [HR.to_ocp(r) for r in cand], rule="accept",
                  max_pairs=max_pairs).to_dict()


@pytest.mark.parametrize(("n", "cap"), [(3, 6), (6, 12), (24, 48), (30, 48)])
def test_the_cap_is_the_smallest_calibrated_cap_above_the_pairs(n, cap):
    got = auto_cap(n)
    assert got == {"max_pairs": cap, "from": "auto", "pairs": n, "why": got["why"]}
    assert f"smallest calibrated cap above the {n} pairs" in got["why"]
    cmp = check(n, got["max_pairs"])
    assert cmp["max_pairs"] == cap and cmp["bound"] is not None


def test_at_a_calibrated_cap_an_undecided_check_says_more_not_the_base_stays():
    cmp = check(24, auto_cap(24)["max_pairs"])
    assert (cmp["verdict"], cmp["stop"], cmp["max_pairs"]) == ("more", None, 48), cmp
    cmp = check(24, 24)
    assert (cmp["verdict"], cmp["stop"]) == ("reject", "cap"), cmp
