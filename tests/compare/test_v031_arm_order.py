"""0.3.1: a pair's arm order is judged by when its runs started, not by when they were recorded.

Two arms run at the same time, the planned first a few seconds earlier: whichever finishes and is recorded
first, the pair is in order, with no warning and no mark. Only a planned second arm that really started first is
warned about and marked. With a start time missing, the record order stands in, as before.
"""

from __future__ import annotations


from loopmath.compare import checks


def test_the_same_start_keeps_the_planned_order():
    pair = {"pair": "p01", "order": ["cand", "base"], "runs": {"base": "rb", "cand": "rc"}, "ran": ["base", "cand"]}
    same = {"rb": "2026-10-19T10:00:00-07:00", "rc": "2026-10-19T17:00:00Z"}  # one instant, two offsets
    assert checks.out_of_order({"pairs": [pair]}, same) == []


def test_a_missing_start_falls_back_to_the_record_order():
    pair = {"pair": "p01", "order": ["cand", "base"], "runs": {"base": "rb", "cand": "rc"}, "ran": ["base", "cand"]}
    marked = [{"pair": "p01", "planned": ["cand", "base"], "ran": ["base", "cand"], "by": "record"}]
    assert checks.out_of_order({"pairs": [pair]}, {"rb": "2026-10-19T10:00:00Z"}) == marked
    assert checks.out_of_order({"pairs": [pair]}) == marked
    alone = {**pair, "runs": {"base": "rb", "cand": None}, "ran": ["base"]}
    assert checks.out_of_order({"pairs": [alone]}) == []  # one run: not judged yet
