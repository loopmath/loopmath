"""The yardstick: today's pair test in the mode of each goal, on the same paths as the table's line."""

from __future__ import annotations

import pytest

from loopmath.errors import calibrate, pairs
from loopmath.errors.record import Path
from loopmath.errors.truths import Cell, Facts

ACCEPTED = [1.0] * 20 + [0.0] * 10  # the same runs accepted in both arms of each pair


def test_the_pair_test_reads_dollars_per_accepted_result():
    """Under dollars per accepted result the pair test reads the dollars of each pair: a candidate as often accepted
    at half the dollars is better there and the same under the gain mode."""
    assert [pairs.kind_of(g, f) for g, f in (("cost_per_accepted", "accepted"), ("best_under_cost", "accepted"),
                                               ("best_under_cost", "line"))] == ["cpar", "binary", "score"]
    assert pairs.numbers([], 30, "cpar")["line"] == pytest.approx(0.994251, abs=1e-6)
    half = pairs.numbers([(q, q, 1.0, 0.5) for q in ACCEPTED], 30, "cpar")
    assert half["adopt"] and half["p"] >= half["line"]
    assert not pairs.numbers([(q, q, 1.0, 1.0) for q in ACCEPTED], 30, "cpar")["adopt"]
    assert not pairs.numbers([(q, q) for q in ACCEPTED], 30, "binary")["adopt"]
    assert pairs.numbers([(q, q, None, None) for q in ACCEPTED], 30, "cpar")["p"] is None


def _path(seed: int, looks: list[dict], usd: float = 4.0) -> Path:
    facts = Facts(quality={"c0": 0.5, "c1": 0.5}, usd={"c0": 1.0, "c1": 1.0}, meets=(), value={"c0": -1.0, "c1": -1.0})
    return Path(Cell("cost_per_accepted", "equal", 2, "accepted"), seed, facts, looks, 4, usd)


def test_paths_played_again_with_pair_numbers_are_checked_against_the_first():
    look = {"nth": 1, "planned": 1, "made": 4, "end": True, "c": {"c1": [0.5, False, 0.5]}}
    first = [_path(1, [look]), _path(2, [look])]
    again = [_path(1, [{**look, "pair": {"p": 0.5, "adopt": False}}]),
             _path(2, [{**look, "made": 6, "pair": {"p": 0.5, "adopt": False}}])]
    assert calibrate.same_runs(first, again) == 1
    assert not calibrate._with_pairs(first) and calibrate._with_pairs(again)


def test_the_pair_test_is_held_beside_the_table_only_where_it_has_a_mode():
    """It reads no cost cap: on candidates better and over the cap it would adopt, so the capped goal has no row."""
    assert pairs.has_mode(Cell("best_under_cost", "equal", 2)) and pairs.has_mode(Cell("cost_per_accepted", "equal", 2))
    assert not pairs.has_mode(Cell("best_under_cost", "over_cap", 2))
    assert not pairs.has_mode(Cell("cheapest_within_margin", "at_margin", 2))
    assert not pairs.has_mode(Cell("best_under_cost", "equal", 4))
