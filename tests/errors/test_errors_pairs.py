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
    assert not any(map(calibrate.has_reading, first)) and all(map(calibrate.has_reading, again))


def test_the_pair_test_is_held_beside_the_table_only_where_it_has_a_mode():
    """It reads no cost cap: on candidates better and over the cap it would adopt, so the capped goal has no row."""
    assert pairs.has_mode(Cell("best_under_cost", "equal", 2)) and pairs.has_mode(Cell("cost_per_accepted", "equal", 2))
    assert not pairs.has_mode(Cell("best_under_cost", "over_cap", 2))
    assert not pairs.has_mode(Cell("cheapest_within_margin", "at_margin", 2))
    assert not pairs.has_mode(Cell("best_under_cost", "equal", 4))


def _pair(p, adopt=False):
    return {"pairs": 0 if p is None else 8, "p": p, "line": 0.99, "adopt": adopt, "mode": "cpar"}


def _played(seed, pairs=False, decidable=True):
    first, last = _look(8), _look(16, end=True)
    if pairs:
        first, last = {**first, "pair": _pair(None)}, {**last, "pair": _pair(0.999, adopt=True)}
    usd = {"c0": 1.0, "c1": 1.0 if decidable else None}
    facts = Facts(quality={"c0": 0.5, "c1": 0.5}, usd=usd, meets=(), value={"c0": -1.0, "c1": -1.0},
                  decidable=decidable)
    family = "equal" if decidable else "no_dollars"
    return Path(Cell("cost_per_accepted", family, 2, "accepted"), seed, facts, [first, last], 16, 16.0)


def _look(made, end=False):
    return {"nth": made // 8, "planned": 2, "made": made, "scored": made, "usd": float(made), "end": end,
            "base_ok": True, "all_ok": True, "none": 0.5, "c": {"c1": [0.5, True, -0.5]}}


def _rows(tmp_path, monkeypatch, main, again):
    from loopmath.errors import replay, study

    monkeypatch.setattr(calibrate.table, "rule", lambda lines, alpha: replay.flat(0.95))
    for folder, paths in (("main", main), ("again", again)):
        (tmp_path / folder).mkdir(parents=True)
        for one in paths:
            study._write(tmp_path / folder, one)
    cell, seeds = main[0].cell, sorted(p.seed for p in main)
    made = calibrate.study_table(tmp_path / "main", [], [(cell, seeds)], [], pairs_folder=tmp_path / "again")
    return made["yardstick"]


def test_pair_readings_are_picked_seed_by_seed(tmp_path, monkeypatch):
    """A seed whose own path carries pair readings uses them; every other seed uses its copy played again with them.
    One path with readings of its own does not hide the copies of the others."""
    main = [_played(20_000, pairs=True), _played(20_001), _played(20_002)]
    again = [_played(s, pairs=True) for s in (20_000, 20_001, 20_002)]
    rows = _rows(tmp_path, monkeypatch, main, again)
    assert len(rows) == 1
    assert (rows[0]["paths"], rows[0]["pair_adopts"], rows[0]["line_adopts"]) == (3, 3, 0)
    assert rows[0]["same_runs"] == 2  # the two copies taken from `again` ran as the first time


def test_no_comparison_without_a_usable_reading_or_a_decidable_path(tmp_path, monkeypatch):
    """A first look before any pair has no P(better); paths with no dollars under a goal with cost are not decided."""
    empty = [_played(s) for s in range(3)]
    for one in empty:
        one.looks[0]["pair"] = _pair(None)
    assert _rows(tmp_path / "a", monkeypatch, empty, []) == []
    unpriced = [_played(s, pairs=True, decidable=False) for s in range(3)]
    assert _rows(tmp_path / "b", monkeypatch, unpriced, []) == []
