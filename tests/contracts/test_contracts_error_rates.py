"""The table of lines: its form, that it only rises, and how it is read past its ends."""

import itertools

import pytest

from loopmath.contracts import error_rates as er
from loopmath.contracts.experiment import KINDS


def cells():
    for goal, rate in itertools.product(KINDS, er.ALPHAS):
        yield goal, rate, er.LINES[goal][f"{rate:g}"]


def test_the_table_has_a_line_for_every_goal_rate_number_of_candidates_and_of_looks():
    assert set(er.LINES) == set(KINDS) and er.ALPHA in er.ALPHAS
    for goal, rate, grid in cells():
        assert set(er.LINES[goal]) == {f"{a:g}" for a in er.ALPHAS}
        assert len(grid) == len(er.CANDIDATES) and all(len(row) == len(er.LOOKS) for row in grid)
        assert all(round(1 - rate, 4) <= value <= er.TOP for row in grid for value in row), (goal, rate)


def test_the_line_never_falls_with_more_looks_more_candidates_or_a_lower_wanted_rate():
    for goal, rate, grid in cells():
        for row, column in itertools.product(range(len(er.CANDIDATES)), range(len(er.LOOKS))):
            assert row == 0 or grid[row - 1][column] <= grid[row][column], (goal, rate, row, column)
            assert column == 0 or grid[row][column - 1] <= grid[row][column], (goal, rate, row, column)
    for goal in KINDS:
        for size, planned in itertools.product((2, 3, 4, 8, 30, 60), (1, 3, 16, 40, None)):
            lines = [er.line(goal, size, planned, rate) for rate in sorted(er.ALPHAS, reverse=True)]
            assert lines == sorted(lines), (goal, size, planned)


def test_between_two_entries_the_higher_one_is_read():
    for goal, rate, grid in cells():
        assert er.line(goal, 3, 3, rate) == grid[1][2] and er.line(goal, 5, 9, rate) == grid[2][4]
        assert er.line(goal, 2, 1, rate) == grid[0][0] and er.line(goal, 30, 16, rate) == grid[-1][-1]
        assert er.line(goal, 1, 0, rate) == grid[0][0]  # fewer than the table starts with reads its first entry


def test_past_the_ends_each_further_look_or_candidate_spends_its_own_share():
    for goal, rate, grid in cells():
        last = grid[0][-1]
        assert er.line(goal, 2, 32, rate) == round(min(er.TOP, 1 - (1 - last) * 16 / 32), 4) >= last
        corner = grid[-1][0]
        assert er.line(goal, 59, 1, rate) == round(min(er.TOP, 1 - (1 - corner) * 29 / 58), 4) >= corner
        assert er.line(goal, 2, 10 ** 6, rate) == er.line(goal, 10 ** 6, 1, rate) == er.TOP
        looks = [er.line(goal, 4, planned, rate) for planned in range(1, 80)]
        sizes = [er.line(goal, size, 4, rate) for size in range(2, 80)]
        assert looks == sorted(looks) and sizes == sorted(sizes)


def test_a_policy_that_cannot_say_how_many_looks_it_plans_reads_the_last_column():
    for goal, rate, grid in cells():
        assert [er.line(goal, size, None, rate) for size in er.CANDIDATES] == [row[-1] for row in grid]


@pytest.mark.parametrize("wanted, read", [(0.05, 0.05), (0.07, 0.05), (0.1, 0.1), (0.5, 0.1), (0.01, 0.01),
                                          (0.001, 0.01)])
def test_a_wanted_rate_the_table_does_not_hold_reads_the_next_lower_one(wanted, read):
    for goal in KINDS:
        assert er.line(goal, 4, 8, wanted) == er.LINES[goal][f"{read:g}"][1][3]
    assert er.line(KINDS[0], 4, 8) == er.line(KINDS[0], 4, 8, er.ALPHA)


def test_a_goal_the_table_does_not_hold_has_the_flat_line():
    assert er.line("some_goal", 4, 8) == er.FLAT == round(1 - er.ALPHA, 4)
