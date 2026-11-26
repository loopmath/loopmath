"""The table of lines stands in two places: in the contract, which reads it for every verdict, and in the station that
fills it from a study. They are the same table, read the same way."""

import itertools

from loopmath.contracts import error_rates, goals
from loopmath.contracts.testing import an_experiment
from loopmath.errors import table


def test_the_contract_holds_the_table_that_the_study_filled():
    assert error_rates.LINES == table.LINES
    for name in ("ALPHA", "ALPHAS", "CANDIDATES", "LOOKS", "TOP", "FLAT"):
        assert getattr(error_rates, name) == getattr(table, name), name


def test_the_contract_reads_the_table_as_the_study_does():
    sizes, looks = (2, 3, 4, 8, 9, 30, 60), (None, 1, 2, 3, 8, 16, 17, 64)
    for goal, size, planned, rate in itertools.product(table.LINES, sizes, looks, (*table.ALPHAS, 0.07)):
        assert error_rates.line(goal, size, planned, rate) == table.line(goal, size, planned, rate)


def test_the_line_of_an_experiment_is_the_one_the_study_checked():
    """The study read its check cells through `table.line_for`. The contract gives every policy the same line."""
    kinds = ({"kind": "best_under_cost"}, {"kind": "cheapest_within_margin", "margin": 0.1},
             {"kind": "cost_per_accepted", "accept_at": 1})
    for goal, size, sure in itertools.product(kinds, (2, 4, 8), (None, 0.9)):
        names = ["old", *[f"c{i}" for i in range(size - 1)]]
        exp = an_experiment(candidates=[{"name": n, "base": n == "old"} for n in names],
                            goal={"score": "quality", **goal}, **({} if sure is None else {"sure": sure}))
        for looks in (None, goals.Looks(1, 1), goals.Looks(3, 8), goals.Looks(7, None), goals.Looks(30, 30)):
            assert goals.line_for(exp, looks) == table.line_for(exp, looks)
