"""The counters, the lowest line and the table, on paths made by hand."""

import pytest

from loopmath.contracts import error_rates
from loopmath.errors import calibrate, replay, table
from loopmath.errors.record import Path
from loopmath.errors.truths import Cell, Facts


def look(made, sure, none=None, end=False, ok=True, planned=4, rank=None):
    """One look: `sure` by candidate name."""
    return {"nth": 1, "planned": planned, "made": made, "scored": made, "usd": float(made), "end": end,
            "base_ok": ok, "all_ok": ok, "none": none,
            "c": {n: [s, ok, rank[n] if rank else None if s is None else -s] for n, s in sure.items()}}


def path(looks, meets=(), goal="best_under_cost", n=2, usd=None, seed=0, facts=None):
    names = [f"c{i}" for i in range(n)]
    value = {name: (0.6 if name in meets else 0.5) for name in names}
    usd = usd or {k: 1.0 for k in names}
    facts = facts or Facts({k: v for k, v in value.items()}, usd, tuple(meets), value,
                           decidable=goal == "best_under_cost" or all(c is not None for c in usd.values()),
                           best=max(meets, key=lambda m: value[m]) if meets else None)
    return Path(Cell(goal, "drawn", n), seed, facts, looks, runs=looks[-1]["made"], usd=looks[-1]["usd"])


def planted(goal, family, n, seed, form="line"):
    """What the study's truth of a cell and seed says, as `truths.facts` gives it."""
    from loopmath.errors import truths

    cell = Cell(goal, family, n, form)
    return truths.facts(cell, truths.truth_of(cell, seed))


def test_the_first_look_over_the_line_gives_the_verdict():
    one = path([look(8, {"c1": 0.7}, 0.3), look(16, {"c1": 0.96}, 0.04), look(24, {"c1": 0.5}, 0.5, end=True)])
    assert replay.outcome(one, replay.flat(0.95)) == replay.Outcome("adopt", "c1", 0.96, 16, 16.0, 1)
    assert replay.outcome(one, replay.flat(0.97)).verdict == "undecided"
    kept = path([look(8, {"c1": 0.02}, 0.98), look(16, {"c1": 0.99}, 0.01, end=True)])
    assert replay.outcome(kept, replay.flat(0.95)).verdict == "keep"
    assert replay.outcome(kept, replay.flat(0.99)).verdict == "adopt"


def test_no_verdict_without_support_and_the_order_picks_among_several():
    early = path([look(2, {"c1": 0.99}, 0.01, ok=False), look(4, {"c1": 0.5}, 0.5, end=True)])
    assert replay.outcome(early, replay.flat(0.9)).verdict == "undecided"
    two = path([look(9, {"c1": 0.97, "c2": 0.96}, 0.0, rank={"c1": -0.55, "c2": -0.6}, end=True)], n=3)
    assert replay.outcome(two, replay.flat(0.95)).candidate == "c2"  # the better quality, not the surer one
    tie = path([look(9, {"c1": 0.6, "c2": 0.6}, 0.0, rank={"c1": -0.5, "c2": -0.6}, end=True)], n=3)
    got = replay.outcome(tie, replay.flat(0.95))
    assert (got.verdict, got.candidate) == ("undecided", "c2")  # `goals.leader` breaks the tie by the order


def test_the_replay_asks_the_contract_and_puts_it_back():
    from loopmath.contracts import goals

    names = ("verdict", "line_for", "sure", "supported", "sure_none", "fits", "order", "_grounds", "_checked")
    before = {name: getattr(goals, name) for name in names}
    one = path([look(8, {"c1": 0.7}, 0.3), look(16, {"c1": 0.96}, 0.04, end=True)])
    asked = []
    real = goals.verdict
    goals.verdict = lambda *args, **kwargs: asked.append(1) or real(*args, **kwargs)
    try:
        assert replay.outcome(one, replay.flat(0.95)).verdict == "adopt"
    finally:
        goals.verdict = real
    assert len(asked) == 6  # at each look: at its `sure`, at its chance of none, and above both
    assert all(getattr(goals, name) is held for name, held in before.items())


def test_the_counters():
    null = [path([look(8, {"c1": 0.97}, 0.03, end=True)], seed=0),
            path([look(8, {"c1": 0.10}, 0.90, end=True)], seed=1)]
    good = [path([look(8, {"c1": 0.97}, 0.03, end=True)], meets=("c1",), seed=2),
            path([look(8, {"c1": 0.01}, 0.99, end=True)], meets=("c1",), seed=3)]
    counted = replay.count(null + good, replay.flat(0.95))
    assert (counted.decided, counted.false_adopt, counted.found, counted.wrong_keep, counted.missed) == (4, 1, 1, 1, 1)
    assert counted.rate("false_adopt") == 0.25 and counted.rate("found") == 0.5
    assert counted.regret == pytest.approx([0.0, 0.0, 0.0, 0.1])
    assert counted.to_dict()["calibration"] == [{"from": 0.95, "to": 0.99, "verdicts": 2, "right": 1,
                                                 "stated_mean": 0.97}]
    assert counted.to_dict()["calibration_keep"] == [{"from": 0.99, "to": 1.0, "verdicts": 1, "right": 0,
                                                      "stated_mean": 0.99}]


def test_a_goal_with_cost_and_no_dollars_is_checked_for_giving_no_verdict():
    usd = {"c0": 1.0, "c1": None}
    quiet = path([look(8, {"c1": None}, None, end=True)], goal="cost_per_accepted", usd=usd)
    counted = replay.count([quiet], replay.flat(0.95))
    assert (counted.undecidable, counted.no_verdict_ok, counted.decided) == (1, 1, 0)
    loud = path([look(8, {"c1": 0.99}, 0.01, end=True)], goal="cost_per_accepted", usd=usd)
    counted = replay.count([loud], replay.flat(0.95))
    assert (counted.undecidable, counted.no_verdict_ok, counted.decided, counted.false_adopt) == (1, 0, 0, 0)


def test_paths_with_no_dollars_stay_out_of_the_error_and_the_regret():
    """A missing dollar cell of the study (seed 10000): checked for giving no verdict, and nothing more."""
    facts = planted("cost_per_accepted", "no_dollars", 2, 10_000, "accepted")
    assert not facts.decidable
    quiet = path([look(8, {"c1": None}, None, end=True)], goal="cost_per_accepted", facts=facts)
    counted = replay.count([quiet, quiet], replay.flat(0.95))
    assert (counted.undecidable, counted.no_verdict_ok, counted.decided, counted.regret) == (2, 2, 0, [])
    held = counted.to_dict()
    assert held["false_adopt_rate"] is None and held["usd_partial"] == 2
    assert calibrate.false_adopt_range(held) is None  # no interval on no decided path
    assert calibrate.false_adopt_range({"false_adopt": 1, "decided": 20}) == pytest.approx([0.0089, 0.2361], abs=1e-4)


def test_paths_with_no_dollars_are_not_verdicts_of_the_decided_paths():
    """95 of 100 priced paths end with no verdict; 40 paths with no dollars, also with none, count only in the
    separate check, so the share with no verdict stays 95 of 100."""
    cpa = "cost_per_accepted"
    priced = [path([look(8, {"c1": 0.5}, 0.5, end=True)], goal=cpa, seed=s) for s in range(95)]
    priced += [path([look(8, {"c1": 0.99}, 0.01, end=True)], goal=cpa, seed=95 + s) for s in range(3)]
    priced += [path([look(8, {"c1": 0.01}, 0.99, end=True)], goal=cpa, seed=98 + s) for s in range(2)]
    unpriced = [path([look(8, {"c1": 0.5}, 0.5, end=True)], goal=cpa, usd={"c0": 1.0, "c1": None}, seed=s)
                for s in range(40)]
    counted = replay.count(priced + unpriced, replay.flat(0.95))
    assert (counted.paths, counted.decided, counted.adopts, counted.keeps, counted.undecided) == (140, 100, 3, 2, 95)
    assert counted.rate("undecided") == 0.95 and counted.rate("adopts") == 0.03
    assert (counted.no_verdict_ok, counted.undecidable) == (40, 40)


def test_regret_is_against_the_best_choice_the_goal_allows():
    """Margin goal, seed 20050: the cheaper candidate is 0.16 worse, outside the margin. Keeping the base is right."""
    facts = planted("cheapest_within_margin", "drawn", 2, 20_050)
    assert facts.meets == () and facts.value["c1"] > facts.value["c0"]  # cheaper, and still not allowed
    kept = path([look(8, {"c1": 0.01}, 0.99, end=True)], goal="cheapest_within_margin", facts=facts)
    adopted = path([look(8, {"c1": 0.99}, 0.01, end=True)], goal="cheapest_within_margin", facts=facts)
    assert replay.count([kept], replay.flat(0.95)).regret == [0.0]
    assert replay.count([adopted], replay.flat(0.95)).regret == [0.0]  # no credit for its lower price
    value = {"c0": -1.0, "c1": -0.8, "c2": -0.5}  # c1 meets the goal; c2 is cheaper still and does not
    three = Facts({"c0": 0.5, "c1": 0.45, "c2": 0.3}, {"c0": 1.0, "c1": 0.8, "c2": 0.5}, ("c1",), value, best="c1")
    wrong = path([look(8, {"c1": 0.5, "c2": 0.99}, 0.0, end=True)], goal="cheapest_within_margin", n=3, facts=three)
    assert replay.count([wrong], replay.flat(0.95)).regret == pytest.approx([0.2])  # as bad as keeping the base


def test_a_wrong_adoption_where_a_good_one_exists_is_also_a_miss():
    """Four candidates, quality, seed 20024: only c3 meets the goal, and a line of 0.95 adopted c1."""
    facts = planted("best_under_cost", "one_best", 4, 20_024)
    assert facts.meets == ("c3",)
    wrong = path([look(8, {"c1": 0.97, "c2": 0.2, "c3": 0.6}, 0.0, end=True)], n=4, facts=facts)
    counted = replay.count([wrong], replay.flat(0.95))
    assert (counted.false_adopt, counted.found, counted.missed, counted.with_good) == (1, 0, 1, 1)


def test_the_capped_quality_goal_is_judged_with_its_cap():
    """Quality 0.6 at 1 dollar against a base at 0.5 and 0.7 dollars: better, and over a cap of 0.8."""
    from loopmath.contracts import goals
    from loopmath.errors import truths

    cell = Cell("best_under_cost", "over_cap", 2)
    facts = truths.facts(cell, truths.truth_of(cell, 0))
    assert truths.plan_of(cell, 0).goal == {"kind": "best_under_cost", "cost_cap_usd": 0.8}
    assert facts.quality["c1"] > facts.quality["c0"] and facts.usd == {"c0": 0.7, "c1": 1.0}
    goal = truths.goal_of(cell, "c0")
    assert goal.reads_cost and cell.null and facts.decidable
    assert facts.meets == () and bool(goals.meets(truths.goal_of(Cell("best_under_cost", "equal", 2), "c0"),
                                                  0.6, 1.0, 0.5, 0.7))  # without the cap it would meet the goal


def test_the_counter_shows_a_gap_between_stated_and_realised():
    """Picks stated at 0.8 to 0.95, right in 35 of 55: the bands must show it."""
    paths = [path([look(8, {"c1": 0.85 + 0.0009 * i}, 0.0, end=True)], meets=("c1",) if i < 35 else (), seed=i)
             for i in range(55)]
    bands = replay.count(paths, replay.flat(0.8)).calibration()
    assert [(b["from"], b["verdicts"], b["right"]) for b in bands] == [(0.8, 55, 35)]
    assert calibrate.pooled_calibration([{"table": {"calibration": bands}}])[0]["right"] == 35


def test_the_lowest_line_holds_the_wanted_rate():
    sures = [0.5 + 0.005 * i for i in range(100)]  # 0.5 to 0.995, one path each, none meets the goal
    paths = [path([look(8, {"c1": s}, 1 - s, end=True)], seed=i) for i, s in enumerate(sures)]
    line = calibrate.lowest_line(paths, 0.05)
    wrong, decided = calibrate.rate(paths, line)
    assert wrong <= 5 and decided == 100
    below = max(g for g in calibrate.GRID if g < line)
    assert calibrate.rate(paths, below)[0] > 5
    tuned = calibrate.cell_lines(paths)["0.05"]  # a cell is tuned at TUNE_AT of the wanted rate
    assert tuned == calibrate.lowest_line(paths, 0.05 * calibrate.TUNE_AT) and tuned > line
    assert calibrate.rate(paths, tuned)[0] <= 4


def test_the_table_reads_rows_and_columns_and_spreads_past_them():
    grid = [[0.90, 0.92, 0.94, 0.96, 0.97], [0.93, 0.94, 0.96, 0.97, 0.98], [0.95, 0.96, 0.97, 0.98, 0.99],
            [0.97, 0.98, 0.985, 0.99, 0.995]]
    lines = {"best_under_cost": {"0.05": grid, "0.01": grid, "0.1": grid}}
    assert table.line("best_under_cost", 2, 1, lines=lines) == 0.90
    assert table.line("best_under_cost", 3, 3, lines=lines) == 0.96  # 4 candidates, 4 looks
    assert table.line("best_under_cost", 2, None, lines=lines) == 0.97  # the last column
    assert table.line("best_under_cost", 2, 32, lines=lines) == pytest.approx(0.985)  # twice the looks
    assert table.line("best_under_cost", 59, 16, lines=lines) == pytest.approx(0.9975)  # twice the others
    assert table.line("cost_per_accepted", 2, 1, lines=lines) == table.FLAT
    assert table.line("best_under_cost", 2, 1, alpha=0.02, lines=lines) == 0.90  # reads 0.01


def test_the_table_is_filled_from_above_and_grows():
    filled = table.fill([[0.9, None, None, 0.95, None], [None, None, None, None, None],
                         [None, 0.93, None, 0.97, None], [None, None, None, None, None]])
    assert filled[0] == [0.9, 0.95, 0.95, 0.95, 0.975]  # a gap takes the next column, the end spreads
    assert filled[1][3] == 0.97 and filled[1][0] >= filled[0][0]
    for r, row in enumerate(filled):
        for c, value in enumerate(row):
            assert value >= (row[c - 1] if c else 0) and value >= (filled[r - 1][c] if r else 0)


def test_the_table_from_measured_cells_takes_the_larger_line():
    measured = [{"cell": {"goal": "best_under_cost", "n": 2}, "looks": 8, "lines": {"0.01": 0.99, "0.05": 0.96,
                                                                                   "0.1": 0.93}},
                {"cell": {"goal": "best_under_cost", "n": 2}, "looks": 7, "lines": {"0.01": 0.995, "0.05": 0.95,
                                                                                   "0.1": 0.94}}]
    made = table.from_measured(measured)["best_under_cost"]
    assert made["0.05"][0][3] == 0.96 and made["0.01"][0][3] == 0.995 and made["0.1"][0][3] == 0.94
    low = [{"cell": {"goal": "best_under_cost", "n": 2}, "looks": 2, "lines": {"0.01": 0.9, "0.05": 0.8, "0.1": 0.7}}]
    made = table.from_measured(low)["best_under_cost"]
    assert (made["0.01"][0][1], made["0.05"][0][1], made["0.1"][0][1]) == (0.99, 0.95, 0.9)  # never below 1 - rate


def test_the_table_stands_in_one_place():
    """The study fills the table, and the contract holds it and reads it: the study takes both from there, so a table
    the study fills again goes into one file."""
    assert table.LINES is error_rates.LINES and table.line is error_rates.line
    for name in ("ALPHA", "ALPHAS", "CANDIDATES", "LOOKS", "TOP", "FLAT"):
        assert getattr(table, name) is getattr(error_rates, name), name


def test_the_measured_table_grows_and_holds_its_floor():
    assert set(table.LINES) == {"best_under_cost", "cheapest_within_margin", "cost_per_accepted"}
    for goal, by_alpha in table.LINES.items():
        assert set(by_alpha) == {str(a) for a in table.ALPHAS}
        for alpha, grid in by_alpha.items():
            assert len(grid) == len(table.CANDIDATES) and all(len(row) == len(table.LOOKS) for row in grid)
            for i, row in enumerate(grid):
                assert all(1 - float(alpha) - 1e-9 <= v <= table.TOP for v in row), (goal, alpha, row)
                assert row == sorted(row), (goal, alpha, row)  # more looks, a higher line
                if i:
                    assert all(a <= b for a, b in zip(grid[i - 1], row)), (goal, alpha, i)  # more candidates too
        assert by_alpha["0.01"][0][0] >= by_alpha["0.05"][0][0] >= by_alpha["0.1"][0][0]


def test_cells_of_the_exact_engine_take_the_real_engine_s_miss():
    def cell(engine, n, lines):
        return {"cell": {"goal": "cost_per_accepted", "n": n, "blocks": None, "engine": engine}, "lines": lines}

    measured = [cell("real", 2, {"0.05": 0.97}), cell("real", 4, {"0.05": 0.98}), cell("exact", 8, {"0.05": 0.96})]
    compared = [cell("exact", 2, {"0.05": 0.94}), cell("exact", 4, {"0.05": 0.99})]
    factors = calibrate.engine_factors(measured, compared)
    assert factors == {"cost_per_accepted": {"0.05": 0.5}}  # 0.03 / 0.06; at 4 the exact engine is the surer, 1
    moved = calibrate.on_the_real_engine(measured, factors)
    assert moved[2]["lines"] == {"0.05": 0.98} and moved[0]["lines"] == {"0.05": 0.97}  # real cells stay
