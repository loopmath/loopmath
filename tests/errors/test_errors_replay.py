"""The small, fast part of the error study: a written path read back at a line gives what the application gives with
that line stated. The whole study is `errors_study.py`, run by hand."""

import pytest

from loopmath.app import build
from loopmath.contracts import goals
from loopmath.errors import record, replay, truths
from loopmath.errors.truths import Cell


def exact():
    return build({"log": "fake", "store": "fake", "engine": "fake"})


CELLS = [Cell("best_under_cost", "equal", 2, blocks=8, engine="exact"),
         Cell("cheapest_within_margin", "at_margin", 2, blocks=8, engine="exact"),
         Cell("cost_per_accepted", "equal", 3, "accepted", blocks=4, engine="exact"),
         Cell("best_under_cost", "one_best", 3, gain=0.3, blocks=4, engine="exact")]


@pytest.mark.parametrize("cell", CELLS, ids=lambda c: c.name)
def test_a_line_read_back_gives_what_the_application_gives(cell):
    for seed in range(2):
        path = record.play(exact, cell, seed)
        assert path.looks and path.looks[-1]["end"]
        for line in (0.6, 0.8):
            got = replay.outcome(path, replay.flat(line))
            answer, ran = record.at_line(exact, cell, seed, line)
            stop = answer["stop"]
            assert (got.verdict, got.candidate, got.runs) == (stop["verdict"], stop.get("candidate"), ran.runs)
            assert got.sure == pytest.approx(stop.get("sure"), abs=1e-9)


def test_the_line_and_the_verdict_are_put_back():
    real = goals.verdict, goals.line_for
    with pytest.raises(RuntimeError):
        with record.watching([]):
            assert goals.line_for(None) == record.OUT_OF_REACH
            raise RuntimeError("stop here")
    assert (goals.verdict, goals.line_for) == real


def test_a_path_survives_its_file():
    path = record.play(exact, CELLS[0], 0)
    again = record.Path.of(path.to_dict())
    assert again.to_dict() == path.to_dict()
    assert replay.outcome(again, replay.flat(0.7)) == replay.outcome(path, replay.flat(0.7))


def test_the_truths_say_what_meets_the_goal():
    for cell in (Cell("best_under_cost", "equal", 4),
                 Cell("cost_per_accepted", "equal", 2, "accepted"), Cell("best_under_cost", "parts", 6)):
        facts = truths.facts(cell, truths.truth_of(cell, 1))
        assert facts.meets == () and facts.best is None and facts.decidable
    facts = truths.facts(Cell("best_under_cost", "just_under", 4), truths.truth_of(Cell("best_under_cost",
                                                                                       "just_under", 4), 1))
    assert facts.meets == ("c1", "c2", "c3") and facts.best == "c3"
    margin = Cell("cheapest_within_margin", "at_margin", 3)
    assert not margin.null and truths.facts(margin, truths.truth_of(margin, 1)).meets == ("c1", "c2")
    cheaper = Cell("cheapest_within_margin", "one_best", 2)
    assert truths.facts(cheaper, truths.truth_of(cheaper, 0)).meets == ("c1",)
    missing = Cell("cost_per_accepted", "no_dollars", 2, "accepted")
    facts = truths.facts(missing, truths.truth_of(missing, 0))
    assert not facts.decidable and facts.usd["c1"] is None
    assert len({tuple(sorted(a.parts.items())) for a in truths.truth_of(Cell("best_under_cost", "parts", 6),
                                                                        0).arms.values()}) == 6


def test_unknown_worth_is_written_as_null_and_read_back(tmp_path):
    """A candidate that never states its dollars is worth minus infinity under a goal with cost; the file of JSON
    lines must stay strict JSON."""
    import json
    import math

    from loopmath.errors import study, truths
    from loopmath.errors.record import Path

    cell = truths.Cell("cost_per_accepted", "no_dollars", 2, "accepted")
    one = Path(cell, 7, truths.facts(cell, truths.truth_of(cell, 7)), [], 0, 0.0)
    assert one.facts.value["c1"] == -math.inf
    study._write(tmp_path, one)
    text = study.file_of(tmp_path, cell).read_text()
    assert "Infinity" not in text
    assert json.loads(text, parse_constant=lambda name: 1 / 0)["facts"]["value"]["c1"] is None
    back = study.read(tmp_path, cell)[0]
    assert back.facts.value["c1"] == -math.inf and back.facts.value["c0"] == one.facts.value["c0"]


def test_a_cheaper_candidate_at_the_allowed_loss_meets_the_goal_and_study_truth(monkeypatch):
    from loopmath.contracts import builders
    from loopmath.contracts.experiment import Goal

    cell = Cell("cheapest_within_margin", "at_margin", 2)
    monkeypatch.setitem(truths.GOALS[cell.goal], "margin", 0.05)
    truth = builders.Truth({"c0": builders.Arm(0.8, 1.0, base=True),
                            "c1": builders.Arm(0.75, 0.7)}, {"one": 0.0})
    goal = Goal(score="quality", base="c0", **truths.goal_spec(cell))
    assert goals.meets(goal, 0.75, 0.7, 0.8, 1.0)
    assert truths.facts(cell, truth).meets == ("c1",)


def test_real_margin_calibration_replays_a_false_adoption_outside_and_a_correct_one_at_equality(tmp_path):
    from dataclasses import replace

    import errors_study
    from loopmath.errors import calibrate, study

    cell = next(c for c, _ in errors_study.calibration_cells()
                if c.goal == "cheapest_within_margin" and c.n == 2 and c.blocks == 8)
    equality = replace(cell, family="at_margin")
    outside = record.play(errors_study.factory(cell), cell, 1)
    positive = record.play(errors_study.factory(equality), equality, 1)
    for path in (outside, positive):
        study._write(tmp_path, path)
    counted = [replay.count([p], replay.flat(0.6)) for p in (outside, positive)]
    assert [(c.adopts, c.false_adopt, c.found) for c in counted] == [(1, 1, 0), (1, 0, 1)]
    assert cell.null and not equality.null
    loss = outside.facts.quality["c0"] - outside.facts.quality["c1"]
    assert loss == pytest.approx(truths.MARGIN + 1e-9, abs=1e-12)
    assert positive.facts.quality["c0"] - positive.facts.quality["c1"] == pytest.approx(truths.MARGIN, abs=1e-12)
    assert study.file_of(tmp_path, cell) != study.file_of(tmp_path, equality)
    measured, = calibrate.measure(tmp_path, [(cell, [1])])
    assert measured["cell"] == cell.to_dict() and measured["lines"] == calibrate.cell_lines([outside])
