"""`experiment size` and the size table."""

import json

import pytest

from loopmath import cmd
from loopmath.app import build
from loopmath.contracts import builders
from loopmath.errors import size, table

ROWS = [{"goal": "best_under_cost", "candidates": 2, "form": "line", "gain": 0.1, "blocks": b, "runs": 2 * b,
         "paths": 100, "found": f, "false_adopt": 0, "runs_mean": 1.5 * b, "usd_mean": 1.5 * b}
        for b, f in ((8, 0.4), (16, 0.7), (30, 0.85), (64, 0.97))]


def shell(capsys, *argv, app=None, code=0):
    capsys.readouterr()
    try:
        got = cmd.main([str(a) for a in argv], app or build({"log": "fake", "store": "fake"}))
    except SystemExit as exc:
        got = exc.code
    out = capsys.readouterr()
    assert got == code, (argv, got, out.out, out.err)
    return out


def test_the_fewest_blocks_that_find_the_gain():
    said = size.advice("best_under_cost", 2, 0.1, 0.8, ROWS)
    assert (said["blocks"], said["runs"], len(said["rows"])) == (30, 60, 4)
    assert size.advice("best_under_cost", 2, 0.15, 0.8, ROWS)["gain_read"] == 0.1  # a larger gain reads 0.1
    assert size.advice("best_under_cost", 2, 0.05, 0.8, ROWS)["blocks"] is None  # no row that small
    assert "at most 2 candidates" in size.advice("best_under_cost", 3, 0.1, 0.8, ROWS)["why"]
    assert size.advice("best_under_cost", 2, 0.1, 0.99, ROWS)["why"].startswith("no measured budget")
    assert size.advice("cost_per_accepted", 2, 0.1, 0.8, ROWS)["why"]


def test_the_command_in_text_and_json(capsys, monkeypatch):
    monkeypatch.setattr(size, "SIZE", ROWS)
    out = json.loads(shell(capsys, "experiment", "size", "--json").out)
    assert out["schema"] == "loopmath.experiment_size/1"
    assert (out["blocks"], out["runs"], out["error_rate"]) == (30, 60, table.ALPHA)
    assert out["line"] == table.line("best_under_cost", 2, 8)
    text = shell(capsys, "experiment", "size", "--gain", "0.1").out
    assert "30 blocks (60 runs)" in text and "85%" in text
    assert "--power" in shell(capsys, "experiment", "size", "--power", "2", code=1).err


def test_the_command_reads_an_experiment(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(size, "SIZE", ROWS)
    truth = builders.Truth({"old": builders.Arm(0.5, base=True), "new": builders.Arm(0.5)},
                           builders.task_shifts(["t1", "t2"], 0.1, 0))
    app = build({"log": "fake", "store": "fake"}, home=tmp_path)
    given = tmp_path / "input.json"
    given.write_text(json.dumps(builders.experiment_input(truth, builders.Plan(id="tone", budget={"runs": 40}))))
    shell(capsys, "experiment", "define", "--file", given, app=app)
    out = json.loads(shell(capsys, "experiment", "size", "--experiment", "tone", "--json", app=app).out)
    assert (out["experiment"], out["candidates"], out["budget_runs"], out["blocks"]) == ("tone", 2, 40, 30)


def test_an_experiment_with_its_own_sure_gets_no_measured_promise(capsys, monkeypatch, tmp_path):
    """The contract honours a stated `sure`; the size table and the error rate were measured with the table's line."""
    monkeypatch.setattr(size, "SIZE", ROWS)
    truth = builders.Truth({"old": builders.Arm(0.5, base=True), "new": builders.Arm(0.5)},
                           builders.task_shifts(["t1", "t2"], 0.1, 0))
    app = build({"log": "fake", "store": "fake"}, home=tmp_path)
    given = tmp_path / "input.json"
    plan = builders.Plan(id="configured", budget={"runs": 60}, more={"sure": 0.6})
    given.write_text(json.dumps(builders.experiment_input(truth, plan)))
    shell(capsys, "experiment", "define", "--file", given, app=app)
    out = json.loads(shell(capsys, "experiment", "size", "--experiment", "configured", "--json", app=app).out)
    assert (out["line"], out["error_rate"], out["blocks"], out["runs"], out["rows"]) == (0.6, None, None, None, [])
    assert out["sure_stated"] is True and "0.6" in out["why"]
    text = shell(capsys, "experiment", "size", "--experiment", "configured", app=app).out
    assert "0.6" in text and "not measured" in text and "at most 5%" not in text


@pytest.mark.skipif(not size.SIZE, reason="the size table is not filled yet")
def test_the_measured_table_has_every_goal():
    assert {r["goal"] for r in size.SIZE} == {"best_under_cost", "cheapest_within_margin", "cost_per_accepted"}
    assert size.advice("best_under_cost", 2, 0.1)["rows"]
    smallest = min(r["gain"] for r in size.SIZE if r["goal"] == "cost_per_accepted")
    assert smallest > 0.1  # the share accepted rose by more than the planted 0.05 in quality
    assert size.advice("cost_per_accepted", 2, smallest)["rows"]
    assert size.advice("cost_per_accepted", 2, 0.1)["why"].startswith("the smallest gain")


def test_the_effect_is_said_in_the_goal_s_terms():
    from loopmath.errors import truths

    for goal, form, wanted in (("best_under_cost", "line", 0.1), ("cheapest_within_margin", "line", 0.3)):
        cell = truths.Cell(goal, "one_best", 2, form)
        assert size.effect(truths.facts(cell, truths.truth_of(cell, 0))) == pytest.approx(wanted, abs=1e-3)
    cell = truths.Cell("cost_per_accepted", "one_best", 2, "accepted")
    assert 0.1 < size.effect(truths.facts(cell, truths.truth_of(cell, 0))) < 0.5  # fewer dollars per accepted result
    assert size.effect(truths.facts(truths.Cell("best_under_cost", "equal", 2),
                                    truths.truth_of(truths.Cell("best_under_cost", "equal", 2), 0))) is None


def test_size_rows_are_labelled_by_what_the_seeds_planted(tmp_path):
    """Under dollars per accepted result the planted gain is in quality before the pass mark; the share of runs
    accepted rises by a different amount on each seed. A row says the mean rise and the mean saving."""
    from loopmath.errors import study, truths
    from loopmath.errors.record import Path

    cell = truths.Cell("cost_per_accepted", "one_best", 2, "accepted", gain=0.1)
    seeds, shares, cuts = (20_000, 20_001, 20_002), [], []
    for seed in seeds:
        facts = truths.facts(cell, truths.truth_of(cell, seed))
        shares.append(facts.quality["c1"] - facts.quality["c0"])
        cuts.append(size.effect(facts))
        look = {"nth": 1, "planned": 8, "made": 60, "scored": 60, "usd": 60.0, "end": True, "base_ok": True,
                "all_ok": True, "none": 0.0, "c": {"c1": [0.999, True, -0.999]}}
        study._write(tmp_path, Path(cell, seed, facts, [look], 60, 60.0))
    assert len({round(x, 3) for x in shares}) == 3 and min(shares) > 0.1
    row = size.size_table(tmp_path, [(cell, seeds)])[0]
    assert row["gain"] == pytest.approx(sum(shares) / 3, abs=1e-4)
    assert row["effect"] == pytest.approx(sum(cuts) / 3, abs=1e-4)
    assert row["planted"] == 0.1
