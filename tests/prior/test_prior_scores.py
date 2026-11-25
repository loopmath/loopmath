"""`prior from-scores`: scores from before the experiment, as statements that never weigh more than `min_runs` runs."""

import itertools
import json
import math
import random

import pytest
from prior_shell import Pooling

from loopmath.contracts import goals, pipeline
from loopmath.contracts.canon import sha256
from loopmath.prior import scores, state

THREE = [{"name": "old", "base": True}, {"name": "new", "parts": {"prompt": "v2"}},
         {"name": "box", "parts": {"prompt": "v3"}}]


def rows(**named):
    return [{"candidate": name, "value": v} for name, held in named.items() for v in held]


def give(shell, held, *more, code=0, name=None):
    return shell.json("prior", "from-scores", "--file", shell.file(*held, name=name), *more, code=code)


def by_name(shell):
    return {s["candidate"]: s for s in shell.statements}


def weight(statement):
    """How many runs a statement weighs, by the rule of the plan: the sd is the root of 0.25 over that number."""
    return 0.25 / statement["sd"] ** 2


def test_each_candidate_gets_one_statement(defined):
    done = give(defined, rows(old=[0.2, 0.4] * 4, new=[0.9] * 3), name="july.jsonl")
    got = by_name(defined)
    assert done["written"] and done["most_runs"] == 6 and list(got) and set(got) == {"old", "new"}
    assert got["old"]["value"] == pytest.approx(0.3) and got["new"]["value"] == pytest.approx(0.9)
    assert got["old"]["sd"] == pytest.approx(math.sqrt(0.25 / 6)) and got["new"]["sd"] == pytest.approx(math.sqrt(0.25 / 3))
    assert all(s["about"] == "quality" and s["versus"] is None for s in got.values())
    assert [line["event"] for line in defined.lines] == ["prior", "prior"]
    assert {s["line"] for s in done["statements"]} == {line["id"] for line in defined.lines}


def test_a_statement_names_its_source(defined):
    path = defined.file(*rows(new=[0.5, 0.75]), name="july.jsonl")
    defined.json("prior", "from-scores", "--file", path)
    assert by_name(defined)["new"]["source"] == {"kind": "scores", "file": "july.jsonl", "scores": 2, "mean": 0.625,
                                                 "runs": 2.0, "sha256": sha256(path.read_bytes())}
    assert "from 2 earlier scores in july.jsonl, mean 0.625" in defined("prior", "show")


@pytest.mark.parametrize("min_runs", [1, 2, 3, 6, 7, 12, 25, 100])
@pytest.mark.parametrize("count", [1, 2, 5, 13, 400])
@pytest.mark.parametrize("given", [None, 0.3, 1, 4, 1000])
def test_it_never_weighs_more_than_min_runs(shell, min_runs, count, given):
    shell.define(min_runs=min_runs)
    give(shell, rows(new=[0.5] * count), *(() if given is None else ("--weight", given)))
    (got,) = shell.statements
    assert weight(got) <= min_runs and weight(got) <= count and weight(got) <= (given or min_runs)
    assert weight(got) == pytest.approx(min(min_runs, count, given or min_runs))


def test_no_rounding_makes_it_weigh_more():
    for n in itertools.chain(range(1, 3000), (random.Random(1).uniform(1e-6, 1e6) for _ in range(3000))):
        sd = scores.sd_worth(n)
        assert 0.25 / (sd * sd) <= n and sd == pytest.approx(math.sqrt(0.25 / n))


def test_the_weight_lowers_it(defined):
    give(defined, rows(new=[0.5] * 20), "--weight", "2.5")
    assert weight(by_name(defined)["new"]) == pytest.approx(2.5)


def test_a_weight_above_min_runs_is_lowered_and_said(defined):
    out = defined("prior", "from-scores", "--file", defined.file(*rows(new=[0.5] * 20)), "--weight", "50")
    assert "The weight is 6 runs" in out and weight(by_name(defined)["new"]) <= 6


@pytest.mark.parametrize("given", ["0", "-1", "x", "inf", "1e-310", "1e-7"])
def test_a_weight_that_is_none(defined, given):
    assert "--weight" in give(defined, rows(new=[0.5]), f"--weight={given}", code=1)["error"] and defined.lines == []


def test_names_with_the_same_parts_share_the_weight(make_shell):
    """They are one candidate, so together they weigh what one may, and their mean is that of all their scores."""
    shell = make_shell(designer=Pooling)
    shell.define(candidates=[*THREE, {"name": "new-2", "parts": {"prompt": "v2"}}])
    give(shell, rows(**{"new": [0.2] * 9, "new-2": [0.8] * 3, "box": [0.5] * 9}))
    got = by_name(shell)
    assert weight(got["new"]) == pytest.approx(4.5) and weight(got["new-2"]) == pytest.approx(1.5)
    assert weight(got["new"]) + weight(got["new-2"]) <= 6 + 1e-12 and weight(got["box"]) == pytest.approx(6)
    both = [got["new"], got["new-2"]]
    mean = sum(weight(s) * s["value"] for s in both) / sum(map(weight, both))
    assert mean == pytest.approx((9 * 0.2 + 3 * 0.8) / 12)


def test_scores_are_on_the_scale_of_the_experiment(shell):
    shell.define(scoring=[{"name": "quality", "scale": "linear", "range": [1, 5]}])
    give(shell, rows(new=[4, 5, 3], old=[1]))
    got = by_name(shell)
    assert got["new"]["value"] == pytest.approx(0.75) and got["old"]["value"] == 0
    assert got["new"]["source"]["mean"] == 4


def test_lower_is_better(shell):
    shell.define(scoring=[{"name": "quality", "scale": "linear", "range": [0, 10], "better": "lower"}])
    give(shell, rows(new=[1, 3]))
    assert by_name(shell)["new"]["value"] == pytest.approx(0.8)


def test_under_cost_per_accepted_it_is_the_share_that_is_accepted(shell):
    shell.define(scoring=[{"name": "quality", "scale": "linear", "range": [1, 5]}],
                 goal={"kind": "cost_per_accepted", "score": "quality", "accept_at": 4})
    give(shell, rows(new=[4, 5, 3.9, 1]))
    (got,) = shell.statements
    assert got["value"] == 0.5 and got["source"]["mean"] == pytest.approx(13.9 / 4)


def test_missing_is_not_zero(defined):
    done = give(defined, rows(new=[None, 0.8, None], old=[None]))
    assert done["left_out"] == 3 and by_name(defined).keys() == {"new"} and by_name(defined)["new"]["value"] == 0.8
    assert by_name(defined)["new"]["source"]["scores"] == 1


def test_other_members_are_not_read(defined):
    give(defined, [{"candidate": "new", "value": 0.8, "task": "t1", "name": "quality", "sd": 3, "note": "x"}])
    assert by_name(defined)["new"]["value"] == 0.8


@pytest.mark.parametrize(("held", "why"), [
    ([{"candidate": "nwe", "value": 1}], "line 1: candidate: 'nwe' is not a candidate of experiment 'exp-1' "
                                         "(did you mean 'new'?)"),
    ([{"candidate": ["new"], "value": 1}], "line 1: candidate: ['new'] is not"),
    ([{"candidate": "new", "value": 1.1}], "line 1: value: a number from 0 to 1, or null, is required"),
    ([{"candidate": "new", "value": "1"}], "line 1: value: "),
    ([{"candidate": "new", "value": True}], "line 1: value: "),
    ([{"candidate": "new", "value": 1, "name": "speed"}], "line 1: name: the score of the goal is 'quality', got 'speed'"),
    ([{"candidate": "new", "value": 1}, {"candidate": "new"}], "line 2: a JSON object with candidate and value"),
    ([{"value": 1}], "line 1: a JSON object with candidate and value"),
    (["nothing"], "line 1: a JSON object"),
    (["[1]"], "line 1: a JSON object"),
    (["{\"candidate\": \"new\", \"value\": NaN}"], "line 1: a JSON object"),
    ([{"candidate": "new", "value": None}], "there is no score in the file"),
    ([], "there is no score in the file"),
])
def test_a_file_with_a_problem_writes_nothing(defined, held, why):
    assert why in give(defined, [*held], code=1)["error"] and defined.lines == []


def test_a_line_is_named_by_its_number_in_the_file(defined):
    held = ["", {"candidate": "new", "value": 1}, "   ", {"candidate": "new", "value": 2}, "[" * 100_000]
    said = give(defined, held, code=1)["error"]
    assert "line 4: value: " in said and "line 5: a JSON object" in said and "line 2" not in said


@pytest.mark.parametrize("data", [b"", b"\n\n", b"\xff\xfe", b"\xef\xbb\xbf{}", b"\x00" * 40, b"[" * 100_000])
def test_any_bytes_are_refused_in_words(defined, data):
    path = defined.folder / "odd"
    path.write_bytes(data)
    assert "odd: " in defined.json("prior", "from-scores", "--file", path, code=1)["error"] and defined.lines == []


def test_ten_problems_are_named(defined):
    said = give(defined, rows(nwe=[0.5] * 14), code=1)["error"]
    assert "line 10:" in said and "line 11:" not in said and said.endswith("and 4 more")


def test_a_file_that_is_not_there(defined):
    assert "there is no file" in defined.json("prior", "from-scores", "--file", "nothing.jsonl", code=2)["error"]


def test_standard_input(defined, monkeypatch):
    import io
    import sys

    class Stdin:
        buffer = io.BytesIO(json.dumps({"candidate": "new", "value": 0.5}).encode())

    monkeypatch.setattr(sys, "stdin", Stdin)
    defined.json("prior", "from-scores", "--file", "-")
    assert by_name(defined)["new"]["source"]["file"] == "standard input"


def test_the_same_file_twice_writes_once(defined):
    path = defined.file(*rows(old=[0.2] * 3, new=[0.9] * 9))
    first = defined.json("prior", "from-scores", "--file", path)
    again = defined.json("prior", "from-scores", "--file", path)
    assert first["written"] and not again["written"] and again["statements"] == first["statements"]
    assert len(defined.lines) == 2 and "there already" in defined("prior", "from-scores", "--file", path)


def test_earlier_scores_do_not_add_up(defined):
    """Two files for one candidate would together weigh more than `min_runs`."""
    give(defined, rows(old=[0.2] * 9, new=[0.9] * 9))
    (line,) = [x for x in defined.lines if x["statement"]["candidate"] == "new"]
    for held, more in ((rows(new=[0.8] * 9), ()), (rows(new=[0.9] * 9), ("--weight", "2")),
                       (rows(old=[0.2] * 9, new=[0.9] * 8), ())):
        assert "earlier scores of" in give(defined, held, *more, code=1)["error"]
    assert len(defined.statements) == 2
    defined("prior", "from-scores", "--file", defined.file(*rows(new=[0.8] * 9)), code=1)
    assert f"prior remove {line['id']}" in defined.err
    defined.json("prior", "remove", line["id"])
    give(defined, rows(new=[0.8] * 9))
    assert by_name(defined)["new"]["value"] == pytest.approx(0.8) and len(defined.statements) == 2


def test_nor_those_of_a_name_with_the_same_parts(make_shell):
    shell = make_shell(designer=Pooling)
    shell.define(candidates=[*THREE, {"name": "new-2", "parts": {"prompt": "v2"}}])
    give(shell, rows(new=[0.2] * 9))
    assert "earlier scores of new are in already" in give(shell, rows(**{"new-2": [0.2] * 9}), code=1)["error"]
    give(shell, rows(box=[0.2] * 9))
    assert {s["candidate"] for s in shell.statements} == {"new", "box"}


def test_a_line_from_elsewhere_is_no_hindrance(defined):
    """A line of the log may hold a source of any shape."""
    for n, more in enumerate(({"candidate": ["new"], "part": "prompt"}, {"candidate": "gone"}, {"candidate": "new",
                              "versus": "old"})):
        line = {"schema": "loopmath.log/0.1", "kind": "experiment", "event": "prior", "experiment": "exp-1",
                "id": f"p-{n}", "at": "2026-11-02T00:00:00+00:00",
                "statement": {"about": "quality", "value": 0.5, "sd": 0.1, "source": {"kind": "scores"}, **more}}
        assert defined.app.log.append([line]).ok
    give(defined, rows(new=[0.5]))
    assert len(defined.statements) == 4 and defined("prior", "show")


# What earlier scores do.


def test_they_move_the_first_answer_and_never_decide_alone(shell):
    shell.define(min_runs=2)
    before = pipeline.look(shell.app, "exp-1")
    give(shell, rows(old=[0.0] * 500, new=[1.0] * 500))
    after = pipeline.look(shell.app, "exp-1")
    q = dict(zip(after.engine.keys, after.engine.q(after.engine.keys)))
    was = dict(zip(before.engine.keys, before.engine.q(before.engine.keys)))
    assert q["new"] > was["new"] and q["old"] < was["old"]
    for key in after.engine.keys:
        assert after.engine.support(key) == before.engine.support(key)
        assert after.engine.support(key)["own_runs"] == 0 and after.engine.support(key)["prior_only"]
    answer = shell.json("next")
    assert answer["action"] == "run" and answer["stop"] is None
    for name, held in answer["rests_on"]["candidates"].items():
        assert held["own_runs"] == 0 and held["prior_only"]
        assert not goals.supported(after.engine, after.experiment, name)


def test_they_count_for_less_than_the_runs_that_follow(shell):
    """Earlier scores that say the opposite of the runs lose to them."""
    from loopmath.contracts import builders, testing

    truth, plan = testing.a_truth(), builders.Plan()
    testing.define(shell.app, truth, plan)
    give(shell, rows(old=[0.9] * 50, new=[0.4] * 50))
    answer = testing.play(shell.app, truth, plan)
    assert answer["action"] == "stop"
    look = pipeline.look(shell.app, "exp-1")
    q = dict(zip(look.engine.keys, look.engine.q(look.engine.keys)))
    assert q["new"] > q["old"]


def test_json_and_text_say_the_same(defined):
    done = give(defined, rows(new=[0.5] * 3))
    (said,) = done["statements"]
    assert done["schema"] == "loopmath.prior_from_scores/1" and done["experiment"] == "exp-1"
    assert said["runs"] == state.worth(said) and said["runs"] == pytest.approx(3)
    out = defined("prior", "from-scores", "--file", defined.file(*rows(old=[0.25] * 2, new=[None])))
    assert "1 statement written" in out and "1 line with no value left out" in out
    assert "quality of old: 0.25, give or take 0.354, on 0 to 1; weighs 2 runs at most" in out
    assert "a verdict rests on the experiment's own runs" in out


def test_another_file_is_not_the_same_import(shell):
    """Two files can say the same of a candidate: the mean of 0 and 1 is that of four times 0.5. The second is not the
    first, and its scores are not added."""
    shell.define(min_runs=2)
    first = shell.json("prior", "from-scores", "--file", shell.file({"candidate": "new", "value": 0},
                                                                    {"candidate": "new", "value": 1}, name="first.jsonl"))
    assert first["written"]
    other = shell.file(*[{"candidate": "new", "value": 0.5}] * 4, name="second.jsonl")
    said = shell.json("prior", "from-scores", "--file", other, code=1)
    assert "are in already" in said["error"] and "prior remove" in said["hint"]
    assert len(shell.lines) == 1
    again = shell.json("prior", "from-scores", "--file", shell.folder / "first.jsonl")
    assert not again["written"] and [s["line"] for s in again["statements"]] == [s["line"] for s in first["statements"]]


def test_a_copy_of_the_file_is_the_same_import(shell):
    shell.define(min_runs=2)
    rows = [{"candidate": "new", "value": 0.4}, {"candidate": "old", "value": 0.8}]
    shell.json("prior", "from-scores", "--file", shell.file(*rows, name="a.jsonl"))
    assert not shell.json("prior", "from-scores", "--file", shell.file(*rows, name="b.jsonl"))["written"]
    assert len(shell.lines) == 2
